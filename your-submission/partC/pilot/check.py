"""Screen stored replies for observable failures. No automatic style verdict."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import onnxruntime as ort
    from numpy.typing import NDArray
    from tokenizers import Tokenizer

from generate import HERE, LANGUAGES, load_assets

SCRIPTS = {"hi": "DEVANAGARI", "kn": "KANNADA", "ta": "TAMIL",
           "te": "TELUGU", "bn": "BENGALI", "mr": "DEVANAGARI"}
ARMS = ("neutral", "prompt", "rewrite")
Row = dict[str, Any]


def script_flag(code: str, text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    matching = sum(unicodedata.name(c, "").startswith(SCRIPTS[code] + " ") for c in letters)
    return not letters or matching < 0.8 * len(letters)


def digits(text: str) -> list[str]:
    return ["".join(str(unicodedata.decimal(c)) for c in group) for group in re.findall(r"\d+", text)]


class TopicCheck:
    def __init__(self, model: ort.InferenceSession, tokenizer: Tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def vector(self, text: str) -> NDArray[np.float32]:
        import numpy as np

        ids = np.array([self.tokenizer.encode("query: " + text).ids], dtype=np.int64)
        if ids.size > 512:
            raise ValueError("Text exceeds E5 context")
        features = self.model.run(["last_hidden_state"], {
            "input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)
        })[0][0]
        pooled = features.mean(axis=0)
        return pooled / np.linalg.norm(pooled)


def load_rows(path: Path, cases: dict[str, Row]) -> list[Row]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    keys = Counter((r["language"], r["case"], r["arm"]) for r in rows)
    expected = Counter((lang, case, arm) for lang in LANGUAGES for case in cases for arm in ARMS)
    if keys != expected:
        raise ValueError("Expected one reply per language, case and arm")
    return rows


def check(path: Path, model: TopicCheck) -> None:
    cases = {r["id"]: r for r in json.loads((HERE / "cases.json").read_text(encoding="utf-8"))}
    rows = load_rows(path, cases)
    references = {key: model.vector(r["topic"]) for key, r in cases.items()}
    for label, text in (("pending", "कमरे की बुकिंग अभी पक्की नहीं हुई है।"),
                        ("reversed", "कमरे की बुकिंग पक्की हो गई है।")):
        print(f"Pending topic vs {label}: {model.vector(text) @ references['pending']:.6f}")
    for row in rows:
        case, text = row["case"], row["text"].strip()
        vector = model.vector(text) if text else None
        top = max(references, key=lambda k: float(references[k] @ vector)) if vector is not None else ""
        row.update(empty=not text, wrong_digits=digits(text) != cases[case]["digits"],
                   script_flag=script_flag(row["language"], text), topic_miss=top != case)
    fields = ("empty", "hit_limit", "wrong_digits", "script_flag", "topic_miss")
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        generated = sum(r["output_tokens"] for r in group)
        inputs = sum(r["input_tokens"] for r in group)
        print(arm, len(group), "input", inputs, "generated", generated,
              {f: sum(r[f] for r in group) for f in fields},
              "flagged", sum(any(r[f] for f in fields) for r in group))
    with path.with_suffix(".checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["language", "case", "arm", *fields],
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path)
    args = parser.parse_args()
    try:
        check(args.replies, TopicCheck(*load_assets("e5")))
    except (ValueError, OSError, KeyError, csv.Error, RuntimeError) as error:
        logging.error(json.dumps({"event": "checks_failed", "detail": str(error)}))
        raise SystemExit(1) from error
