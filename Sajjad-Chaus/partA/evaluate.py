"""I compare input tokens on the same messages within each dataset."""

import argparse
import csv
import json
import logging
from unicodedata import normalize
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from requests.exceptions import RequestException

from encoders import MODELS, Codec, load_codec
from prepare_corpus import LANGS, RESULTS, Row, canonical, load_split

SPLITS = ("flores_devtest", "massive_test")
Counts = NDArray[np.int64]
Record = dict[str, str | int | float]


def paired_interval(
    totals: Counts, draws: int, seed: int
) -> NDArray[np.float64]:
    """I reuse each group draw across tokenizers and languages to keep translations paired."""
    rng = np.random.default_rng(seed)
    n, models, languages = totals.shape
    ratios = np.empty((draws, models, languages))
    flat = totals.reshape(n, -1)
    for start in range(0, draws, 128):
        size = min(128, draws - start)
        indices = rng.integers(n, size=(size, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in indices])
        samples = (weights @ flat).reshape(size, models, languages)
        ratios[start:start + size] = samples / samples[:, :, :1]
    return np.percentile(ratios, [2.5, 97.5], axis=0)


def measure_column(
    rows: list[Row], lang: str, codec: Codec
) -> tuple[list[int], Counter[str]]:
    counts = []
    stats: Counter[str] = Counter()
    for row in rows:
        raw = row[lang]
        text = canonical(raw)
        count = codec.checked_count(text, f"{row['id']}/{lang}")
        counts.append(count)
        stats["words"] += len(text.split())
        stats["bytes"] += len(text.encode("utf-8"))
        stats["codepoints"] += len(text)
        variants = {
            "collapsed": " ".join(text.split()),
            "no_nfc": raw.strip(),
            "untrimmed": normalize("NFC", raw),
        }
        for key, alternate in variants.items():
            stats[key] += count if alternate == text else len(codec.encode(alternate))
    return counts, stats


def domain_summary(
    split: str, rows: Sequence[Row], observations: Sequence[Record], models: Sequence[str]
) -> list[Record]:
    groups: dict[str, list[Record]] = defaultdict(list)
    ascii_rows: Counter[tuple[str, str]] = Counter()
    for row, counts in zip(rows, observations, strict=True):
        if row["id"] != counts["id"]:
            raise ValueError(f"Domain and count IDs differ at {row['id']}")
        domain = row["domain"]
        groups[domain].append(counts)
        for lang in LANGS:
            ascii_rows[domain, lang] += canonical(row[lang]).isascii()

    report: list[Record] = []
    for domain, group in sorted(groups.items()):
        for model in models:
            totals = {lang: sum(int(r[f"{model}_{lang}"]) for r in group) for lang in LANGS}
            for lang, tokens in totals.items():
                report.append({
                    "split": split, "domain": domain, "tokenizer": model, "language": lang,
                    "rows": len(group), "ascii_only": ascii_rows[domain, lang],
                    "tokens": tokens, "english_tokens": totals["eng_Latn"],
                    "relative_to_english": tokens / totals["eng_Latn"],
                })
    return report


def evaluate(
    split: str, models: Sequence[str], draws: int, seed: int
) -> tuple[list[Record], list[Record], list[Record]]:
    rows = load_split(split)
    groups = {key: i for i, key in enumerate(dict.fromkeys(r["group"] for r in rows))}
    index = [groups[r["group"]] for r in rows]
    totals = np.zeros((len(groups), len(models), len(LANGS)), dtype=np.int64)
    observations: list[Record] = [{"id": r["id"]} for r in rows]
    report: list[Record] = []
    for model_index, model in enumerate(models):
        codec = load_codec(model)
        for lang_index, lang in enumerate(LANGS):
            counts, stats = measure_column(rows, lang, codec)
            for record, count in zip(observations, counts, strict=True):
                record[f"{model}_{lang}"] = count
            np.add.at(totals[:, model_index, lang_index], index, counts)
            tokens = sum(counts)
            report.append({
                "split": split, "tokenizer": model, "language": lang,
                "rows": len(rows), "groups": len(groups), "tokens": tokens,
                "words": stats["words"], "utf8_bytes": stats["bytes"],
                "per_message": tokens / len(rows), "per_word": tokens / stats["words"],
                "per_byte": tokens / stats["bytes"], "per_codepoint": tokens / stats["codepoints"],
                "relative_to_english": tokens / int(totals[:, model_index, 0].sum()),
                "collapsed_tokens": stats["collapsed"], "no_nfc_tokens": stats["no_nfc"],
                "untrimmed_tokens": stats["untrimmed"],
            })
        logging.info(json.dumps({"split": split, "model": model, "checked": len(rows) * len(LANGS)}))

    bounds = paired_interval(totals, draws, seed)
    for item, (low, high) in zip(report, bounds.reshape(2, -1).T, strict=True):
        item.update(ci_low=float(low), ci_high=float(high), draws=draws, seed=seed)
    return report, observations, domain_summary(split, rows, observations, models)


def save_csv(name: str, records: list[Record]) -> None:
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.draws <= 0 or args.seed < 0:
        parser.error("Use positive draws and a nonnegative seed")
    try:
        summary: list[Record] = []
        observations: list[Record] = []
        domains: list[Record] = []
        for split in SPLITS:
            report, counts, breakdown = evaluate(split, MODELS, args.draws, args.seed)
            summary.extend(report)
            observations.extend(counts)
            domains.extend(breakdown)
        save_csv("token_counts.csv", observations)
        save_csv("evaluation.csv", summary)
        save_csv("domains.csv", domains)
    except (OSError, RequestException, ValueError, KeyError, csv.Error) as error:
        logging.error(json.dumps({"event": "evaluation_failed", "detail": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
