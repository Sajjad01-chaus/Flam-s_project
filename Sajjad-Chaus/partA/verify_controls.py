"""Independent controls for multilingual coverage, byte usage and alignment."""

import argparse
import csv
import json
import logging
import os
import random
import sys
from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import tiktoken
from requests.exceptions import RequestException
from tokenizers import Tokenizer

from encoders import Asset
from evaluate import SPLITS, Record, paired_interval, save_csv
from prepare_corpus import CACHE, LANGS, Row, canonical, load_split

XLM_R = Asset(
    "FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
    "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
)


def alignment_sample() -> Iterator[Row]:
    rng = random.Random(1337)
    for split in SPLITS:
        rows = load_split(split)
        domains: dict[str, list[Row]] = defaultdict(list)
        for i, row in enumerate(rows):
            if i not in (0, len(rows) // 2, len(rows) - 1):
                domains[row["domain"]].append(row)
        for domain in sorted(domains):
            yield from rng.sample(domains[domain], 4 if split == "flores_devtest" else 1)


def check_split(split: str, xlm: Tokenizer, gpt: tiktoken.Encoding) -> list[Record]:
    rows = load_split(split)
    unk = xlm.token_to_id("<unk>")
    if unk is None:
        raise ValueError("XLM-R missing its expected unknown token")
    groups = {key: i for i, key in enumerate(dict.fromkeys(r["group"] for r in rows))}
    totals = np.zeros((len(groups), 1, len(LANGS)), dtype=np.int64)
    token_counts = np.zeros((len(rows), len(LANGS)), dtype=np.int64)
    lossless = np.ones(len(rows), dtype=bool)
    report: list[Record] = []
    for col, lang in enumerate(LANGS):
        unknowns = affected = different = words = octets = pieces = singles = 0
        space_only = joiners = 0
        for i, row in enumerate(rows):
            text = canonical(row[lang])
            ids = xlm.encode(text, add_special_tokens=False).ids
            if not ids:
                raise ValueError(f"Empty XLM-R encoding at {row['id']}/{lang}")
            hits = ids.count(unk)
            decoded = xlm.decode(ids, skip_special_tokens=False)
            mismatch = decoded != text
            if mismatch:
                if " ".join(text.split()) == decoded:
                    space_only += 1
                elif " ".join(text.replace("\u200c", " ").replace("\u200d", " ").split()) == decoded:
                    joiners += 1
            unknowns += hits
            affected += int(hits > 0)
            different += int(mismatch)
            if hits or mismatch:
                lossless[i] = False
            token_counts[i, col] = len(ids)
            totals[groups[row["group"]], 0, col] += len(ids)
            words += len(text.split())
            octets += len(text.encode("utf-8"))
            encoded = gpt.encode_ordinary(text)
            pieces += len(encoded)
            singles += sum(len(gpt.decode_single_token_bytes(n)) == 1 for n in encoded)
        tokens = int(token_counts[:, col].sum())
        report.append({
            "split": split, "language": lang, "rows": len(rows), "words": words,
            "words_per_message": words / len(rows), "utf8_bytes": octets,
            "gpt_tokens": pieces, "gpt_per_byte": pieces / octets,
            "gpt_one_byte_tokens": singles, "gpt_one_byte_share": singles / pieces,
            "xlm_tokens": tokens, "xlm_unknown_tokens": unknowns,
            "xlm_unknown_rows": affected, "xlm_decode_mismatches": different,
            "xlm_spacing_only": space_only, "xlm_joiners_and_spacing": joiners,
            "xlm_per_word": tokens / words, "xlm_per_byte": tokens / octets,
            "xlm_per_message": tokens / len(rows),
            "xlm_ratio": tokens / int(token_counts[:, 0].sum()),
        })
    bounds = paired_interval(totals, 10_000, 1337)
    subset = token_counts[lossless].sum(axis=0)
    if not subset[0]:
        raise ValueError("No shared lossless rows")
    for col, result in enumerate(report):
        result.update(xlm_low=float(bounds[0, 0, col]), xlm_high=float(bounds[1, 0, col]),
                      lossless_shared_rows=int(lossless.sum()),
                      xlm_lossless_ratio=float(subset[col] / subset[0]))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-sample", action="store_true", help="Display 30 additional rows locally")
    args = parser.parse_args()
    try:
        if args.show_sample:
            sys.stdout.reconfigure(encoding="utf-8")
            for row in alignment_sample():
                print(row["id"], row["domain"], *(row[lang] for lang in LANGS), sep="\n")
            return 0
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CACHE / "tiktoken"))
        gpt = tiktoken.get_encoding("gpt2")
        tok = Tokenizer.from_file(str(XLM_R.local_file(CACHE / "tokenizers")))
        tok.no_truncation()
        tok.no_padding()
        if tok.token_to_id("<unk>") not in tok.encode("\U0010fffd", add_special_tokens=False).ids:
            raise ValueError("XLM-R unknown-token positive control failed")
        report = [item for split in SPLITS for item in check_split(split, tok, gpt)]
        save_csv("coverage.csv", report)
    except (OSError, RequestException, ValueError, KeyError, csv.Error) as error:
        logging.error(json.dumps({"event": "controls_failed", "detail": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")
    raise SystemExit(main())
