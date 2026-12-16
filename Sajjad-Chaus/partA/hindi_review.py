"""I check the worksheet IDs before measuring how my English–Hindi ratings affect the ratios."""

import csv
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict

from encoders import MODELS
from evaluate import Record, save_csv
from prepare_corpus import LANGS, RESULTS, SIZES, Row, load_split
from verify_controls import alignment_sample

SAMPLE_SHA256 = "1e73eaa3dc699c20c1b3cf243ccfdf353366ad914b44278d719c6b44d718c722"


def expected_sample() -> list[Row]:
    seen = {row["id"] for row in alignment_sample()}
    rng = random.Random(20261214)
    sample: list[Row] = []
    for split, count in (("flores_devtest", 4), ("massive_test", 1)):
        rows = load_split(split)
        seen.update(rows[i]["id"] for i in (0, len(rows) // 2, -1))
        domains: dict[str, list[Row]] = defaultdict(list)
        for row in rows:
            if row["id"] not in seen:
                domains[row["domain"]].append(row)
        for domain in sorted(domains):
            for row in rng.sample(domains[domain], count):
                sample.append({k: row[k] for k in ("id", "domain", *LANGS)})
    rng.shuffle(sample)
    data = json.dumps(sample, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    if hashlib.sha256(data.encode()).hexdigest() != SAMPLE_SHA256:
        raise ValueError("Sample does not match the original worksheet")
    return sample


def verified_ratings() -> dict[str, str]:
    with (RESULTS / "hindi_review.csv").open(encoding="utf-8", newline="") as stream:
        ratings = list(csv.DictReader(stream))
    allowed = {"same", "changed", "localized", "unsure"}
    for rating, row in zip(ratings, expected_sample(), strict=True):
        if any(rating[k] != row[k] for k in ("id", "domain")) or rating["rating"] not in allowed:
            raise ValueError(f"Missing or invalid review for {row['id']}")
    return {row["id"]: row["rating"] for row in ratings}


def sensitivity(ratings: dict[str, str]) -> list[Record]:
    ids = {row["id"] for row in load_split("massive_test")}
    with (RESULTS / "token_counts.csv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["id"] in ids]
    if len(rows) != SIZES["massive_test"] or {r["id"] for r in rows} != ids:
        raise ValueError("Missing or duplicate MASSIVE counts")
    report: list[Record] = []
    for model in MODELS:
        baseline = 0.0
        for name, omit in (("all", set()), ("omit_changed", {"changed"}),
                           ("omit_flagged", {"changed", "localized", "unsure"})):
            kept = [r for r in rows if ratings.get(r["id"]) not in omit]
            en = sum(int(r[f"{model}_eng_Latn"]) for r in kept)
            hi = sum(int(r[f"{model}_hin_Deva"]) for r in kept)
            ratio = hi / en
            if name == "all":
                baseline = ratio
            report.append({"tokenizer": model, "selection": name, "pairs": len(kept),
                           "eng_tokens": en, "hin_tokens": hi, "ratio": ratio,
                           "relative_change_pct": 100 * (ratio / baseline - 1)})
    return report


def main() -> int:
    try:
        ratings = verified_ratings()
        for source in ("flores", "massive"):
            tally = Counter(v for k, v in ratings.items() if k.startswith(source + ":"))
            print(json.dumps({"source": source, "ratings": tally}))
        save_csv("hindi_sensitivity.csv", sensitivity(ratings))
    except (OSError, csv.Error, KeyError, ValueError, ZeroDivisionError) as error:
        logging.error(json.dumps({"event": "review_failed", "detail": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")
    raise SystemExit(main())
