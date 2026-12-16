"""I use the saved replies and ratings to check each round without reloading the models."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import TypedDict

HERE = Path(__file__).resolve().parent
FLAGS = ("empty", "hit_limit", "wrong_digits", "script_flag", "topic_miss")
ARMS = ("neutral", "prompt", "rewrite")
ROUND2_SEED = 241215
ROUND3_SEED = 319215
Row = dict[str, str | int | bool]


class Review(TypedDict):
    source: str
    ratings: dict[str, str]


def decode_review(rows: list[Row], review: Review, seed: int) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(payload).hexdigest() != review["source"]:
        raise ValueError("Hindi replies differ from the rated worksheet")
    rng = random.Random(seed)
    ratings = review["ratings"]
    decoded: dict[tuple[str, str], str] = {}
    choices: dict[str, str] = {}
    for case in dict.fromkeys(str(r["case"]) for r in rows):
        group = [r for r in rows if r["case"] == case]
        rng.shuffle(group)
        order = dict(zip("ABC", group, strict=True))
        for letter, row in order.items():
            label = ratings.get(f"{case}-{letter}")
            if label not in ("ok", "minor", "major", "unsure"):
                raise ValueError(f"Missing or invalid rating for {case}-{letter}")
            decoded[case, str(row["arm"])] = label
        choice = ratings.get(f"{case}-win", "")
        usable = sum(ratings[f"{case}-{letter}"] == "ok" for letter in order)
        if choice in order:
            if ratings[f"{case}-{choice}"] != "ok":
                raise ValueError(f"Preference for {case} must be a usable reply")
            choices[case] = str(order[choice]["arm"])
        elif choice == "Unsure" or (choice == "Tie" and usable >= 2) or (choice == "None usable" and not usable):
            choices[case] = choice
        else:
            raise ValueError(f"Missing or invalid preference for {case}")
    return decoded, choices


def hindi_review(rows: list[Row], review: Review, seed: int = 20261215) -> dict[tuple[str, str], str]:
    return decode_review(rows, review, seed)[0]


def compare_limits(previous: Path, current: Path) -> None:
    before = [json.loads(line) for line in previous.read_text(encoding="utf-8").splitlines()]
    after = [json.loads(line) for line in current.read_text(encoding="utf-8").splitlines()]
    pairs = list(zip(before, after, strict=True))
    for old, new in pairs:
        if any(old[k] != new[k] for k in ("language", "case", "arm")):
            raise ValueError("Mismatched cases across token limits")
        if old["arm"] != "rewrite" and old["input_tokens"] != new["input_tokens"]:
            raise ValueError("Direct input length changed across token limits")
    print("96 to 192 tokens | previously capped | now stopped among those | extra generated tokens")
    for arm in ARMS:
        group = [(a, b) for a, b in pairs if a["arm"] == arm]
        capped = [b for a, b in group if a["hit_limit"]]
        print(arm, len(capped), sum(not b["hit_limit"] for b in capped),
              sum(b["output_tokens"] - a["output_tokens"] for a, b in group), sep=" | ")
    short = [(a, b) for a, b in pairs if a["arm"] != "rewrite" and not a["hit_limit"]]
    print("Previously uncapped direct replies unchanged:", sum(a == b for a, b in short), "of", len(short))


def summarize(path: Path, *, review_path: Path | None = HERE / "hindi_ratings.json",
              seed: int = 20261215, limit: int = 96) -> None:
    cases = {r["id"]: r for r in json.loads((HERE / "cases.json").read_text(encoding="utf-8"))}
    responses = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    hindi = [r for r in responses if r["language"] == "hi"]
    if review_path is not None:
        review = json.loads(review_path.read_text(encoding="utf-8"))
        ratings, choices = decode_review(hindi, review, seed)
    with path.with_suffix(".checks.csv").open(encoding="utf-8", newline="") as src:
        checks = list(csv.DictReader(src))
    languages = ("hi", "kn", "ta", "te", "bn", "mr")
    keys = [(lang, case, arm) for lang in languages for case in cases for arm in ARMS]
    for key, reply, check in zip(keys, responses, checks, strict=True):
        for row in (reply, check):
            if (row["language"], row["case"], row["arm"]) != key:
                raise ValueError(f"Expected row {key}")
        if any(check[f] not in ("True", "False") for f in FLAGS):
            raise ValueError(f"Invalid check at {key}")
        count = reply["output_tokens"]
        if not 0 <= count <= limit or reply["hit_limit"] != (count == limit):
            raise ValueError(f"Invalid token count or limit flag at {key} for limit {limit}")
        reply["flags"] = [f for f in FLAGS if check[f] == "True"]
        if reply["hit_limit"] != ("hit_limit" in reply["flags"]):
            raise ValueError(f"Stop status mismatch at {key}")
        reply["copied"] = reply["text"].strip() == cases[key[1]][key[0]].strip()

    neutral = {(r["language"], r["case"]): r for r in responses if r["arm"] == "neutral"}
    prompted = [r for r in responses if r["arm"] == "prompt"]
    base_tokens = sum(r["output_tokens"] for r in neutral.values())
    style_tokens = sum(r["output_tokens"] for r in prompted)
    extra_input = sum(r["input_tokens"] - neutral[r["language"], r["case"]]["input_tokens"] for r in prompted)
    change = f"{style_tokens / base_tokens - 1:+.1%}" if base_tokens else "empty baseline"
    print(f"Style vs neutral ({len(prompted)} requests) | input {extra_input / len(prompted):+g} tokens/request"
          f" | generated {base_tokens:,} to {style_tokens:,} ({change},"
          f" {(style_tokens - base_tokens) / len(prompted):+.1f} tokens/reply)")
    print("arm | input | generated | flags by type | any flag | copies | same as neutral | flags by language")
    for arm in ARMS:
        group = [r for r in responses if r["arm"] == arm]
        print(arm, sum(r["input_tokens"] for r in group), sum(r["output_tokens"] for r in group),
              {f: sum(f in r["flags"] for r in group) for f in FLAGS},
              sum(bool(r["flags"]) for r in group), sum(r["copied"] for r in group),
              sum(r["text"] == neutral[r["language"], r["case"]]["text"] for r in group),
              {l: sum(bool(r["flags"]) for r in group if r["language"] == l) for l in languages}, sep=" | ")
    print("Combined generated tokens for neutral + rewrite:",
          sum(r["output_tokens"] for r in responses if r["arm"] != "prompt"))
    print("Copies missed by all five flags:", sum(r["copied"] and not r["flags"] for r in responses))
    if review_path is None:
        print("No human ratings supplied.")
        return
    print("Hindi preferences by task:", choices)
    print("Hindi reply ratings:", dict(Counter(ratings.values())))
    picked = [r for r in hindi if choices[r["case"]] == r["arm"]]
    print("Picks reaching the token limit:", [r["case"] for r in picked if r["hit_limit"]])
    print("Picks below the limit:", [r["case"] for r in picked if not r["hit_limit"]])
    print("Major errors without flags:", [(r["case"], r["arm"]) for r in hindi
                                          if ratings[r["case"], r["arm"]] == "major" and not r["flags"]])
    print("Hindi replies, distinct texts, flagged:", len(hindi), len({r["text"] for r in hindi}),
          sum(bool(r["flags"]) for r in hindi))
    for arm in ARMS:
        group = [r for r in hindi if r["arm"] == arm]
        print(arm, dict(Counter(ratings[r["case"], arm] for r in group)),
              "same as neutral", sum(r["text"] == neutral["hi", r["case"]]["text"] for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    rounds = parser.add_mutually_exclusive_group()
    rounds.add_argument("--round2", action="store_true", help="4B pilot with a 96-token limit")
    rounds.add_argument("--round3", action="store_true", help="4B pilot with a 192-token limit")
    parser.add_argument("--ratings", type=Path, help="Worksheet export for the specified round")
    args = parser.parse_args()
    if args.round3:
        summarize(HERE / "replies_4b_192.jsonl", review_path=args.ratings or HERE / "hindi_ratings_4b_192.json",
                  seed=ROUND3_SEED, limit=192)
        print("The Hindi train-delay rating was assisted. See AI_USAGE.md for details.")
        compare_limits(HERE / "replies_4b.jsonl", HERE / "replies_4b_192.jsonl")
    elif args.round2:
        summarize(HERE / "replies_4b.jsonl", review_path=args.ratings or HERE / "hindi_ratings_4b.json",
                  seed=ROUND2_SEED)
    elif args.ratings:
        parser.error("--ratings requires --round2 or --round3")
    else:
        summarize(HERE / "replies.jsonl")
