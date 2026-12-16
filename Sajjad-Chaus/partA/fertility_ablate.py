"""I compare each change with the original GPT-2 benchmark on the same input lines."""

import argparse
import csv
import json
import logging
import random
import sys
from collections.abc import Sequence
from pathlib import Path

import tiktoken
from requests.exceptions import RequestException

from metrics import Encoder, Line, Settings, measure, rates
from prepare_corpus import LANGS, load_split

SAMPLES = Path(__file__).resolve().parents[2] / "starter_kit" / "corpus_sample"
Source = list[tuple[int, str]]


def experiments(seed: int) -> dict[str, Settings]:
    return {
        "v0": Settings(),
        "whitespace": Settings(whitespace=True),
        "case": Settings(keep_case=True),
        "pooled": Settings(pooled=True),
        "no_nfc": Settings(nfc=False),
        "seed": Settings(seed=seed),
        "combined": Settings(whitespace=True, keep_case=True, pooled=True),
    }


def read_source(path: Path, selection: list[int] | None) -> Source:
    with path.open(encoding="utf-8") as stream:
        lines = {i: text.strip() for i, text in enumerate(stream, 1) if text.strip()}
    if not lines:
        raise ValueError(f"No nonblank lines in {path}")
    if selection is None:
        return list(lines.items())
    if len(set(selection)) != len(selection) or not lines.keys() >= set(selection):
        raise ValueError(f"Expected distinct, nonblank line numbers from {path}")
    return [(i, lines[i]) for i in selection]


def evaluate(sources: dict[str, Source], encode: Encoder, options: Settings) -> dict[str, list[Line]]:
    random.seed(options.seed)
    return {
        lang: [measure(i, text, encode, options) for i, text in lines]
        for lang, lines in sources.items()
    }


def word_totals(lines: Sequence[Line]) -> tuple[int, int]:
    codepoints = words = 0
    for row in lines:
        fields = row.text.split()
        codepoints += sum(map(len, fields))
        words += len(fields)
    return codepoints, words


def counts(lines: Sequence[Line], control: Sequence[Line]) -> tuple[int, ...]:
    pairs = list(zip(lines, control, strict=True))
    return (
        len(lines),
        sum(row.tokens for row in lines),
        sum(row.words for row in lines),
        sum(row.codepoints for row in lines),
        sum(row.utf8_bytes for row in lines),
        *word_totals(lines),
        sum(a.text != b.text for a, b in pairs),
        sum(a.tokens != b.tokens for a, b in pairs),
        sum(a.words != b.words for a, b in pairs),
    )


def aligned_controls(encode: Encoder, seed: int) -> None:
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["split", "language", "variant", "words", "tokens", "per_word",
                     "ratio_to_english", "ratio_delta_pct", "non_space_codepoints", "whitespace_words"])
    for split in ("flores_devtest", "massive_test"):
        rows = load_split(split)
        sources = {lang: [(i, r[lang]) for i, r in enumerate(rows, 1)] for lang in LANGS}
        baseline: dict[str, float] = {}
        for name, settings in experiments(seed).items():
            data = evaluate(sources, encode, settings)
            reference = rates(data["eng_Latn"], pooled=settings.pooled)["per_word"]
            for lang, lines in data.items():
                fertility = rates(lines, pooled=settings.pooled)["per_word"]
                ratio = fertility / reference
                change = 100 * (ratio / baseline.setdefault(lang, ratio) - 1)
                writer.writerow([split, lang, name, sum(r.words for r in lines),
                                 sum(r.tokens for r in lines), fertility, ratio, change, *word_totals(lines)])


def run(args: argparse.Namespace, encode: Encoder) -> None:
    sources = {
        "eng": read_source(args.english, args.eng_lines),
        "hin": read_source(args.hindi, args.hin_lines),
    }
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.lines or args.line_counts:
        text_fields = ["text"] if args.lines else []
        writer.writerow(["variant", "lang", "line", *text_fields, "tokens", "words", "codepoints", "utf8_bytes"])
    elif args.counts:
        writer.writerow([
            "variant", "lang", "lines", "tokens", "words", "codepoints", "utf8_bytes",
            "non_space_codepoints", "whitespace_words", "changed_texts",
            "changed_token_counts", "changed_word_counts",
        ])
    else:
        writer.writerow(["variant", "metric", "eng", "hin", "hin_over_eng", "ratio_delta", "ratio_delta_pct"])

    baseline: dict[str, float] = {}
    control: dict[str, list[Line]] = {}
    for name, options in experiments(args.seed).items():
        if args.only and name not in ("v0", args.only):
            continue
        rows = evaluate(sources, encode, options)
        if name == "v0":
            control = rows
        if args.counts:
            for lang, observations in rows.items():
                writer.writerow((name, lang, *counts(observations, control[lang])))
            continue
        if args.lines or args.line_counts:
            for lang, observations in rows.items():
                for row in observations:
                    text = [row.text] if args.lines else []
                    writer.writerow([name, lang, row.number, *text, row.tokens, row.words,
                                     row.codepoints, row.utf8_bytes])
            continue
        eng = rates(rows["eng"], pooled=options.pooled)
        hin = rates(rows["hin"], pooled=options.pooled)
        for metric, value in eng.items():
            ratio = hin[metric] / value
            reference = baseline.setdefault(metric, ratio)
            delta = ratio - reference
            writer.writerow([name, metric, value, hin[metric], ratio, delta, 100 * delta / reference])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english", type=Path, default=SAMPLES / "eng_sample.txt")
    parser.add_argument("--hindi", type=Path, default=SAMPLES / "hin_sample.txt")
    parser.add_argument("--eng-lines", type=int, nargs="+", help="1-based English source lines, in order")
    parser.add_argument("--hin-lines", type=int, nargs="+", help="1-based Hindi source lines, in order")
    parser.add_argument("--only", choices=experiments(0), help="Show v0 and this variant")
    parser.add_argument("--seed", type=int, default=0, help="Alternate seed for the seed variant")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--lines", action="store_true", help="Emit individual lines and counts")
    output.add_argument("--line-counts", action="store_true", help="Emit per-line counts without source text")
    output.add_argument("--counts", action="store_true", help="Emit totals and changed line counts")
    output.add_argument("--aligned", action="store_true", help="Repeat all controls on both prepared evaluation splits")
    args = parser.parse_args()
    if args.aligned and (args.only or args.eng_lines or args.hin_lines or
                         args.english != SAMPLES / "eng_sample.txt" or args.hindi != SAMPLES / "hin_sample.txt"):
        parser.error("--aligned runs the complete prepared splits and only accepts --seed")
    sys.stdout.reconfigure(encoding="utf-8", newline="")
    try:
        encoder = tiktoken.get_encoding("gpt2")
        if args.aligned:
            aligned_controls(encoder.encode, args.seed)
        else:
            run(args, encoder.encode)
    except (OSError, RequestException, ValueError, csv.Error, KeyError) as error:
        logging.error(json.dumps({"event": "audit_failed", "error": type(error).__name__, "detail": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")
    raise SystemExit(main())
