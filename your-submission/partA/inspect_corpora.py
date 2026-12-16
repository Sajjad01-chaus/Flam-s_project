"""Inspect the two public candidate archives without extracting or modifying them."""

import argparse
import csv
import hashlib
import json
import logging
import statistics
import tarfile
from collections import Counter
from pathlib import Path

LANGUAGES = {
    "eng_Latn": "en-US", "hin_Deva": "hi-IN", "kan_Knda": "kn-IN", "tam_Taml": "ta-IN",
}


def profile(texts: list[str]) -> dict[str, int | float]:
    if not texts:
        raise ValueError("No observations found")
    return {
        "rows": len(texts),
        "blank": sum(not text.strip() for text in texts),
        "distinct_texts": len(set(texts)),
        "median_whitespace_words": statistics.median(len(text.split()) for text in texts),
        "double_space_rows": sum("  " in text for text in texts),
        "outer_whitespace_rows": sum(text.strip() != text for text in texts),
    }


def read_lines(archive: tarfile.TarFile, name: str) -> list[str]:
    stream = archive.extractfile(name)
    if stream is None:
        raise ValueError(f"Expected a file at {name}")
    with stream:
        return stream.read().decode("utf-8").splitlines()


def flores(path: Path) -> dict[str, object]:
    result: dict[str, object] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with tarfile.open(path, "r:gz") as archive:
        for split in ("dev", "devtest"):
            root = "./flores200_dataset"
            metadata = read_lines(archive, f"{root}/metadata_{split}.tsv")
            domains = Counter(r["domain"] for r in csv.DictReader(metadata, delimiter="\t"))
            profiles = {}
            for lang in LANGUAGES:
                texts = read_lines(archive, f"{root}/{split}/{lang}.{split}")
                if len(texts) != domains.total():
                    raise ValueError(f"{split}/{lang} length differs from metadata")
                profiles[lang] = profile(texts)
            result[split] = {"domains": domains, "languages": profiles}
    return result


def massive(path: Path) -> dict[str, object]:
    profiles = {}
    intents: dict[str, dict[str, str]] = {}
    with tarfile.open(path, "r:gz") as archive:
        for locale in LANGUAGES.values():
            texts = []
            intents[locale] = {}
            for line in read_lines(archive, f"1.1/data/{locale}.jsonl"):
                row = json.loads(line)
                if row["partition"] != "test":
                    continue
                key = row["id"]
                if key in intents[locale] or row["locale"] != locale:
                    raise ValueError(f"Duplicate ID or incorrect locale at {locale}/{key}")
                intents[locale][key] = row["intent"]
                texts.append(row["utt"])
            profiles[locale] = profile(texts)
    shared = set.intersection(*(set(mapping) for mapping in intents.values()))
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "test": {
            "shared_ids": len(shared),
            "intent_mismatches": sum(len({m[key] for m in intents.values()}) > 1 for key in shared),
            "languages": profiles,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing both original archives")
    folder = parser.parse_args().directory
    try:
        report = {
            "FLORES-200": flores(folder / "flores200_dataset.tar.gz"),
            "MASSIVE-1.1": massive(folder / "amazon-massive-dataset-1.1.tar.gz"),
        }
    except (OSError, EOFError, tarfile.TarError, ValueError, KeyError, csv.Error) as error:
        logging.error(json.dumps({"event": "inspection_failed", "detail": str(error)}))
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")
    raise SystemExit(main())
