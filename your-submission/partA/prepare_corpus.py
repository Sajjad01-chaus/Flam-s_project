"""Build aligned, unmodified four-language records from pinned publisher archives."""

import argparse
import csv
import hashlib
import json
import logging
import tarfile
from collections import Counter
from pathlib import Path
from unicodedata import normalize

from inspect_corpora import LANGUAGES, read_lines

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".cache"
DATA = HERE / "data"
RESULTS = HERE / "results"
LANGS = tuple(LANGUAGES)
Row = dict[str, str]
SIZES = {"flores_dev": 997, "flores_devtest": 1012, "massive_test": 2974}


def canonical(text: str) -> str:
    return normalize("NFC", text.strip())


def verified_archives(directory: Path) -> tuple[Path, Path]:
    pins = json.loads((RESULTS / "corpus_candidates.json").read_text(encoding="utf-8"))
    flores = directory / "flores200_dataset.tar.gz"
    massive = directory / "amazon-massive-dataset-1.1.tar.gz"
    for name, path in (("FLORES-200", flores), ("MASSIVE-1.1", massive)):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pins[name]["sha256"]:
                raise ValueError(f"Archive digest mismatch for {path}")
    return flores, massive


def flores_rows(archive: tarfile.TarFile, split: str) -> list[Row]:
    root = "./flores200_dataset"
    meta = read_lines(archive, f"{root}/metadata_{split}.tsv")
    records = csv.DictReader(meta, delimiter="\t")
    columns = [read_lines(archive, f"{root}/{split}/{lang}.{split}") for lang in LANGS]
    rows = []
    for number, (info, *texts) in enumerate(zip(records, *columns, strict=True), 1):
        rows.append({
            "id": f"flores:{split}:{number}",
            "domain": info["domain"],
            "group": info["URL"],
            **dict(zip(LANGS, texts, strict=True)),
        })
    return rows


def massive_rows(archive: tarfile.TarFile) -> list[Row]:
    rows: dict[str, Row] = {}
    for lang, locale in LANGUAGES.items():
        for line in read_lines(archive, f"1.1/data/{locale}.jsonl"):
            item = json.loads(line)
            if item["partition"] != "test":
                continue
            key = item["id"]
            row = rows.setdefault(key, {
                "id": f"massive:test:{key}", "domain": item["scenario"],
                "intent": item["intent"], "group": key,
            })
            if item["locale"] != locale or lang in row:
                raise ValueError(f"Wrong locale or duplicate ID at {locale}/{key}")
            if (item["scenario"], item["intent"]) != (row["domain"], row["intent"]):
                raise ValueError(f"Intent or scenario mismatch at {locale}/{key}")
            row[lang] = item["utt"]
    return [rows[key] for key in sorted(rows, key=int)]


def validate(rows: list[Row], expected: int) -> None:
    if len(rows) != expected or len({r["id"] for r in rows}) != expected:
        raise ValueError(f"Expected {expected} distinct rows, found {len(rows)} records")
    for row in rows:
        for key in ("id", "group", "domain", *LANGS):
            value = row.get(key)
            if not isinstance(value, str) or not value.strip() or "\ufffd" in value:
                raise ValueError(f"Invalid or missing {key} in {row['id']}")


def summarize(rows: list[Row], digest: str) -> dict[str, object]:
    return {
        "sha256": digest,
        "rows": len(rows),
        "groups": len({row["group"] for row in rows}),
        "domains": dict(sorted(Counter(row["domain"] for row in rows).items())),
        "languages": {
            lang: {
                "distinct_raw_texts": len({row[lang] for row in rows}),
                "trim_changed": sum(row[lang] != row[lang].strip() for row in rows),
                "nfc_changed": sum(row[lang].strip() != canonical(row[lang]) for row in rows),
                "spacing_changed": sum(row[lang].strip() != " ".join(row[lang].split())
                                       for row in rows),
            } for lang in LANGS
        },
    }


def build(directory: Path) -> None:
    flores, massive = verified_archives(directory)
    with tarfile.open(flores, "r:gz") as archive:
        splits = {f"flores_{s}": flores_rows(archive, s) for s in ("dev", "devtest")}
    with tarfile.open(massive, "r:gz") as archive:
        splits["massive_test"] = massive_rows(archive)
    for name, rows in splits.items():
        validate(rows, SIZES[name])

    DATA.mkdir(exist_ok=True)
    manifest = {}
    for name, rows in splits.items():
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        manifest[name] = summarize(rows, hashlib.sha256(payload).hexdigest())
        (DATA / f"{name}.jsonl").write_bytes(payload)
        logging.info(json.dumps({"event": "built", "split": name, "rows": len(rows)}))
    (RESULTS / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def load_split(name: str) -> list[Row]:
    manifest = json.loads((RESULTS / "corpus_manifest.json").read_text(encoding="utf-8"))
    payload = (DATA / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest[name]["sha256"]:
        raise ValueError(f"{name} has changed. Rebuild with prepare_corpus.py")
    rows = [json.loads(line) for line in payload.splitlines()]
    validate(rows, SIZES[name])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=CACHE / "corpora")
    args = parser.parse_args()
    try:
        build(args.archives)
    except (OSError, EOFError, tarfile.TarError, ValueError, KeyError, csv.Error) as error:
        logging.error(json.dumps({"event": "build_failed", "detail": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
