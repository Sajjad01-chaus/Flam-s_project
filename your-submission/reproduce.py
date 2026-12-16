"""Verify the submitted evidence, rebuild the audit, or also regenerate the local pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from partC.pilot.generate import HASHES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / ".cache"
RESULTS = HERE / "partA" / "results"
PILOT = HERE / "partC" / "pilot"
PYTHON = Path(sys.executable)
ROUNDS = (("replies", 96), ("replies_4b", 96), ("replies_4b_192", 192))


def execute(python: Path, *args: str | Path, capture: bool = False) -> str:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", TIKTOKEN_CACHE_DIR=str(CACHE / "tiktoken"),
               PIP_DISABLE_PIP_VERSION_CHECK="1")
    if python != PYTHON:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
    process = subprocess.run([python, "-B", *args], cwd=ROOT, env=env, check=True,
                             encoding="utf-8", stdout=subprocess.PIPE if capture else None)
    return process.stdout or ""


def environment(name: str, requirements: Path) -> Path:
    """Reuse an exact match, otherwise install into a dedicated, local venv."""
    target = CACHE / "reproduce" / name
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    pins = requirements.read_text(encoding="utf-8").splitlines()
    pins = [p for p in pins if p and not p.startswith("-r ")]
    if requirements.name == "requirements-round2.txt":
        pins += (PILOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    probe = (
        "import importlib.metadata as m, sys\n"
        "try:\n"
        " for pin in sys.argv[1:]:\n"
        "  name, expected = pin.split('==')\n"
        "  if m.version(name).split('+')[0] != expected: sys.exit(1)\n"
        "except m.PackageNotFoundError: sys.exit(1)"
    )
    for candidate in (PYTHON, python):
        if candidate.is_file():
            try:
                execute(candidate, "-c", probe, *pins)
            except subprocess.CalledProcessError:
                continue
            return candidate
    logging.info("Preparing %s environment in %s", name, target)
    execute(PYTHON, "-m", "venv", target)
    execute(python, "-m", "pip", "install", "--timeout", "120", "-r", requirements)
    execute(python, "-m", "pip", "check")
    execute(python, "-c", probe, *pins)
    return python


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset(path: Path, url: str, expected: str) -> None:
    if path.is_file():
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch at {path}. Move the damaged cache file and retry.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Downloading %s", path.name)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / path.name
        for attempt in range(3):
            offset = temp.stat().st_size if temp.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with urlopen(Request(url, headers=headers), timeout=120) as source:
                    partial = source.status == 206
                    if partial and not source.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError(f"Server returned the wrong byte range for {path.name}")
                    with temp.open("ab" if partial else "wb") as dest:
                        start = dest.tell()
                        shutil.copyfileobj(source, dest, 1024 * 1024)
                        size = source.headers.get("Content-Length")
                        if size and dest.tell() - start != int(size):
                            raise ConnectionError("Incomplete download")
                break
            except (URLError, HTTPException, TimeoutError, ConnectionError) as exc:
                if attempt == 2:
                    raise
                logging.warning("Retrying %s after %s", path.name, exc)
                time.sleep(2 ** attempt)
        if digest(temp) != expected:
            raise ValueError(f"Downloaded file failed SHA-256 verification for {path.name}")
        temp.replace(path)


def require_match(actual: Path, reference: Path) -> None:
    if actual.read_text(encoding="utf-8") != reference.read_text(encoding="utf-8"):
        raise ValueError(f"{actual} differs from {reference}. Both files retained.")


def regenerate_pilot(out: Path) -> None:
    python = environment("pilot", PILOT / "requirements-round2.txt")
    host = "https://huggingface.co/"
    qwen = "onnx-community/Qwen3-0.6B-ONNX/resolve/79346d370dfae34801d26993fda9ae2372900fd0/"
    e5 = "intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/"
    gguf = ("unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/"
            "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    for name, url in {"qwen.onnx": qwen + "onnx/model_q4.onnx", "qwen.json": qwen + "tokenizer.json",
                      "e5.onnx": e5 + "onnx/model_qint8_avx512_vnni.onnx", "e5.json": e5 + "tokenizer.json"}.items():
        asset(CACHE / "partC" / name, host + url, HASHES[name])
    asset(CACHE / "partC" / "qwen4.gguf", host + gguf,
          "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597")
    differences: list[str] = []
    for index, (stem, limit) in enumerate(ROUNDS, 1):
        logging.info("Generating Part C round %d with %d tokens per generation", index, limit)
        replies = out / f"{stem}.jsonl"
        if index == 1:
            execute(python, PILOT / "generate.py", "--output", replies)
        else:
            args = (PILOT / "second_run.py", "--limit", str(limit), "--direct", out / f"direct_{limit}.jsonl")
            execute(python, *args)
            execute(python, *args, "--finish", replies)
        execute(python, PILOT / "check.py", replies)
        for path in (replies, replies.with_suffix(".checks.csv")):
            if path.read_text(encoding="utf-8") != (PILOT / path.name).read_text(encoding="utf-8"):
                differences.append(path.name)
    if differences:
        raise ValueError(f"Pilot drift in {differences}. Review new outputs separately. Ratings apply only to originals.")
    logging.info("All 216 fresh replies and all three checks tables match the submitted evidence")


def verify_manifest(root: Path, manifest: Path, *, text: bool = False) -> int:
    entries = manifest.read_text(encoding="utf-8").splitlines()
    if not entries:
        raise ValueError(f"Empty checksum manifest {manifest}")
    for entry in entries:
        expected, name = entry.split("  ", 1)
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Check the submission and extracted starter_kit folders.")
        actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if text else digest(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch at {path}. Restore the original file before reproducing.")
    return len(entries)


def check_saved_counts() -> None:
    with (RESULTS / "token_counts.csv").open(encoding="utf-8", newline="") as stream:
        counts = list(csv.DictReader(stream))
    with (RESULTS / "evaluation.csv").open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream))
    with (RESULTS / "domains.csv").open(encoding="utf-8", newline="") as stream:
        domains = list(csv.DictReader(stream))
    keys = ("split", "tokenizer", "language")
    expected = {(split, model, lang) for split in ("flores_devtest", "massive_test")
                for model in ("gpt2", "qwen3", "deepseek-r1", "o200k_base")
                for lang in ("eng_Latn", "hin_Deva", "kan_Knda", "tam_Taml")}
    if {tuple(row[k] for k in keys) for row in summary} != expected or len(domains) != 336:
        raise ValueError("Incomplete language, tokenizer or domain grid")
    if len(summary) != 32 or len(counts) != 3986 or len({row["id"] for row in counts}) != len(counts):
        raise ValueError("Incomplete evaluation grid or duplicate message IDs")
    for row in summary:
        prefix = row["split"].replace("_", ":") + ":"
        model, lang = row["tokenizer"], row["language"]
        sample = [r for r in counts if r["id"].startswith(prefix)]
        total = sum(int(r[f"{model}_{lang}"]) for r in sample)
        english = sum(int(r[f"{model}_eng_Latn"]) for r in sample)
        if (len(sample) != int(row["rows"]) or total != int(row["tokens"])
                or total / english != float(row["relative_to_english"])):
            raise ValueError(f"Totals disagree for {prefix} {model} {lang}")
        groups = [d for d in domains if all(d[k] == row[k] for k in keys)]
        n = 3 if row["split"] == "flores_devtest" else 18
        if (len(groups) != n or len({d["domain"] for d in groups}) != n
                or sum(int(d["rows"]) for d in groups) != len(sample)
                or sum(int(d["tokens"]) for d in groups) != total
                or sum(int(d["english_tokens"]) for d in groups) != english
                or any(int(d["tokens"]) / int(d["english_tokens"]) != float(d["relative_to_english"])
                       for d in groups)):
            raise ValueError(f"Domain breakdown disagrees for {prefix} {model} {lang}")
    hindi = [f"{r['tokenizer']} {float(r['relative_to_english']):.2f}x" for r in summary
             if r["split"] == "flores_devtest" and r["language"] == "hin_Deva"]
    logging.info("Part A verified 3,986 message IDs and 32 saved token totals and ratios")
    with (RESULTS / "ablations.csv").open(encoding="utf-8", newline="") as stream:
        word_ratios = {r["variant"]: float(r["hin_over_eng"]) for r in csv.DictReader(stream)
                       if r["metric"] == "per_word"}
    logging.info("Starter Hindi/English tokens per word | original %.6fx | whitespace fix %.6fx",
                 word_ratios["v0"], word_ratios["whitespace"])
    logging.info("FLORES Hindi/English input tokens per message | %s", " | ".join(hindi))
    ratios_by_split = {row["split"]: float(row["relative_to_english"]) for row in summary
                       if row["tokenizer"] == "gpt2" and row["language"] == "hin_Deva"}
    predicted = ratios_by_split["flores_devtest"]
    observed = ratios_by_split["massive_test"]
    logging.info("A4 offline example | GPT-2 Hindi/English FLORES %.4fx vs MASSIVE %.4fx | "
                 "signed forecast error %+.2f%%", predicted, observed, 100 * (observed / predicted - 1))
    scenarios = [d for d in domains if d["split"] == "massive_test" and d["tokenizer"] == "gpt2"
                 and d["language"] == "hin_Deva"]
    ratios = sorted((float(d["relative_to_english"]), d["domain"]) for d in scenarios)
    logging.info("MASSIVE Hindi/English GPT-2 across 18 scenarios | %.2fx (%s) to %.2fx (%s)",
                 *ratios[0], *ratios[-1])


def offline(out: Path | None) -> None:
    evidence = verify_manifest(HERE, HERE / "evidence.sha256", text=True)
    inputs = verify_manifest(ROOT, RESULTS / "starter.sha256")
    if (inputs, evidence) != (6, 25):
        raise ValueError("Expected 6 starter files and 25 saved evidence files")
    logging.info("Verified %d starter files and %d evidence files", inputs, evidence)
    check_saved_counts()
    report = execute(PYTHON, HERE / "partB" / "capacity.py", capture=True)
    if out is not None:
        (out / "capacity.txt").write_text(report, encoding="utf-8")
    logging.info("Part B recomputed all 13 rows")
    for line in report.splitlines():
        if line.startswith(("KV bytes", "Long batch 24", "24 +", "Largest absolute", "B4 prediction")):
            logging.info("%s", line)
    for folder in (HERE, HERE / "partB", PILOT):
        logging.info("Running %s tests", "runner" if folder == HERE else folder.name)
        execute(PYTHON, "-m", "unittest", "discover", "-s", folder)
    for index in range(1, 4):
        flags = [] if index == 1 else [f"--round{index}"]
        summary = execute(PYTHON, PILOT / "summary.py", *flags, capture=True)
        if out is not None:
            (out / f"round{index}.txt").write_text(summary, encoding="utf-8")
        logging.info("Part C round %d verified saved replies, flags and Hindi ratings", index)
        for line in summary.splitlines():
            if line.startswith(("Style vs neutral", "Hindi preferences", "Hindi reply ratings", "The Hindi train-delay")):
                logging.info("%s", line)


def rebuild(out: Path) -> None:
    python = environment("core", HERE / "requirements.txt")
    archives = CACHE / "corpora"
    pins = json.loads((RESULTS / "corpus_candidates.json").read_text(encoding="utf-8"))
    for key, base, filename in (
        ("FLORES-200", "https://dl.fbaipublicfiles.com/nllb/", "flores200_dataset.tar.gz"),
        ("MASSIVE-1.1", "https://amazon-massive-nlu-dataset.s3.amazonaws.com/", "amazon-massive-dataset-1.1.tar.gz"),
    ):
        asset(archives / filename, base + filename, pins[key]["sha256"])

    # The audit scripts resolve input and output paths relative to their own files.
    work = out / "your-submission" / "partA"
    results = work / "results"
    results.mkdir(parents=True)
    for script in (HERE / "partA").glob("*.py"):
        shutil.copyfile(script, work / script.name)
    for entry in (RESULTS / "starter.sha256").read_text(encoding="utf-8").splitlines():
        name = entry.split("  ", 1)[1]
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, out / name)
    shutil.copyfile(RESULTS / "hindi_review.csv", results / "hindi_review.csv")
    tok = out / ".cache" / "tokenizers"
    tok.mkdir(parents=True)
    for path in (CACHE / "tokenizers").glob("*.json"):
        shutil.copyfile(path, tok / path.name)

    def collect(name: str, *args: str | Path) -> None:
        content = execute(python, *args, capture=True)
        (results / name).write_text(content, encoding="utf-8", newline="\n")
        require_match(results / name, RESULTS / name)

    logging.info("Part A reproducing v0, source profiles and controlled comparisons")
    starter = out / "starter_kit"
    samples = starter / "corpus_sample"
    collect("v0_stdout.txt", starter / "fertility.py", "--corpus", f"eng={samples / 'eng_sample.txt'}",
            "--corpus", f"hin={samples / 'hin_sample.txt'}", "--tokenizer", "gpt2")
    collect("v0_precision.txt", "-c", """
import sys
from pathlib import Path
kit = Path(sys.argv[1])
sys.path.insert(0, str(kit))
from fertility import analyze, load_tokenizer, read_lines
encode = load_tokenizer("gpt2")
en, hi = [analyze(read_lines(kit / "corpus_sample" / f"{lang}_sample.txt"), encode) for lang in ("eng", "hin")]
print("English", en)
print("Hindi", hi)
print("Fertility ratio", hi[0] / en[0])
print("Ratio from displayed values", round(hi[0], 2) / round(en[0], 2))
print("Code point ratio", hi[1] / en[1])
""", starter)
    collect("corpus_candidates.json", work / "inspect_corpora.py", archives)
    execute(python, work / "prepare_corpus.py", "--archives", archives)
    require_match(results / "corpus_manifest.json", RESULTS / "corpus_manifest.json")
    for name, flag in (("ablations", ""), ("counts", "--counts"), ("lines", "--line-counts"),
                       ("aligned_controls", "--aligned")):
        collect(name + ".csv", work / "fertility_ablate.py", *([flag] if flag else []))

    logging.info("Part A evaluating four tokenizers, 10,000 paired draws and multilingual controls")
    execute(python, work / "evaluate.py", "--draws", "10000", "--seed", "1337")
    execute(python, work / "hindi_review.py")
    execute(python, work / "verify_controls.py")
    for name in ("evaluation.csv", "token_counts.csv", "domains.csv", "hindi_sensitivity.csv", "coverage.csv"):
        require_match(results / name, RESULTS / name)
    execute(python, "-m", "unittest", "discover", "-s", work)
    (CACHE / "tokenizers").mkdir(exist_ok=True)
    for path in tok.glob("*.json"):
        cached = CACHE / "tokenizers" / path.name
        if not cached.exists():
            shutil.copyfile(path, cached)
    logging.info("Part A regenerated results match the submitted evidence")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Default: rebuild A, recalculate B and verify saved C.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="Offline saved evidence checks and B/C tests")
    modes.add_argument("--full", action="store_true", help="Also regenerate C on Windows with a compatible NVIDIA GPU")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if sys.version_info[:2] != (3, 12) and not args.quick:
            raise RuntimeError("Use Python 3.12 for the pinned environments, or run --quick for offline checks.")
        if args.full and sys.platform != "win32":
            raise RuntimeError("--full requires Windows and a compatible NVIDIA GPU. Omit --full for CPU.")
        if args.quick:
            offline(None)
        else:
            CACHE.mkdir(exist_ok=True)
            out = Path(tempfile.mkdtemp(prefix="replay-", dir=CACHE))
            logging.info("Isolated output directory %s", out)
            offline(out)
            rebuild(out)
            if args.full:
                regenerate_pilot(out)
        mode = "offline verification" if args.quick else "full regeneration" if args.full else "core reproduction"
        logging.info("PASS - %s. Human ratings apply only to the saved worksheets.", mode)
        return 0
    except subprocess.CalledProcessError as exc:
        logging.error("FAIL - command exited %d: %s", exc.returncode, exc.cmd)
    except (OSError, HTTPException, ValueError, KeyError, RuntimeError, csv.Error, ZeroDivisionError) as exc:
        logging.error("FAIL - %s", exc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
