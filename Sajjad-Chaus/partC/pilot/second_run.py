"""I use the 4B model for both direct replies and the original 0.6B model for rewriting."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from generate import Generator, HERE, LANGUAGES, LIMIT, STYLE, base_prompt, load_assets, run

Pair = tuple[str, str]


def prompts() -> list[Pair]:
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    return [(base_prompt(language) + style, case[code])
            for code, language in LANGUAGES.items() for case in cases for style in ("", STYLE)]


def direct(path: Path, limit: int = LIMIT) -> None:
    from qwen4 import load

    if path.exists():
        raise FileExistsError(path)
    model = load()
    model.check_cache()
    requests = prompts()
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for start in range(0, len(requests), 8):
            batch = requests[start:start+8]
            results = model.replies(batch, limit=limit)
            for pair, result in zip(batch, results, strict=True):
                row = {"request": pair, "result": result, "limit": limit}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            logging.info(json.dumps({"direct_replies": start + len(batch)}))


class SavedReplies:
    def __init__(self, path: Path, limit: int = LIMIT) -> None:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if [tuple(row["request"]) for row in rows] != prompts():
            raise ValueError("Saved requests differ from the pilot or are incomplete")
        if any(row.get("limit", LIMIT) != limit for row in rows):
            raise ValueError("Direct and rewrite token limits must match")
        self.results = {tuple(row["request"]): row["result"] for row in rows}

    def reply(self, system: str, user: str) -> dict[str, Any]:
        return self.results[system, user]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, required=True, help="4B intermediate JSONL")
    parser.add_argument("--limit", type=int, choices=(LIMIT, 192), default=LIMIT,
                        help="Maximum new tokens per generation in both stages")
    parser.add_argument("--finish", type=Path, help="Use an existing intermediate to add rewrites")
    args = parser.parse_args()
    try:
        if args.finish is None:
            direct(args.direct, args.limit)
        else:
            run(SavedReplies(args.direct, args.limit), args.finish,
                rewriter=Generator(*load_assets("qwen"), limit=args.limit))
    except (OSError, ValueError, KeyError, ImportError, AssertionError, RuntimeError) as exc:
        logging.error(json.dumps({"event": "second_pilot_failed", "detail": str(exc)}))
        raise SystemExit(1) from exc
