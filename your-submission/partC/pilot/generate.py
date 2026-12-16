"""Offline, fixed-decoding pilot on synthetic message-writing requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import onnxruntime as ort
    from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / ".cache" / "partC"
LANGUAGES = {"hi": "Hindi", "kn": "Kannada", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "mr": "Marathi"}
STYLE = " Use warm, everyday language. Sound natural and respectful, without forced slang."
LIMIT = 96
HASHES = {
    "qwen.onnx": "d43d836fc5e240df9013733ccd214972c5d21bd9ec47e574e4f1e359cf90aed0",
    "qwen.json": "e7a95fce95bf5b0946d0ddb3f9d7caa030b7e850bbe92b0edb26bcf563e9f3d5",
    "e5.onnx": "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "e5.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


def load_assets(name: str) -> tuple[ort.InferenceSession, Tokenizer]:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model, token_file = CACHE / (name + ".onnx"), CACHE / (name + ".json")
    for path in (model, token_file):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[path.name]:
                raise ValueError(f"Unexpected SHA-256 for {path.name}")
    config = ort.SessionOptions()
    config.intra_op_num_threads = 5
    config.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), config, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(token_file))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return session, tokenizer


def chat(system: str, user: str, *, instruct_2507: bool = False) -> str:
    suffix = "" if instruct_2507 else "<think>\n\n</think>\n\n"
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{suffix}")


def base_prompt(language: str) -> str:
    return f"Write only the requested short message in {language}. Keep all facts and digits unchanged."


class ReplyModel(Protocol):
    def reply(self, system: str, user: str) -> dict[str, Any]: ...


class Generator:
    def __init__(self, session: ort.InferenceSession, tokenizer: Tokenizer, *, limit: int = LIMIT) -> None:
        self.limit = limit
        self.model = session
        self.tokenizer = tokenizer
        self.inputs = {i.name for i in session.get_inputs()}
        self.stops = {tokenizer.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")}

    def reply(self, system: str, user: str) -> dict[str, Any]:
        import numpy as np

        tokens = self.tokenizer.encode(chat(system, user), add_special_tokens=False).ids
        ids = np.array([tokens], dtype=np.int64)
        cache = {k: np.empty((1, 8, 0, 128), dtype=np.float32)
                 for k in self.inputs if k.startswith("past_key_values.")}
        outputs = ["logits", *(k.replace("past_key_values.", "present.") for k in cache)]
        answer: list[int] = []
        for step in range(self.limit):
            length = len(tokens) + step
            feed = {"input_ids": ids, "attention_mask": np.ones((1, length), dtype=np.int64), **cache}
            if "position_ids" in self.inputs:
                feed["position_ids"] = np.arange(length - ids.shape[1], length, dtype=np.int64)[None, :]
            logits, *states = self.model.run(outputs, feed)
            token = int(logits[0, -1].argmax())
            if token in self.stops:
                break
            answer.append(token)
            ids = np.array([[token]], dtype=np.int64)
            cache = dict(zip(cache, states, strict=True))
        return {"text": self.tokenizer.decode(answer, skip_special_tokens=False),
                "input_tokens": len(tokens), "output_tokens": len(answer), "hit_limit": len(answer) == self.limit}


def run(generator: ReplyModel, dest: Path, *, rewriter: ReplyModel | None = None) -> None:
    if rewriter is None:
        rewriter = generator
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    with dest.open("x", encoding="utf-8", newline="\n") as out:
        for code, language in LANGUAGES.items():
            base = base_prompt(language)
            rewrite = f"Rewrite the message in {language}. Keep all facts and digits unchanged. Output only the rewrite."
            for case in cases:
                logging.info(json.dumps({"event": "generate", "language": code, "case": case["id"]}))
                neutral = generator.reply(base, case[code])
                results = {"neutral": neutral, "prompt": generator.reply(base + STYLE, case[code]),
                           "rewrite": rewriter.reply(rewrite + STYLE, neutral["text"])}
                for arm, result in results.items():
                    row = {"language": code, "case": case["id"], "arm": arm, **result}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file, never overwritten")
    args = parser.parse_args()
    try:
        run(Generator(*load_assets("qwen")), args.output)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logging.error(json.dumps({"event": "pilot_failed", "detail": str(exc)}))
        raise SystemExit(1) from exc
