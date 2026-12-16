"""Pinned plain-text tokenizers. No model weights or repository code are loaded."""

import hashlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import requests
import tiktoken
from tokenizers import Tokenizer

from metrics import Encoder
from prepare_corpus import CACHE


@dataclass(frozen=True)
class Asset:
    repo: str
    revision: str
    sha256: str

    def local_file(self, directory: Path) -> Path:
        path = directory / (self.repo.split("/")[-1] + ".json")
        if path.is_file():
            data = path.read_bytes()
        else:
            url = f"https://huggingface.co/{self.repo}/resolve/{self.revision}/tokenizer.json"
            response = requests.get(url, timeout=(20, 120))
            response.raise_for_status()
            data = response.content
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"Tokenizer checksum mismatch for {self.repo}")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        return path


ASSETS = {
    "qwen3": Asset(
        "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
    "deepseek-r1": Asset(
        "deepseek-ai/DeepSeek-R1", "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad",
        "ecb6f9fc369894346f0511f4074ca75cee5cd5f3b06d02f1ba35fcd39f8e121d",
    ),
}
MODELS = ("gpt2", "o200k_base", *ASSETS)


@dataclass(frozen=True)
class Codec:
    encode: Encoder
    decode: Callable[[Sequence[int]], str]

    def checked_count(self, text: str, key: str) -> int:
        ids = self.encode(text)
        if not ids or self.decode(ids) != text:
            raise ValueError(f"Non-reversible or empty encoding at {key}")
        return len(ids)


def load_codec(name: str) -> Codec:
    if name in ASSETS:
        path = ASSETS[name].local_file(CACHE / "tokenizers")
        tok = Tokenizer.from_file(str(path))
        tok.no_padding()
        tok.no_truncation()
        return Codec(
            lambda text: tok.encode(text, add_special_tokens=False).ids,
            lambda ids: tok.decode(list(ids), skip_special_tokens=False),
        )
    if name not in MODELS:
        raise ValueError(f"Unknown tokenizer {name}")
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CACHE / "tiktoken"))
    enc = tiktoken.get_encoding(name)
    return Codec(enc.encode_ordinary, lambda ids: enc.decode(list(ids)))
