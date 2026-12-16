"""Batched greedy decoding for the pinned Qwen3-4B-Instruct-2507 GGUF."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import gguf
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import Tensor

from generate import CACHE, HASHES, LIMIT, chat
from gpu import Device

SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Wrong digest for {path.name}")


class Projections:
    def __init__(self, reader: gguf.GGUFReader, device: Device) -> None:
        self.device = device
        self.norms: dict[str, Tensor] = {}
        self.packed: dict[str, tuple[Any, int, int]] = {}
        self.embedding = next(t for t in reader.tensors if t.name == "token_embd.weight")
        sample = torch.Generator().manual_seed(2507)
        for t in reader.tensors:
            name = t.name.removesuffix(".weight")
            if t.tensor_type.name == "F32":
                self.norms[name] = torch.from_numpy(t.data.copy())
                continue
            stride = {"Q4_K": 144, "Q6_K": 210}[t.tensor_type.name]
            cols, rows = map(int, t.shape)
            if t.data.shape != (rows, cols//256 * stride):
                raise ValueError(f"Unexpected shape for {name}")
            self.packed[name] = device.upload(t.data), rows, stride
            x = torch.randn(9, cols, generator=sample)
            indices = [0, rows//2, rows-1]
            ref = torch.from_numpy(gguf.dequantize(t.data[indices], t.tensor_type))
            torch.testing.assert_close(self.linear(name, x)[:, indices], x @ ref.T, atol=2e-5, rtol=2e-5)
        logging.info(json.dumps({"projections_checked": len(self.packed)}))

    def embed(self, ids: Tensor) -> Tensor:
        t = self.embedding
        values = gguf.dequantize(t.data[ids.numpy().flatten()], t.tensor_type)
        return torch.from_numpy(values).view(*ids.shape, -1)

    def linear(self, name: str, x: Tensor) -> Tensor:
        address, rows, stride = self.packed[name]
        return self.device.project(address, x, rows, stride)

    def norm(self, name: str, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.norms[name], eps=1e-6)


class Qwen:
    def __init__(self, weights: Projections, tokenizer: Tokenizer) -> None:
        self.w = weights
        self.tokenizer = tokenizer
        self.inv_freq = 5_000_000.0 ** (-torch.arange(64, dtype=torch.float32) / 64)
        self.stops = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}

    def forward(self, ids: Tensor, starts: Tensor, offset: int, cache: Tensor) -> Tensor:
        batch, length = ids.shape
        end = offset + length
        pos = torch.arange(offset, end)
        freq = (pos[:, None] * self.inv_freq)[None, None, :, :]
        cos, sin = freq.cos(), freq.sin()
        keys = torch.arange(end)
        mask = (keys >= starts[:, None, None, None]) & (keys <= pos[:, None])
        hidden = self.w.embed(ids)
        for i in range(36):
            prefix = f"blk.{i}."
            x = self.w.norm(prefix + "attn_norm", hidden)

            def heads(name: str) -> Tensor:
                proj = self.w.linear(prefix + name, x).view(batch, length, -1, 128).transpose(1, 2)
                if name == "attn_v":
                    return proj
                a, b = self.w.norm(prefix + name + "_norm", proj).chunk(2, dim=-1)
                return torch.cat((a*cos - b*sin, b*cos + a*sin), dim=-1)

            q = heads("attn_q")
            k, v = cache[i]
            k[:, :, offset:end] = heads("attn_k")
            v[:, :, offset:end] = heads("attn_v")
            attn = F.scaled_dot_product_attention(
                q, k[:, :, :end].repeat_interleave(4, dim=1),
                v[:, :, :end].repeat_interleave(4, dim=1), attn_mask=mask)
            hidden += self.w.linear(prefix + "attn_output", attn.transpose(1, 2).reshape(batch, length, -1))
            x = self.w.norm(prefix + "ffn_norm", hidden)
            gated = F.silu(self.w.linear(prefix + "ffn_gate", x)) * self.w.linear(prefix + "ffn_up", x)
            hidden += self.w.linear(prefix + "ffn_down", gated)
        logits = self.w.linear("token_embd", self.w.norm("output_norm", hidden[:, -1]))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        return logits

    @torch.inference_mode()
    def check_cache(self) -> None:
        prompt = chat("Reply with one digit.", "What is 2 + 3?", instruct_2507=True)
        ids = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=False).ids])
        n = ids.size(1)
        cache = torch.empty((36, 2, 2, 8, n + 2, 128))
        full = self.forward(ids, torch.tensor([0]), 0, cache[:, :, :1])
        padded = torch.cat((F.pad(ids, (2, 0)), F.pad(ids, (0, 2))), dim=0)
        starts = torch.tensor([2, 0])
        self.forward(padded[:, :-1], starts, 0, cache)
        step = self.forward(padded[:, -1:], starts, n + 1, cache)
        torch.testing.assert_close(full[0], step[0], atol=0.002, rtol=0.001)
        answer = self.tokenizer.decode([int(full.argmax())])
        logging.info(json.dumps({"cache_check": "passed", "2+3_first_token": answer}))

    @torch.inference_mode()
    def replies(self, requests: list[tuple[str, str]], *, limit: int = LIMIT) -> list[dict[str, Any]]:
        encoded = [self.tokenizer.encode(chat(*p, instruct_2507=True), add_special_tokens=False).ids
                   for p in requests]
        width = max(map(len, encoded))
        starts = torch.tensor([width-len(row) for row in encoded])
        ids = torch.tensor([[0]*(width-len(row)) + row for row in encoded])
        cache = torch.empty((36, 2, len(requests), 8, width + limit, 128))
        answers: list[list[int]] = [[] for _ in requests]
        done: set[int] = set()
        for step in range(limit):
            offset = 0 if step == 0 else width + step - 1
            ids = self.forward(ids, starts, offset, cache).argmax(dim=1, keepdim=True)
            for index, token in enumerate(ids.flatten().tolist()):
                if token in self.stops:
                    done.add(index)
                if index not in done:
                    answers[index].append(token)
            if len(done) == len(requests):
                break
        return [{"text": self.tokenizer.decode(a, skip_special_tokens=False),
                 "input_tokens": len(inp), "output_tokens": len(a), "hit_limit": len(a) == limit}
                for inp, a in zip(encoded, answers, strict=True)]


def load() -> Qwen:
    torch.set_num_threads(5)
    path, tok = CACHE / "qwen4.gguf", CACHE / "qwen.json"
    verify(path, SHA256)
    verify(tok, HASHES[tok.name])
    tokenizer = Tokenizer.from_file(str(tok))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return Qwen(Projections(gguf.GGUFReader(str(path)), Device()), tokenizer)
