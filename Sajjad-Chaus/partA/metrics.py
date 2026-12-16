"""Counts and weighting rules for the tokenizer audit."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from unicodedata import normalize

Encoder = Callable[[str], Sequence[int]]


@dataclass(frozen=True)
class Settings:
    whitespace: bool = False
    keep_case: bool = False
    pooled: bool = False
    nfc: bool = True
    seed: int = 1337


@dataclass(frozen=True)
class Line:
    number: int
    text: str
    tokens: int
    words: int
    codepoints: int
    utf8_bytes: int


def measure(number: int, source: str, encode: Encoder, settings: Settings) -> Line:
    text = source.strip()
    if not text:
        raise ValueError(f"Empty observation on line {number}")
    if settings.nfc:
        text = normalize("NFC", text)
    if not settings.keep_case:
        text = text.lower()
    words = text.split() if settings.whitespace else text.split(" ")
    count = len(encode(text))
    if not count:
        raise ValueError(f"Encoder returned no tokens on line {number}")
    return Line(number, text, count, len(words), len(text), len(text.encode("utf-8")))


def rates(rows: Sequence[Line], *, pooled: bool) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot summarize an empty corpus")
    tokens = sum(row.tokens for row in rows)

    def rate(denominators: list[int]) -> float:
        if pooled:
            return tokens / sum(denominators)
        return sum(r.tokens / n for r, n in zip(rows, denominators, strict=True)) / len(rows)

    return {
        "per_word": rate([r.words for r in rows]),
        "per_codepoint": rate([r.codepoints for r in rows]),
        "per_byte": rate([r.utf8_bytes for r in rows]),
        "per_line": tokens / len(rows),
    }
