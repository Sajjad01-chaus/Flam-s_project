"""Small controls and regression tests against the supplied benchmark."""

import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

import tiktoken

from fertility_ablate import SAMPLES, evaluate, experiments, read_source, word_totals
from metrics import Line, Settings, measure, rates


class MetricTests(unittest.TestCase):
    def test_word_length_uses_non_whitespace_codepoints(self) -> None:
        texts = ("A  b\tकि!", "cafe\u0301\u00a0द")
        rows = [measure(i, text, str.encode, Settings()) for i, text in enumerate(texts, 1)]
        self.assertEqual(word_totals(rows), (10, 5))

    def test_whitespace_changes_only_denominator(self) -> None:
        text = "a  b"
        old = measure(1, text, str.encode, Settings())
        new = measure(1, text, str.encode, Settings(whitespace=True))
        self.assertEqual(old.text, new.text)
        self.assertEqual(old.tokens, new.tokens)
        self.assertEqual((old.words, new.words), (3, 2))
        self.assertEqual(measure(1, "a\tb", str.encode, Settings(whitespace=True)).words, 2)

    def test_weighting(self) -> None:
        rows = [Line(1, "a", 3, 1, 1, 1), Line(2, "a b c", 3, 3, 5, 5)]
        self.assertEqual(rates(rows, pooled=False)["per_word"], 2)
        self.assertEqual(rates(rows, pooled=True)["per_word"], 1.5)

    def test_input_validation(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.txt"
            path.write_text("  \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonblank"):
                read_source(path, None)
            path.write_text("one\n\nthree\n", encoding="utf-8")
            self.assertEqual(read_source(path, [3, 1]), [(3, "three"), (1, "one")])
            for selection in ([2], [1, 1], [4]):
                with self.assertRaisesRegex(ValueError, "line numbers"):
                    read_source(path, selection)

    def test_nfc_positive_control(self) -> None:
        encode = tiktoken.get_encoding("gpt2").encode
        raw = measure(1, "cafe\u0301", encode, Settings(nfc=False))
        nfc = measure(1, "cafe\u0301", encode, Settings())
        self.assertEqual((raw.codepoints, raw.tokens), (5, 4))
        self.assertEqual((nfc.codepoints, nfc.tokens), (4, 3))

    def test_sample_controls(self) -> None:
        encode = tiktoken.get_encoding("gpt2").encode
        for language in ("eng", "hin"):
            source = read_source(SAMPLES / f"{language}_sample.txt", None)
            self.assertEqual(len(source), 10)
            self.assertTrue(all(text == normalize("NFC", text) for _, text in source))
            runs = {
                name: evaluate({language: source}, encode, option)[language]
                for name, option in experiments(0).items()
            }
            for name in ("no_nfc", "seed", "pooled"):
                self.assertEqual(runs["v0"], runs[name])
            old_words = sum(row.words for row in runs["v0"])
            new_words = sum(row.words for row in runs["whitespace"])
            self.assertEqual(old_words - new_words, 1)
            self.assertEqual(sum(row.tokens for row in runs["case"]), 96 if language == "eng" else 459)

    def test_v0_word_ratio_ignores_pair_order(self) -> None:
        encode = tiktoken.get_encoding("gpt2").encode
        english = read_source(SAMPLES / "eng_sample.txt", [4, 5, 8])
        for order in ([7, 6, 4], [4, 7, 6]):
            with self.subTest(hindi_order=order):
                hindi = read_source(SAMPLES / "hin_sample.txt", order)
                rows = evaluate({"eng": english, "hin": hindi}, encode, Settings())
                self.assertEqual([row.number for row in rows["hin"]], order)
                en = rates(rows["eng"], pooled=False)["per_word"]
                hi = rates(rows["hin"], pooled=False)["per_word"]
                self.assertAlmostEqual(hi / en, 6.225, places=12)

    def test_original_script_parity(self) -> None:
        sys.path.insert(0, str(SAMPLES.parent))
        try:
            import fertility
        finally:
            sys.path.pop(0)
        for seed in (1337, 0, 42):
            for lang in ("eng", "hin"):
                random.seed(seed)
                encode = fertility.load_tokenizer("gpt2")
                path = SAMPLES / f"{lang}_sample.txt"
                original = fertility.analyze(fertility.read_lines(str(path)), encode)
                rows = evaluate({lang: read_source(path, None)}, encode, Settings())[lang]
                summary = rates(rows, pooled=False)
                self.assertEqual(original, (summary["per_word"], summary["per_codepoint"]))


if __name__ == "__main__":
    unittest.main()
