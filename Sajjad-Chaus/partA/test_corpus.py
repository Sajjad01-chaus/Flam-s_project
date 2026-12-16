"""Corpus integrity, tokenizer and paired sampling checks."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from encoders import ASSETS, MODELS, load_codec
from evaluate import SPLITS, Record, domain_summary, paired_interval
from prepare_corpus import LANGS, RESULTS, SIZES, canonical, load_split, validate


class CorpusTests(unittest.TestCase):
    def test_domain_ratio_pools_counts_and_checks_ids(self) -> None:
        rows = [dict.fromkeys(LANGS, "example") | {"id": key, "domain": "chat"} for key in ("1", "2")]
        rows[0]["hin_Deva"] = "नमस्ते"
        counts: list[Record] = [
            {"id": key, "x_eng_Latn": en, "x_hin_Deva": hi, "x_kan_Knda": 4, "x_tam_Taml": 6}
            for key, en, hi in (("1", 1, 3), ("2", 9, 12))
        ]
        result = domain_summary("demo", rows, counts, ["x"])
        hindi, = (r for r in result if r["language"] == "hin_Deva")
        self.assertEqual(hindi["relative_to_english"], 1.5)
        self.assertEqual(hindi["ascii_only"], 1)
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            domain_summary("demo", rows, counts[::-1], ["x"])

    def test_flores_dev_and_evaluation_are_disjoint(self) -> None:
        dev, test = load_split("flores_dev"), load_split("flores_devtest")
        for field in ("group", *LANGS):
            self.assertTrue({r[field] for r in dev}.isdisjoint(r[field] for r in test), field)

    def test_validation(self) -> None:
        row = dict.fromkeys(("id", "domain", "group", *LANGS), "ok")
        validate([row], 1)
        with self.assertRaises(ValueError):
            validate([row, row], 2)
        for value in ("  ", "\ufffd"):
            with self.assertRaises(ValueError):
                validate([{**row, "tam_Taml": value}], 1)
        del row["hin_Deva"]
        with self.assertRaises(ValueError):
            validate([row], 1)

    def test_text_policy(self) -> None:
        self.assertEqual(canonical("  Cafe\u0301  GPU\t"), "Café  GPU")

    def test_bad_tokenizer_digest(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "DeepSeek-R1.json").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                ASSETS["deepseek-r1"].local_file(root)

    def test_paired_resampling(self) -> None:
        data = np.array([[[1, 5], [10, 20]], [[7, 14], [4, 8]], [[2, 9], [3, 6]]])
        rng = np.random.default_rng(1337)
        draws = data[rng.integers(3, size=(259, 3))].sum(axis=1)
        expected = np.percentile(draws / draws[:, :, :1], [2.5, 97.5], axis=0)
        np.testing.assert_allclose(paired_interval(data, 259, 1337), expected)

    def test_dev_round_trip(self) -> None:
        dev = load_split("flores_dev")
        for name in MODELS:
            codec = load_codec(name)
            for row in dev:
                for lang in LANGS:
                    codec.checked_count(canonical(row[lang]), f"{name}/{row['id']}/{lang}")

    def test_complete_score_grid(self) -> None:
        with (RESULTS / "token_counts.csv").open(encoding="utf-8") as stream:
            counts = list(csv.DictReader(stream))
        with (RESULTS / "evaluation.csv").open(encoding="utf-8") as stream:
            summary = list(csv.DictReader(stream))
        ids = {r["id"] for split in SPLITS for r in load_split(split)}
        self.assertEqual(len(counts), sum(SIZES[name] for name in SPLITS))
        self.assertEqual({r["id"] for r in counts}, ids)
        self.assertEqual(len(summary), len(SPLITS) * len(MODELS) * len(LANGS))
        for split in SPLITS:
            keys = {r["id"] for r in load_split(split)}
            for model in MODELS:
                totals = {
                    lang: sum(int(r[f"{model}_{lang}"]) for r in counts if r["id"] in keys)
                    for lang in LANGS
                }
                for lang, total in totals.items():
                    item, = (r for r in summary if (r["split"], r["tokenizer"], r["language"])
                             == (split, model, lang))
                    self.assertEqual(int(item["tokens"]), total)
                    self.assertAlmostEqual(float(item["relative_to_english"]), total / totals["eng_Latn"])
                    self.assertAlmostEqual(float(item["per_word"]), total / int(item["words"]))
                    self.assertAlmostEqual(float(item["per_byte"]), total / int(item["utf8_bytes"]))


if __name__ == "__main__":
    unittest.main()
