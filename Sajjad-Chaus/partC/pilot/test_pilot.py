"""I check the pilot protocol, the saved results and cases the automatic checks miss."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from check import digits, load_rows, script_flag
from generate import HERE, LANGUAGES, LIMIT, STYLE, base_prompt, chat, run
from second_run import SavedReplies, prompts
from summary import ROUND2_SEED, ROUND3_SEED, compare_limits, decode_review, hindi_review, summarize


class PilotTests(unittest.TestCase):
    def test_six_language_inputs(self) -> None:
        cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len({c["id"] for c in cases}), 4)
        self.assertEqual(len(LANGUAGES), 6)
        for case in cases:
            for code in LANGUAGES:
                with self.subTest(language=code, task=case["id"]):
                    self.assertEqual(digits(case[code]), case["digits"])
                    self.assertFalse(script_flag(code, case[code]))

    def test_script_is_not_language(self) -> None:
        self.assertFalse(script_flag("mr", "बुकिंग अभी पक्की नहीं हुई है।"))
        self.assertTrue(script_flag("te", "The fee is 40."))
        self.assertTrue(script_flag("hi", "40"))

    def test_digits_and_template(self) -> None:
        self.assertEqual(digits("सुबह ९ से शाम ६ बजे"), ["9", "6"])
        self.assertNotEqual(digits("6 to 9"), ["9", "6"])
        self.assertTrue(chat("test", "request").endswith("<think>\n\n</think>\n\n"))

    def test_incomplete_input(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "none.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_rows(path, {"delay": {}})

    def test_same_prompts_with_separate_rewriter(self) -> None:
        self.assertEqual(chat("a", "b", instruct_2507=True), chat("a", "b").split("<think>")[0])
        pairs = prompts()
        self.assertEqual(len(set(pairs)), 48)
        for (base, user), (styled, same_user) in zip(pairs[::2], pairs[1::2], strict=True):
            self.assertEqual(base + STYLE, styled)
            self.assertEqual(user, same_user)
        self.assertEqual(pairs[0][0], base_prompt("Hindi"))

        class Echo:
            def reply(self, system: str, user: str) -> dict[str, str]:
                return {"text": system + user}

        with TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"
            results = path.with_name("combined.jsonl")
            rows = [json.dumps({"request": pair, "result": {"text": str(i)}})
                    for i, pair in enumerate(pairs)]
            path.write_text("\n".join(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "limits must match"):
                SavedReplies(path, limit=192)
            run(SavedReplies(path), results, rewriter=Echo())
            output = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(output), 72)
            for i, row in enumerate(output[2::3]):
                self.assertTrue(row["text"].startswith("Rewrite the message"))
                self.assertTrue(row["text"].endswith(STYLE + str(2*i)))
            path.write_text("\n".join(rows[::-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Saved requests"):
                SavedReplies(path)

    def test_explicit_direct_budget(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"
            rows = [{"request": pair, "result": {"text": "sample"}, "limit": 192}
                    for pair in prompts()]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(SavedReplies(path, 192).reply(*prompts()[0])["text"], "sample")
            with self.assertRaisesRegex(ValueError, "limits must match"):
                SavedReplies(path)
            rows[-1]["limit"] = 96
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "limits must match"):
                SavedReplies(path, 192)

    def test_summary_rejects_wrong_ceiling(self) -> None:
        with self.assertRaisesRegex(ValueError, "limit flag"):
            summarize(HERE / "replies_4b.jsonl", review_path=None, limit=192)

    def test_third_review_and_paired_limits(self) -> None:
        path = HERE / "replies_4b_192.jsonl"
        previous = HERE / "replies_4b.jsonl"
        review_path = HERE / "hindi_ratings_4b_192.json"
        review = json.loads(review_path.read_text(encoding="utf-8"))
        self.assertEqual(len(review["ratings"]), 16)
        rows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
        hindi = [r for r in rows if r["language"] == "hi"]
        ratings, choices = decode_review(hindi, review, ROUND3_SEED)
        self.assertEqual(choices, {"delay": "None usable", "fee": "prompt", "hours": "prompt", "pending": "prompt"})
        self.assertEqual(list(ratings.values()).count("ok"), 5)
        self.assertFalse(any(r["hit_limit"] for r in hindi if choices[r["case"]] == r["arm"]))
        with self.assertRaisesRegex(ValueError, "worksheet"):
            decode_review(hindi, json.loads((HERE / "hindi_ratings_4b.json").read_text()), ROUND3_SEED)
        with redirect_stdout(StringIO()) as report:
            summarize(path, review_path=review_path, seed=ROUND3_SEED, limit=192)
            compare_limits(previous, path)
        self.assertIn("Style vs neutral (24 requests) | input +15 tokens/request", report.getvalue())
        self.assertIn("generated 2,177 to 3,020 (+38.7%, +35.1 tokens/reply)", report.getvalue())
        self.assertIn("Combined generated tokens for neutral + rewrite: 4069", report.getvalue())
        old = list(map(json.loads, previous.read_text(encoding="utf-8").splitlines()))
        for a, b in zip(old, rows, strict=True):
            if a["arm"] != "rewrite" and not a["hit_limit"]:
                self.assertEqual(a, b)
        self.assertEqual([sum(r["hit_limit"] for r in rows if r["arm"] == arm)
                          for arm in ("neutral", "prompt", "rewrite")], [0, 6, 1])

    def test_stored_grid(self) -> None:
        path = HERE / "replies.jsonl"
        cases = {r["id"]: r for r in json.loads((HERE / "cases.json").read_text(encoding="utf-8"))}
        rows = load_rows(path, cases)
        self.assertEqual(len(rows), 72)
        for row in rows:
            self.assertTrue(0 <= row["output_tokens"] <= LIMIT)
            self.assertEqual(row["hit_limit"], row["output_tokens"] == LIMIT)
        with redirect_stdout(StringIO()):
            summarize(path)

    def test_blind_hindi_ratings_match_only_original_outputs(self) -> None:
        lines = (HERE / "replies.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [r for r in map(json.loads, lines) if r["language"] == "hi"]
        review = json.loads((HERE / "hindi_ratings.json").read_text(encoding="utf-8"))
        decoded = hindi_review(rows, review)
        self.assertEqual(len(decoded), 12)
        self.assertEqual(list(decoded.values()).count("minor"), 4)
        self.assertEqual(list(decoded.values()).count("major"), 8)
        for case in ("delay", "fee", "hours", "pending"):
            self.assertEqual(decoded[case, "prompt"], "major")
            self.assertEqual(review["ratings"][case + "-win"], "None usable")
        with self.assertRaisesRegex(ValueError, "worksheet"):
            hindi_review(rows[::-1], review)
        del review["ratings"]["fee-A"]
        with self.assertRaisesRegex(ValueError, "fee-A"):
            hindi_review(rows, review)

    def test_second_review_choices_and_limits(self) -> None:
        path = HERE / "replies_4b.jsonl"
        review_path = HERE / "hindi_ratings_4b.json"
        review = json.loads(review_path.read_text(encoding="utf-8"))
        self.assertEqual(len(review["ratings"]), 16)
        self.assertFalse(any(key.endswith("-note") for key in review["ratings"]))
        rows = [r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r["language"] == "hi"]
        ratings, choices = decode_review(rows, review, ROUND2_SEED)
        self.assertEqual(choices, {"delay": "Unsure", "fee": "neutral", "hours": "prompt", "pending": "prompt"})
        self.assertEqual(list(ratings.values()).count("ok"), 3)
        picked = [r for r in rows if r["arm"] == choices[r["case"]]]
        self.assertEqual([r["case"] for r in picked if r["hit_limit"]], ["hours", "pending"])
        with redirect_stdout(StringIO()):
            summarize(path, review_path=review_path, seed=ROUND2_SEED)
        with self.assertRaisesRegex(ValueError, "worksheet"):
            hindi_review(rows, json.loads((HERE / "hindi_ratings.json").read_text(encoding="utf-8")))
        review["ratings"]["fee-win"] = "A"
        with self.assertRaisesRegex(ValueError, "usable reply"):
            decode_review(rows, review, ROUND2_SEED)


if __name__ == "__main__":
    unittest.main()
