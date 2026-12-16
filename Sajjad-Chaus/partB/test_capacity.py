"""Independent arithmetic and checks on the supplied fixed-length sweeps."""

import csv
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO

from capacity import (
    FP8_KV_BYTES, GIB, KV_BYTES, LOG, MAX_TOKENS, Run, cache_bytes, compare_waves, read_runs, report,
    report_scenarios,
)


class CapacityTests(unittest.TestCase):
    def test_memory_conventions(self) -> None:
        self.assertEqual(KV_BYTES, 112 * 1024)
        self.assertEqual(KV_BYTES * MAX_TOKENS, 448 * 1024**2)
        self.assertEqual(cache_bytes(), 12_080_000_000)
        for pool, expected in ((cache_bytes(), 25), (cache_bytes(GIB, GIB), 28), (cache_bytes(GIB), 29)):
            self.assertEqual(pool // (KV_BYTES * MAX_TOKENS), expected)

    def test_counter_across_entire_log(self) -> None:
        runs = read_runs(LOG)
        self.assertEqual(len(runs), 13)
        for run in runs:
            with self.subTest(prompt=run.prompt, batch=run.requests):
                self.assertLess(abs(run.implied_ms_delta), 5)
                self.assertAlmostEqual(run.scaled_rate, run.output_rate, delta=0.07)
                self.assertGreater(run.reported, 2 * run.output_rate)
        self.assertEqual(sum(r.p95_ms > 1000 * r.seconds for r in runs), 12)

    def test_peak_occupancy_and_fp8_budget(self) -> None:
        runs = [r for r in read_runs(LOG) if not r.preempted]
        self.assertEqual(len(runs), 11)
        for pool, expected in ((cache_bytes(), 11), (cache_bytes(GIB, GIB), 3), (cache_bytes(GIB), 3)):
            self.assertEqual(sum(round(r.cache_demand(pool), 2) == r.peak for r in runs), expected)
        sequence = FP8_KV_BYTES * MAX_TOKENS
        self.assertEqual(sequence, 224 * 1024**2)
        self.assertEqual(cache_bytes() // sequence, 51)
        self.assertEqual(48 * sequence, 11_274_289_152)

    def test_long_sweep_and_median_timing(self) -> None:
        runs = [r for r in read_runs(LOG) if r.prompt == 3584]
        best = max(runs, key=lambda r: r.output_rate)
        self.assertEqual(best.requests, 24)
        self.assertAlmostEqual(best.output_rate, 12288 / 61.16)
        self.assertAlmostEqual(best.scaled_rate, 1607.4 / 8)
        self.assertAlmostEqual(best.ideal_decode_rate, 249.81784, places=5)
        self.assertAlmostEqual(best.median_based_seconds, 49.59227)
        self.assertAlmostEqual(replace(best, generated=1).median_based_seconds, 0.5005)
        for r in runs:
            if r.requests <= 24:
                self.assertEqual(r.preempted, 0)
                self.assertAlmostEqual(r.peak, r.requests * 448 * 1024**2 / 12_080_000_000, delta=0.005)
            else:
                self.assertEqual(r.requests - r.preempted, 25)

    def test_two_wave_predictions(self) -> None:
        runs = {r.requests: r for r in read_runs(LOG) if r.prompt == 3584}
        for n, tail, seconds, saved, change in ((32, 8, 97.46, -2.75, -2.82), (48, 24, 122.32, 29.09, 23.78)):
            prediction = compare_waves(runs[n], runs[24], runs[tail])
            self.assertAlmostEqual(prediction.seconds, seconds)
            self.assertAlmostEqual(prediction.output_rate, n * 512 / seconds)
            self.assertAlmostEqual(prediction.seconds_saved, saved)
            self.assertAlmostEqual(prediction.relative_change * 100, change, places=2)
        for other in (replace(runs[48], generated=256), replace(runs[48], requests=47)):
            with self.assertRaises(ValueError):
                compare_waves(other, runs[24], runs[24])

    def test_report_scenarios(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            report(read_runs(LOG))
        for fragment in ("24 + 8 vs 32", "24 + 24 vs 48",
                         "51.43 sequences", "wall minus illustration 11.57 s"):
            self.assertIn(fragment, output.getvalue())

    def test_prompt_replay_predictions(self) -> None:
        long = {r.requests: r for r in read_runs(LOG) if r.prompt == 3584}
        for run, equation in (
            (long[24], "86,016 + 0 = 86,016 prompt positions processed (+0.00%)"),
            (long[32], "114,688 + 25,088 = 139,776 prompt positions processed (+21.88%)"),
            (replace(long[32], preempted=0), "114,688 + 0 = 114,688 prompt positions processed (+0.00%)"),
            (replace(long[32], preempted=4), "114,688 + 14,336 = 129,024 prompt positions processed (+12.50%)"),
        ):
            with self.subTest(batch=run.requests, preempted=run.preempted):
                with redirect_stdout(StringIO()) as output:
                    report_scenarios([run])
                self.assertIn(f"B4 prediction at batch {run.requests}", output.getvalue())
                self.assertIn(equation, output.getvalue())

    def test_invalid_observations(self) -> None:
        with LOG.open(encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        for key, value in (("num_requests", "2"), ("wall_clock_s", "0"), ("reported_tok_s", "nan"),
                           ("kv_cache_util", "1.02"), ("preempted_seqs", "-1"), ("gen_len", "4096"),
                           ("ttft_ms_p50", "inf"), ("itl_ms_p50", "0")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Run.parse({**row, key: value})


if __name__ == "__main__":
    unittest.main()
