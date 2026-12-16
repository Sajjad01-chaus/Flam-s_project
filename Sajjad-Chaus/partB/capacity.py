"""I use bytes throughout the L4 capacity calculations and convert units for display."""

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

LOG = Path(__file__).resolve().parents[2] / "starter_kit" / "bench" / "bench_log.csv"
GB, GIB = 10**9, 2**30
MAX_TOKENS = 4096
WEIGHT_BYTES = 4_200_000_000 * 2
KV_ELEMENTS = 2 * 28 * 8 * 128
KV_BYTES = KV_ELEMENTS * 2
FP8_KV_BYTES = KV_ELEMENTS


def cache_bytes(device_unit: int = GB, overhead_unit: int = GB) -> float:
    return 24 * device_unit * 0.92 - WEIGHT_BYTES - 1.6 * overhead_unit


@dataclass(frozen=True)
class Run:
    requests: int
    prompt: int
    generated: int
    seconds: float
    reported: float
    peak: float
    preempted: int
    p95_ms: float
    ttft_ms: float
    itl_ms: float

    @property
    def length(self) -> int:
        return self.prompt + self.generated

    @property
    def output_rate(self) -> float:
        return self.requests * self.generated / self.seconds

    @property
    def scaled_rate(self) -> float:
        return self.reported * self.generated / self.length

    @property
    def total_rate(self) -> float:
        return self.requests * self.length / self.seconds

    @property
    def implied_ms_delta(self) -> float:
        return 1000 * (self.requests * self.length / self.reported - self.seconds)

    @property
    def ideal_decode_rate(self) -> float:
        return self.requests * 1000 / self.itl_ms

    @property
    def median_based_seconds(self) -> float:
        return (self.ttft_ms + (self.generated - 1) * self.itl_ms) / 1000

    def cache_demand(self, pool: float) -> float:
        return self.requests * self.length * KV_BYTES / pool

    @classmethod
    def parse(cls, row: dict[str, str]) -> "Run":
        run = cls(int(row["num_requests"]), int(row["prompt_len"]), int(row["gen_len"]),
                  float(row["wall_clock_s"]), float(row["reported_tok_s"]),
                  float(row["kv_cache_util"]), int(row["preempted_seqs"]), float(row["e2e_ms_p95"]),
                  float(row["ttft_ms_p50"]), float(row["itl_ms_p50"]))
        if int(row["batch_size"]) != run.requests or min(run.requests, run.prompt, run.generated) <= 0:
            raise ValueError("Expected a positive, simultaneous batch with fixed token counts")
        if run.length > MAX_TOKENS or not 0 <= run.preempted <= run.requests or not 0 <= run.peak <= 1:
            raise ValueError("Invalid context length, preemptions or cache utilization")
        if any(not isfinite(x) or x <= 0 for x in (run.seconds, run.reported, run.p95_ms,
                                                  run.ttft_ms, run.itl_ms)):
            raise ValueError("Expected positive finite durations and throughput")
        return run


def read_runs(path: Path) -> list[Run]:
    runs: list[Run] = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        for row in reader:
            try:
                runs.append(Run.parse(row))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid benchmark line {reader.line_num}: {error}") from error
    if not runs:
        raise ValueError("Empty benchmark")
    return runs


@dataclass(frozen=True)
class WaveEstimate:
    seconds: float
    output_rate: float
    relative_change: float
    seconds_saved: float


def compare_waves(burst: Run, *waves: Run) -> WaveEstimate:
    if len(waves) < 2 or sum(w.requests for w in waves) != burst.requests:
        raise ValueError("At least two waves must cover exactly the burst")
    if any((w.prompt, w.generated) != (burst.prompt, burst.generated) for w in waves):
        raise ValueError("Waves must use the same request lengths as the burst")
    seconds = sum(w.seconds for w in waves)
    rate = burst.requests * burst.generated / seconds
    return WaveEstimate(seconds, rate, rate / burst.output_rate - 1, burst.seconds - seconds)


def report_scenarios(runs: list[Run]) -> None:
    long: dict[int, Run] = {}
    for run in runs:
        if (run.prompt, run.generated) == (3584, 512):
            if run.requests in long:
                raise ValueError(f"Expected one long run per batch size, found repeated {run.requests}")
            long[run.requests] = run

    print("Hypothetical scenarios for 3584 + 512 tokens")
    for n, tail in ((32, 8), (48, 24)):
        if {n, 24, tail} <= long.keys():
            estimate = compare_waves(long[n], long[24], long[tail])
            print(f"24 + {tail} vs {n}: {estimate.seconds:.2f} s, {estimate.output_rate:.3f} output/s, "
                  f"{estimate.relative_change:+.2%} throughput, {estimate.seconds_saved:+.2f} s saved")
    fp8_sequence = MAX_TOKENS * FP8_KV_BYTES
    print(f"FP8 payload: {FP8_KV_BYTES:,} bytes/token, {fp8_sequence / 2**20:.0f} MiB/sequence, "
          f"{cache_bytes() / fp8_sequence:.2f} sequences, {48 * fp8_sequence / GB:.3f} GB for 48")
    if 24 in long:
        r = long[24]
        print(f"Median timing illustration at 24: {r.ideal_decode_rate:.2f} decode tok/s, "
              f"{r.median_based_seconds:.2f} s, wall minus illustration {r.seconds - r.median_based_seconds:.2f} s")
    for n in (24, 32):
        if n not in long:
            continue
        r = long[n]
        initial = r.requests * r.prompt
        extra = r.preempted * r.prompt
        print(f"B4 prediction at batch {n} assuming one full replay per preempted sequence "
              f"({r.preempted} of {r.requests}): {initial:,} + {extra:,} "
              f"= {initial + extra:,} prompt positions processed ({extra / initial:+.2%})")


def report(runs: list[Run]) -> None:
    print(f"KV bytes per token {KV_BYTES:,}, per full sequence {KV_BYTES * MAX_TOKENS:,}")
    uninterrupted = [r for r in runs if r.preempted == 0]
    for label, device, overhead in (("GB/GB", GB, GB), ("GiB/GiB", GIB, GIB), ("GiB/GB", GIB, GB)):
        pool = cache_bytes(device, overhead)
        matches = sum(abs(r.cache_demand(pool) - r.peak) <= 0.005 for r in uninterrupted)
        print(f"Device/overhead {label}: {pool / GB:.5f} GB, {pool / KV_BYTES:.2f} tokens, "
              f"{pool / KV_BYTES / MAX_TOKENS:.3f} sequences, "
              f"peak matches without preemption {matches}/{len(uninterrupted)}")

    print("prompt  gen   n   total/s  logged/s  delta_ms   output/s   scaled/s   demand   peak  preempt  p95>wall")
    for run in runs:
        demand = run.cache_demand(cache_bytes())
        print(f"{run.prompt:6} {run.generated:4} {run.requests:3} {run.total_rate:9.3f} "
              f"{run.reported:9.1f} {run.implied_ms_delta:9.3f} {run.output_rate:10.4f} "
              f"{run.scaled_rate:10.4f} {demand:8.2%} {run.peak:6.0%} {run.preempted:8} "
              f"{'yes' if run.p95_ms > 1000 * run.seconds else 'no':>9}")
    for run in runs:
        if (run.prompt, run.generated, run.requests) == (3584, 512, 24):
            print(f"Long batch 24 | {run.reported:.1f} total tok/s | "
                  f"{run.output_rate:.3f} generated tok/s by time, {run.scaled_rate:.3f} by output share")
    print(f"Largest absolute time residual {max(abs(r.implied_ms_delta) for r in runs):.4f} ms")
    print(f"p95 exceeds wall time in {sum(r.p95_ms > 1000 * r.seconds for r in runs)}/{len(runs)} runs")
    report_scenarios(runs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG)
    args = parser.parse_args()
    try:
        report(read_runs(args.log))
    except (OSError, ValueError, csv.Error) as error:
        logging.error(json.dumps({"event": "capacity_audit_failed", "path": str(args.log), "detail": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s")
    raise SystemExit(main())
