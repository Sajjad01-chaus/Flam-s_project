# Part B · What one L4 delivered

**One L4 delivered about 201 generated tokens/s at batch 24**, the highest rate in the long-prompt sweep. The displayed 1,607.4 tokens/s includes the input. I’d test two groups of 24 for a burst of 48. The same approach slows a burst of 32 in my calculation.

I ran `python -B Sajjad-Chaus/partB/capacity.py` from the repository root. The [calculations](capacity.py) use `model_spec.md` and all 13 runs in `bench_log.csv` from `starter_kit/bench/`. I use `output/s` for goodput, the number of generated tokens divided by the full run time including prompt processing. I compare `demand` (space needed if all sequences finish together) with `peak` (observed cache utilization). The split and replay scenarios are predictions.

## B1 · How many full sequences fit?

The key-value (KV) cache stores past attention keys and values so the model can reuse them as it generates a reply. Each token needs a key and a value at every layer. With grouped-query attention, 24 query heads share eight KV heads. I count the eight heads that store keys and values.

| Quantity | Calculation | Result |
| --- | --- | ---: |
| KV per token | 2 tensors × 28 layers × 8 KV heads × 128 elements × 2 fp16 bytes | 114,688 B = 112 KiB |
| KV per full sequence | 4,096 × 114,688 | 469,762,048 B = 448 MiB |
| Allowed device memory | 24 GB × 0.92 | 22.08 GB |
| Weights | 4.2 billion parameters × 2 bytes | 8.40 GB |
| KV budget | 22.08 − 8.40 − 1.60 runtime | 12.08 GB ≈ 11.25 GiB |
| Full sequences | 12,080,000,000 / 469,762,048 | 25.715 → **25** |

The specification uses GB, so the primary calculation uses 10⁹ bytes per GB. Reinterpreting both the device and overhead labels as GiB (2³⁰ bytes) gives 13.590 GB of cache and 28.93 full sequences, or **28**. Reinterpreting just the device gives 13.708 GB and **29**. The parameter count stays decimal throughout. These estimates assume independent, unshared caches and ignore block rounding. The overhead is approximate.

**My check against the log.** I divided the full batch's KV bytes by the estimated pool for each run without preemptions. Assuming all requests approach full length together, the decimal estimate matches **11 of 11** logged peaks within half a percentage point, the rounding tolerance for a two-decimal fraction. Each GiB interpretation matches only 3 of 11. At short batch 64 the decimal prediction is 46.67% versus 47% logged. At long batch 24 it is 11.274 GB / 12.08 GB = 93.33% versus 93%. Working backwards gives 24 / 0.93 ≈ 25.81 full sequences, within 0.1 of the estimate before flooring.

At long batches 32 and 48, subtracting distinct preempted sequences leaves 25 in each run. That agrees with the estimate, although a count of requests never preempted does not measure simultaneous residency. Peak block usage of 97% is consistent with 25 / 25.715 ≈ 97.2%. Rounding, block allocation and when the peak was sampled limit the precision of this comparison.

**Capacity cross-check.** The estimated pool holds about 105,329 token slots (12.08 billion / 114,688). The batch-24 peak implies about 105,703 (24 × 4,096 / 0.93). I’d check allocated GPU cache blocks × tokens per block. If the server has at least 131,072 usable slots, all 32 full sequences could fit and I’d investigate scheduler limits.

For the [routing decision](../partA/memo.md), every 1,024 additional cached positions would take 112 MiB per request on this model. The benchmark has no language labels and the production tokenizer is unknown, so the calculation cannot assign a concurrency penalty to Hindi.

## B2 · Why throughput falls after batch 24

All six runs use 3,584 input and 512 output tokens per request. Latencies are in milliseconds. TTFT is time to first token, ITL is inter-token latency and E2E is end-to-end latency.

| Batch | Wall (s) | Output tok/s | Peak KV | Sequences preempted | TTFT p50 | ITL p50 | E2E p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 28.98 | 70.67 | 16% | 0 | 483.2 | 51.33 | 32,673.3 |
| 8 | 36.30 | 112.84 | 31% | 0 | 519.0 | 62.26 | 39,982.9 |
| 16 | 49.97 | 163.94 | 62% | 0 | 498.3 | 77.20 | 54,602.1 |
| 24 | 61.16 | **200.92** | 93% | 0 | 500.5 | 96.07 | 69,221.3 |
| 32 | 94.71 | 172.99 | 97% | 7 | 636.9 | 101.79 | 97,465.7 |
| 48 | 151.41 | 162.31 | 97% | 23 | 955.4 | 100.00 | 105,427.5 |

From 16 to 24, output rate rises even as the median gap between tokens grows. From 24 to 32, 33% more output takes 55% more time, cutting throughput 13.9%. At 48 the decline from the peak reaches 19.2%. Median ITL barely changes from 32 to 48 while TTFT grows by half. Median active decoding speed alone misses the extra time requests can spend waiting.

The 32 **prompts alone** would require 32 × 3,584 × 114,688 = 13.15 GB if resident together without sharing. Full sequences at batches 32 and 48 would need 124% and 187% of the pool. Preemptions rise as cache usage plateaus, consistent with memory pressure. If the scheduler discards a request’s cached state, resuming it can require processing the same prompt again. I’d test that hypothesis in B4. The log alone cannot separate the time spent recomputing, restoring cached state, waiting or competing for compute.

**Timing caveat.** In 12 of 13 rows, p95 E2E exceeds wall time. Even the single-request run says 12.864 s versus 10.94 s. That cannot hold if both measure the same start and completion window. I’d verify the harness timestamps before setting a latency target. The throughput arithmetic below uses the supplied wall times consistently.

### Which bursts benefit from splitting?

I modelled a simple change. I’d admit 24 requests, wait until they finish, then admit the rest. I assumed each group repeats its logged time with negligible delay between groups. To estimate goodput, I divided the same total output by the sum of the two group times.

| Burst | Logged wall | Predicted wall | Logged → predicted output tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| 32 → 24 + 8 | 94.71 s | 61.16 + 36.30 = 97.46 s | 172.99 → 168.11 | **−2.82%** |
| 48 → 24 + 24 | 151.41 s | 61.16 + 61.16 = 122.32 s | 162.31 → 200.92 | **+23.78%** |

At 32 the split already loses 2.75 s. At 48 the estimated gain disappears if handoff and other delays add 29.09 s. That margin compares two schedules and cannot isolate the cost of preemption. The second group waits about 61 s for admission. I’d repeat both bursts with client-side queue time included, and test a rolling cap separately because it can refill slots before the first group finishes.

<details>
<summary>Optional calculation for lower precision cache storage</summary>

With FP16 weights unchanged, storing only the KV cache in FP8 halves its payload to 57,344 bytes/token or 224 MiB per full sequence. An unchanged 12.08 GB pool would fit 51 full sequences before scale and allocation overhead. Batch 48 would require 11.274 GB, leaving about 0.806 GB. I’d verify backend support, calibrate scales and check answer quality against FP16. Throughput remains unmeasured. [FP8 implementation example and scaling considerations](https://docs.vllm.ai/en/v0.10.1/features/quantization/quantized_kvcache.html)

</details>

## B3 · What the harness counts

I found that `reported_tok_s` counts **(prompt + generated tokens) × requests / wall seconds**. I divided the total token count in each row by its reported rate. The implied duration differed from the logged time by at most 4.80 ms, within half a 0.01 s display increment. I calculated goodput two ways, once without using the reported rate and once without using the logged time. Both use the same run.

| Long batch 24 | Calculation | Tokens/s |
| --- | --- | ---: |
| All tokens | 24 × 4,096 / 61.16 | 1,607.325 vs 1,607.4 logged |
| Generated, from counts | 24 × 512 / 61.16 | 200.916 |
| Generated, from counter | 1,607.4 × 512 / 4,096 | 200.925 |

**Timing cross-check.** If all 24 sequences decoded continuously at the median 96.07 ms per token, they would emit 24 × 1,000 / 96.07 = **249.82 tok/s** during decode. This illustration gives no upper bound. Adding median TTFT to 511 median gaps gives 0.5005 + 511 × 0.09607 = 49.59 s, 11.57 s below wall time. Medians cannot reconstruct the last completion or the number of active requests over time. The gap cannot be assigned to prefill, especially given the timing inconsistency in B2.

**Batch 16 reverses the conclusion.** The counter rises from 883.2 to 1,311.4 tok/s (+48.5%) going from short to long. Output accounts for one third of the short tokens and one eighth of the long ones. The generated rate falls from 16 × 256 / 13.91 = **294.46** to 16 × 512 / 49.97 = **163.94 tok/s** (−44.3%). Both input and output lengths change. The sweep cannot isolate prompt length or measure GPU utilization. I’d hold reply length and concurrency fixed in a prompt-length experiment and collect device telemetry.

**Batch 48 misses the projection.** At the long workload's 1/8 output fraction, the report's 3,200 total tok/s would imply 400 generated tok/s. The log gives 1,298.5 total and 24,576 / 151.41 = **162.31 generated tok/s**, 59.4% below that prediction. Even the reported “best” of about 1,600 applies only to the long sweep. Short batch 64 reached 2,267.3 total and 755.72 generated tok/s. Neither peak establishes a rate for mixed traffic.

## B4 · Did preemption cause extra prompt work?

I’d instrument the model executor to count **original prompt positions processed per run**. I’d include repeats and exclude padding and generated positions. With isolated traffic and prefix sharing disabled, I’d expect 24 × 3,584 = 86,016 at batch 24 without preemption. At batch 32, the baseline is 32 × 3,584 = 114,688. If seven sequences are again preempted and each replays its full prompt once, I’d expect **114,688 + 7 × 3,584 = 139,776 (+21.88%)**. A count near 114,688 despite preemptions would argue against substantial replay. I’d then investigate waiting or cache restoration. The count alone cannot tell me how much of the slowdown replay caused.
