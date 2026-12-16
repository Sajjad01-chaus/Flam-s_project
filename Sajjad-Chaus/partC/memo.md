# Part C · Test prompting first for more natural replies

**Recommendation.** I’d test a style prompt on FLM-4B in Hindi and Kannada. It needs no training or second model and is easy to roll back. For Tamil, Telugu, Bengali and Marathi, I’d screen for changed numbers, script errors and copied requests. I’d hold launch until native speakers can assess meaning and tone.

**Why check facts first?** In a [local Qwen pilot](pilot/README.md), one Hindi reply I chose invented a free-delivery policy. Another pick promised an unconfirmed booking would go through. All five automated checks missed both errors. Four familiar tasks with one reviewer cannot establish a production win rate.

**Assumptions.** I’d use approved, de-identified requests and local inference with no external APIs. Before testing, I’d agree on a p95 latency budget. I’ve allowed 90 seconds per blind comparison and would time the first ten.

**Back-of-envelope arithmetic.** One A100-80GB provides up to 336 GPU-hours over two weeks. The Hindi and Kannada reviewer has 10 hours per week for three weeks. I compared the two inference options on the same 24 local requests and a 192-token limit per pass.

| Option | Cost and trade-off |
| --- | --- |
| Prompting | Qwen3-4B used 15 extra input tokens per request. Generated tokens rose from 2,177 to 3,020 (+38.7%). Six prompted replies reached the cap. |
| Rewriter up to 1B | Qwen3-0.6B rewrote the 4B baseline. Together the passes generated 2,177 + 1,892 = 4,069 tokens. A second pass can change facts. |
| Synthetic SFT | 10,000 pairs × 256 tokens × two epochs = 5.12 million training tokens. Checking 250 pairs takes 6.25 reviewer hours and leaves four languages unchecked. |

**Day-one experiment.** I’d compare the current prompt with a version that adds “Use everyday language. Match the user’s politeness. Preserve names, numbers and negations. Never invent policies or promises.” I’d use 30 Hindi and 30 Kannada requests across chat, support and factual tasks. I’d fix decoding, randomize order, hide labels and log output length, stop reason and latency.

**Review plan.** I’d exclude day-one cases from scoring and freeze the prompt by day 4. I’d schedule 80 fresh pairs per language in week one and 120 in week two. Including day one, this takes 5.5 and 6 hours respectively. I’d reserve week three for rechecks.

**Success metric.** I’d ask the reviewer to choose the most natural complete reply that preserves the facts. I’d require at least 120/200 prompted wins (60%) per language and at most four new major errors, such as dropping a fee. Ties, neither and unsure earn zero wins.

**Kill criterion.** I’d stop rollout for that language immediately after a critical error such as an invented promise. I’d keep the baseline if any threshold fails, p95 latency exceeds budget at matched load or fewer than 200 pairs are rated by day 14.
