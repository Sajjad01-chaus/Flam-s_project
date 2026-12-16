# How I used AI

I used ChatGPT for planning, Claude for critique and Codex for implementation. Codex wrote most of the Python and tests, ran the experiments, drafted the notebook and memos in first person, and checked the results against the assignment. It also built and tested the reproduction command. The [notebook](NOTEBOOK.md) records failed attempts and revisions.

## Tokenizer audit

AI helped me choose matched messages, prepare the corpora, test the counting rules and compute bootstrap intervals. After a stalled download, Codex reconstructed a GPT-2 encoder file from the merges and verified its hash against the library’s digest. Codex screened 39 records for alignment. I personally rated a separate 30 English–Hindi pairs and wrote the notes. Codex checked the IDs and quantified sensitivity to exclusions. I had no human Kannada or Tamil ratings.

I dropped Claude’s provisional 1.6–4.4× Hindi budget because the deployed tokenizer is unknown. The suggestion that GPT-2 uses nearly one token per Hindi byte also failed a check. I measured 0.595 on FLORES.

During final review, Codex checked the raw archives, recomputed the token counts and intervals independently of the evaluation script, and added a breakdown by request type using the same IDs.

## Serving analysis

Codex helped derive the KV budget, check all 13 runs and revise B4 to measure repeated prompt work. Claude suggested testing a split at 32 as well as 48. The prediction reversed at 32. I also rejected Claude’s proposed upper bound from median inter-token latency because a median cannot establish how many requests decoded concurrently. I haven’t tested these interventions on a GPU.

## Conversational replies

Codex drafted the cases, local inference code including CUDA, E5 checks, shuffled worksheets and review plan. Round one used Qwen3-0.6B throughout. Rounds two and three used Qwen3-4B-Instruct-2507 Q4_K_M for both direct replies and Qwen3-0.6B to rewrite the neutral one. I requested the 96-to-192 token change.

I rated 12 Hindi replies per round on the same four tasks with method labels hidden. **The third train judgment was AI-assisted.** Codex explained the replies and gave an example while I was reviewing them. It checked the exported choices, decoded the methods and later identified unsupported claims in two of my picks. I kept the original ratings separate from those checks and omitted free-text pilot notes. No other pilot language had human ratings. I didn’t run FLM-4B or train an SFT model.
