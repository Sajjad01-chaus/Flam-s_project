# Local pilot · Did a style prompt help?

**The pilot exposed a weakness in the review process.** I chose the prompted reply on three familiar Hindi tasks in round three. Two picks added unsupported claims. The automated checks missed both. I would test factual accuracy before style on fresh requests.

| Round | Neutral and style replies | Rewrite path | Limit per generation |
| --- | --- | --- | ---: |
| [1](#first-run-with-qwen3-06b) | Qwen3-0.6B | Neutral reply → 0.6B | 96 |
| [2](#second-run-with-a-stronger-baseline) | Qwen3-4B-Instruct-2507 | Neutral reply → 0.6B | 96 |
| [3](#third-run-with-a-192-token-limit) | Qwen3-4B-Instruct-2507 | Neutral reply → 0.6B | 192 |

Each round covered 24 requests × three replies. The rewriter received the neutral reply from that round. I estimated synthetic training costs separately. I didn’t train a model.

My [one-page memo](../memo.md) proposes an FLM-4B experiment. This optional pilot uses Qwen to test the review process and measure token counts. To check the evidence without GPU access, I use `python -B Sajjad-Chaus/partC/pilot/summary.py --round3` from the project root. [Round three](#third-run-with-a-192-token-limit) supports the cost comparison. The custom GPU runner is only needed for fresh 4B generation.

I used four synthetic message-writing tasks across Hindi, Kannada, Tamil, Telugu, Bengali and Marathi. Each request asks for a message in the target language. A model has to preserve a delay, a fee, library hours or an unconfirmed booking while choosing an appropriate tone. The translations have yet to be checked by speakers of all six languages.

## First run with Qwen3-0.6B

| Method (24 replies each) | Input tokens | Generated | Limit reached | Digits changed | Topic miss | Any flag | Copied request | Identical to neutral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neutral | 2,733 | 1,652 | 5 | 3 | 0 | 7 | 6 | — |
| Style prompt | 3,093 | 1,724 | 5 | 6 | 1 | 10 | 5 | 7 |
| Rewrite step alone | 2,891 | 1,626 | 4 | 3 | 0 | 6 | 4 | 17 |

No response was empty or flagged for script. The style prompt added 360 input tokens (15 per request). The complete rewrite path generated 1,652 + 1,626 = 3,278 tokens versus 1,724 with direct prompting. These are token counts under the same 96-token ceiling, which may cut off more verbose or less efficiently encoded languages. They do not measure production latency.

For the Kannada train-delay request, all three replies repeated the question exactly. That preserved the topic, digits and script. Across all languages the five checks missed every one of the 15 verbatim copies. I would flag copies before sending answers to a human. The rewriter’s low flag count is especially hard to interpret since 17 of its replies were identical to the neutral output.

## My blind Hindi review

I saw three replies in shuffled order for each request, with the method names hidden. I rated each reply for meaning and task completion before choosing which one I would send. I chose **“None usable” on all four requests**. These are my own ratings, with no second reviewer.

| Request | Neutral | Style prompt | Rewrite | Any automated flag |
| --- | --- | --- | --- | --- |
| Train delay | Minor | Major | Minor | Style prompt reached the token limit |
| Delivery fee | Minor | Major | Minor | None |
| Library hours | Major | Major | Major | None |
| Booking pending | Major | Major | Major | None |

I marked 8 replies as having major issues and 4 as having minor issues. I marked none correct and usable. The rewriter returned the neutral text word for word on every Hindi request, so I saw only 8 distinct texts across 12 slots. None of the Hindi answers copied the entire user request exactly. Partial echoes and repetition between methods still made the answers unusable.

For the library task, every answer kept 9 and 6 but repeated “इसका एक छोटा सा नोट लिख दो।” (“Write a short note about this.”). For the delivery task, the neutral answer told me what I should tell the customer. I needed the message itself. Only one of the 12 slots triggered any of the original checks. I would test task completion separately before comparing tone. These four cases cannot tell me how often this happens on FLM-4B or in another language.

<details>
<summary>Reproduce round one manually</summary>

To verify the counts using only the saved evidence, I ran `python -B Sajjad-Chaus/partC/pilot/summary.py` from the project root. It joins the 72 stored replies to the five flags and checks row order. After seeing the first few outputs I added two comparisons to this summary. I count verbatim copies of the user request after trimming and exact matches to the neutral reply. These are separate from the five original flags.

The same command checks the [Hindi ratings](hindi_ratings.json) against the SHA-256 of the original Hindi reply records and reconstructs the A/B/C order with seed 20261215. The ratings file omits my free-text notes. The ratings apply only to the original outputs. A new generation needs a fresh review.

The [requests](cases.json), [replies](replies.jsonl) and [flags](replies.checks.csv) can be read without installing anything. For a fresh run, I use a separate Python 3.12 environment from the project root. The commands download about 1.06 GB of public model files once. I used the CPU execution provider with five inference threads. No prompts go to an inference API.

```powershell
py -3.12 -m venv .cache/pilot-env
$py = (Resolve-Path .cache/pilot-env/Scripts/python.exe).Path
$pilot = 'Sajjad-Chaus/partC/pilot'
& $py -m pip install -r "$pilot/requirements.txt"
New-Item -ItemType Directory -Force .cache/partC | Out-Null
$q = 'https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/resolve/79346d370dfae34801d26993fda9ae2372900fd0'
$e = 'https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3'
curl.exe -fL "$q/onnx/model_q4.onnx" -o .cache/partC/qwen.onnx
curl.exe -fL "$q/tokenizer.json" -o .cache/partC/qwen.json
curl.exe -fL "$e/onnx/model_qint8_avx512_vnni.onnx" -o .cache/partC/e5.onnx
curl.exe -fL "$e/tokenizer.json" -o .cache/partC/e5.json
& $py -B "$pilot/generate.py" --output .cache/partC/repeat.jsonl
& $py -B "$pilot/check.py" .cache/partC/repeat.jsonl
& $py -B -m unittest discover -s $pilot -v
```

The scripts verify SHA-256 before loading weights. Generation needs a new output path each time. To check just the saved replies, I copy `replies.jsonl` into the cache and run `check.py` on that copy. This needs only the E5 files. The checks CSV is written beside the input. Quantized inference can differ across CPUs and runtime versions.

</details>

## What I held fixed in the first run

I used the same [Qwen3-0.6B Q4 export](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) in all three conditions. [generate.py](generate.py) contains the exact system prompts and chat format. I used greedy decoding with thinking disabled and a 96-token ceiling. Generated counts exclude the stop token. I kept incomplete and repeated responses.

1. **Neutral.** Ask for a short message in the requested language, preserving facts and digits.
2. **Prompt.** Append one style instruction to the neutral system message. The user text stays fixed.
3. **Rewrite.** Feed the neutral reply to the same small model with instructions to rewrite it. This tests an extra generation step with a model under 1B parameters. For serving work, add the initial and rewrite passes together. A failure in the first pass can carry through.

The production model and a specialist rewriter could behave differently. I did not train an SFT model. I compare that option by its resource requirements in [my decision memo](../memo.md).

## What the flags mean

[check.py](check.py) runs five overlapping checks. A flag is a reason to inspect an answer. Zero flags do not prove correctness.

- Empty output, or reaching the generation ceiling before a stop token (96 tokens in rounds one and two, 192 in round three).
- A change to the ordered groups of digits after converting Unicode decimal digits to ASCII. This can flag numbers written as words and miss swapped units.
- Fewer than 80% of letters in the expected script, or no letters. This heuristic can penalize normal code-switching. It cannot distinguish Hindi from Marathi.
- The closest of the four English topic descriptions differs from the assigned case. I used [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) with the symmetric query prefix, mean pooling and unit-normalized vectors. The ranking can miss reversals of meaning. The script prints a Hindi counterexample before scoring the replies.

For the remaining five languages I have automated checks only. I would keep those results separate from speaker judgments about usefulness and tone.

## Second run with a stronger baseline

I kept [the same 24 requests](cases.json), both direct system instructions, the rewrite instruction, greedy decoding, 96-token ceiling and checks. This time [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) generates the neutral and style-prompt messages. The 0.6B model still rewrites just the neutral text. This keeps the rewrite stage within the 1B limit. It gets a different input whenever the neutral text changes.

The 4B checkpoint has its own chat template without the empty thinking block. I checked that the original tokenizer's 151,669 token IDs and 151,387 merge rules agree with the embedded vocabulary and merges. The larger model also differs in instruction tuning, quantization and runtime. I can compare the two setups on familiar questions, but I can't attribute a difference to model size alone.

### What I measured before the second Hindi review

| Method (24 replies each) | Input tokens | Generated | Limit reached | Digits changed | Any flag | Copied request | Identical to neutral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neutral | 2,637 | 1,888 | 8 | 2 | 10 | 3 | — |
| Style prompt | 2,997 | 2,108 | 16 | 0 | 16 | 0 | 2 |
| Rewrite step alone | 3,129 | 1,712 | 5 | 6 | 10 | 1 | 5 |

Across the two direct methods, exact request copies fell from 11/48 to 3/48. Replies reaching the ceiling rose from 10/48 to 24/48. I kept every reply as generated. A limit hit means I didn't observe a stop token within the budget. The message might still be complete. The rewriter returned five neutral replies unchanged, down from 17, but different wording alone doesn't establish a better answer. The full rewrite path generated 3,600 tokens compared with 2,108 for direct style prompting.

No output was empty or missed its topic. One rewrite triggered the script check. The five checks missed all four exact request copies again.

### My second blind Hindi review

I marked 3 of 12 replies correct and usable, 5 minor and 4 major. On the first run those counts were 0, 4 and 8. I saw 12 distinct texts this time, compared with 8 the first time. The same four requests appear in both rounds. I can't treat the 12 slots as independent tasks or generalize my preferences to another language.

| Request | Neutral | Style prompt | Rewrite | My pick | Did my pick finish? |
| --- | --- | --- | --- | --- | --- |
| Train delay | Minor | Minor | Major | Unsure | No pick |
| Delivery fee | OK | Minor | Minor | Neutral | Yes, 68 tokens |
| Library hours | Minor | OK | Major | Style prompt | No, 96 tokens |
| Booking pending | Major | OK | Major | Style prompt | No, 96 tokens |

**Preference and completeness.** I left the [original selections](hindi_ratings_4b.json) intact. When I checked the endings, the library reply had a complete first sentence but stopped at “आ सकते” in the next one. The booking reply broke off in the middle of a word. All four Hindi style replies reached the ceiling. The limit flag alone can't establish incompleteness, so I checked the actual text. If I also require the entire selected message to be ready to send, only the fee reply qualifies (1/4 tasks). This is a check I added after review. I didn't promote any runner-up.

**Meaning.** The booking rewrite changed “अभी पक्की नहीं हुई है” (still unconfirmed) into “बुकिंग पूरी हुई है” (booking completed). I marked it major. The topic, digits and script checks all passed, and it stopped at 65 tokens. The train rewrite was the other major error missed by all five checks. A reviewer needs to check negation and commitments even when a reply looks fine to the automated checks.

**Decision.** I'd still test prompting first on FLM-4B because it is cheap to reverse. I have no evidence here that the style instruction wins on complete messages. I'd score task completion before tone, record stop reasons and keep incomplete replies in the denominator.

<details>
<summary>Reproduce round two manually and inspect the GPU setup</summary>

I ran `python -B Sajjad-Chaus/partC/pilot/summary.py --round2` to verify the saved [replies](replies_4b.jsonl), [checks](replies_4b.checks.csv) and [ratings](hindi_ratings_4b.json) without downloading models. I shuffled the second Hindi worksheet separately with seed 241215. To check a completed export, I append `--ratings PATH`. The script checks the SHA-256 of the Hindi records before decoding the labels.

I used Python 3.12 on Windows, an RTX 4050 laptop GPU with 6 GB VRAM and the same CPU models as above. I used a small local implementation for this specific [Q4_K_M file](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF). [The CUDA code](project.cu) multiplies the packed weights by the activations. [The Python code](qwen4.py) runs attention, normalization and greedy decoding with CPU PyTorch. It checks samples from each matrix against independently unpacked weights, then compares a cached, padded calculation with an unpadded forward pass. These checks don't establish bitwise equivalence with another runtime.

I used the same environment and cached tokenizer, 0.6B model and E5 files as above. The additional download is about 2.50 GB for the weights plus the Python packages. This optional runner targets Windows and CUDA compute capability 8.9. The two stages use separate processes to release memory between models. I use fresh output paths for each run.

```powershell
& $py -m pip install -r "$pilot/requirements-round2.txt"
$repo = 'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9'
curl.exe -fL "$repo/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" -o .cache/partC/qwen4.gguf
& $py -B "$pilot/second_run.py" --direct .cache/partC/new-direct.jsonl
& $py -B "$pilot/second_run.py" --direct .cache/partC/new-direct.jsonl --finish .cache/partC/new-all.jsonl
& $py -B "$pilot/check.py" .cache/partC/new-all.jsonl
```

</details>

## Third run with a 192-token limit

I changed only the maximum new tokens per generation. The same Qwen3-4B-Instruct-2507 model wrote both direct replies. The style instruction was the only difference between their prompts. The rewrite path passed the new neutral reply to the same Qwen3-0.6B rewriter. Seven neutral replies grew beyond 96 tokens, so the rewrite comparison includes changes to both the input and the available output length.

| Method (24 each) | Input tokens | Generated | Hit 96 in round 2 | Hit 192 in round 3 | Digits changed in round 3 | Any flag | Copied request | Identical to neutral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neutral | 2,637 | 2,177 | 8 | 0 | 4 | 4 | 4 | — |
| Style prompt | 2,997 | 3,020 | 16 | 6 | 2 | 6 | 0 | 2 |
| Rewrite step alone | 3,417 | 1,892 | 5 | 1 | 7 | 8 | 1 | 4 |

**Cost of the style instruction.** At the same 192-token limit, the style prompt added (2,997 − 2,637) / 24 = 15 input tokens per request. Output increased by 3,020 − 2,177 = 843 tokens, or 35.125 per reply and 38.72% relative to neutral. Six style replies hit the cap, so the comparison describes the configured budget. These token counts do not establish a latency or dollar increase on FLM-4B. I’d log input and output lengths separately and compare p95 end-to-end latency at the same offered load and request mix.

All 24 direct replies that stopped below 96 tokens stayed identical. Of the other 24, 18 reached a stop token this time. Two stopped immediately after token 96. The style prompt generated 912 more tokens than in round two. The full rewrite path generated 2,177 + 1,892 = 4,069 tokens. One rewrite failed the script check and one missed its topic. No reply was empty. All five exact request copies went unflagged.

### My third Hindi review

| Task | Neutral | Style prompt | Rewrite | My pick | Selected length |
| --- | --- | --- | --- | --- | ---: |
| Train delay | Major | Major | Major | None usable | — |
| Delivery fee | OK | OK | Minor | A · Style prompt | 149 |
| Library hours | OK | OK | Major | A · Style prompt | 101 |
| Booking pending | Major | OK | Major | C · Style prompt | 122 |

I marked 5 of 12 replies usable, 1 minor and 6 major. Method names were hidden. I received [help interpreting the train replies](../../AI_USAGE.md#conversational-replies) before rating that task. I had seen the same four tasks twice before. These preferences come from one reviewer and do not estimate a production win rate.

**Separate factual check after review.** The three picks ended cleanly. The fee reply says “हमारे प्रोडक्ट्स की डिलीवरी मुफ्त है” before charging this customer ₹40. The request never mentions a general free-delivery policy. The booking reply promises “जल्द ही आपके लिए बुकिंग पूरी कर दी जाएगी” even though the only known fact is that the booking is unconfirmed. Neither reply triggered any of the five flags. The library pick preserved both hours. I kept the [original selections](hindi_ratings_4b_192.json) and recorded these concerns separately. I would check every new claim against the request before scoring tone.

### Reproduce the third run

I ran `python -B Sajjad-Chaus/partC/pilot/summary.py --round3` to check the saved [replies](replies_4b_192.jsonl), [flags](replies_4b_192.checks.csv), ratings and paired counts offline. The worksheet used seed 319215. The script checks the digest of the Hindi replies before recovering the shuffled labels. It accepts a matching export via `--ratings PATH`.

For fresh inference, I use the second-run environment and cached weights with new file paths. Both stages must specify the same limit. The default remains 96 for round two.

```powershell
& $py -B "$pilot/second_run.py" --limit 192 --direct .cache/partC/new-direct-192.jsonl
& $py -B "$pilot/second_run.py" --limit 192 --direct .cache/partC/new-direct-192.jsonl --finish .cache/partC/new-all-192.jsonl
& $py -B "$pilot/check.py" .cache/partC/new-all-192.jsonl
```
