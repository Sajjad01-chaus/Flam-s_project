# My audit notebook

**Sajjad Chaus · Flam AI Intern assignment**

I’ve kept my original predictions, failed attempts and revisions in order. The [disclosure](AI_USAGE.md) describes help with the code, experiments, writing and language review.

[Script audit](#script-audit) · [Corpus](#corpus) · [Capacity](#capacity) · [Style pilot](#style-pilot) · [Reproduction and revisions](#revisions)

**Reading guide.** These entries preserve the decisions at the time, including earlier commands and rejected estimates. I keep my final commands and conclusions in the [README](README.md). The last entries revisit prompt replay, the third translation and request types.

## 14 December 2026 · Planning and input checks

My first question was whether I could reproduce 5.89×. My second was whether that figure had anything to do with the cost of handling the same request in English and Hindi. I needed separate tests for the two questions.

I found a mismatch on the very first line. English describes airport traffic and Hindi describes morning tea. To repeat the spot check in PowerShell from `starter_kit/`, run

```powershell
Get-Content -Encoding utf8 -TotalCount 1 corpus_sample/eng_sample.txt
Get-Content -Encoding utf8 -TotalCount 1 corpus_sample/hin_sample.txt
```

One counterexample rules out assuming row-by-row translations. It says nothing about the size of any bias. The preliminary review also flagged repeated spaces, checked cache units and compared total and generated token rates in the supplied CSV. These observations informed the experiment order.

**Inputs** — The six project files were extracted from the original ZIP. Each file's SHA-256 matched the decompressed archive entry. [Input hashes](partA/results/starter.sha256) use paths relative to the directory containing `starter_kit/`.

Original ZIP SHA-256 is `af739a64abc2bd689c94e1a29a74697a4f31aecf92df3956abb41709a46ec88f`.

## 14 December 2026 · A0 · Reproduce v0

**Hypothesis** — With the supplied English and Hindi samples in that order, the unchanged GPT-2 command will reproduce the four printed values and the Hindi/English ratio. I’ll check the ratio before rounding because the script divides the internal means.

| Quantity | Reported |
| --- | ---: |
| English tokens per word | 1.27 |
| English tokens per code point | 0.226 |
| Hindi tokens per word | 7.45 |
| Hindi tokens per code point | 1.579 |
| Hindi / English fertility | 5.89× |

**Setup** — I used an isolated Python 3.12.10 environment. The first pip attempt failed at DNS resolution. A retry reached PyPI but timed out downloading package metadata. I switched to caching wheels and checking their SHA-256 digests against PyPI before local installation.

**Experiment** — I ran from `starter_kit/` with the isolated environment active. I preserved line order, text and the original source.

```text
python fertility.py --corpus eng=corpus_sample/eng_sample.txt --corpus hin=corpus_sample/hin_sample.txt --tokenizer gpt2
```

**Environment recovery** — The GPT-2 encoder download repeatedly stalled. The merge rules downloaded successfully. The encoder JSON was reconstructed from the 256 byte symbols in GPT-2 order, the concatenated merge pairs in order and the end-of-text token. The resulting 1,042,301 bytes matched the expected SHA-256 in `tiktoken==0.14.0` exactly. Both checks below passed before the run. The original script and library were untouched. A fresh setup can use the library's normal downloads.

| File | Verified SHA-256 |
| --- | --- |
| vocab.bpe | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| encoder.json | `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` |

**Result** — Two separate processes produced byte-identical [stdout](partA/results/v0_stdout.txt). Both reproduced every displayed value from the report. Input hashes remained unchanged.

| Quantity | English | Hindi | Hindi / English |
| --- | ---: | ---: | ---: |
| Mean tokens per word | 1.265206 | 7.448452 | 5.887148× |
| Mean tokens per code point | 0.225636 | 1.579108 | 6.998478× |

**Rounding check** — Dividing the displayed values gives 7.45 / 1.27 = 5.86614, apparently inconsistent with 5.89. To test whether rounding alone explains it, run this in PowerShell from `starter_kit/` with the environment active.

```powershell
@'
from fertility import analyze, load_tokenizer, read_lines
encode = load_tokenizer("gpt2")
en, hi = [analyze(read_lines(f"corpus_sample/{lang}_sample.txt"), encode) for lang in ("eng", "hin")]
print("English", en)
print("Hindi", hi)
print("Fertility ratio", hi[0] / en[0])
print("Ratio from displayed values", round(hi[0], 2) / round(en[0], 2))
print("Code point ratio", hi[1] / en[1])
'@ | python -B -
```

The [unrounded calculation](partA/results/v0_precision.txt) gives 5.887147684016937, which rounds to 5.89. The apparent discrepancy comes entirely from rounding the means before dividing. No correction to the reported ratio is warranted on that basis.

**Revision** — I kept the unmodified run as my control. Reproducing a mean of line-level token-to-word ratios on these samples does not establish cost per equivalent request. My next step was to change only the word counter, keeping the strings passed to GPT-2 fixed.

<a id="script-audit"></a>

## 14 December 2026 · A2 · Before the controlled runs

**Predictions** — I expect literal-space splitting to add a word on English line 7 and Hindi line 10. Removing those empty entries should raise both fertility means. The net effect on the ratio depends on the affected lines. Preserving case may change English token counts in either direction. Pooling by denominator should matter if short and long lines have different rates. NFC and the seed are candidates for a zero effect, to be tested separately.

**Design** — I’ll compare each variant with the same v0 control on the ten lines per language and check that control against the supplied functions. I’ll keep the line counts as well as the means and test combined changes separately. To check the intern’s explanation, I’ll count code points per word. To test pairing, I’ll keep the sentences fixed and change their order.

### A2.1–3 · Word counts, case and weighting

Commands below run from `Sajjad-Chaus/partA/` with the same environment as A0. The audit's v0 English and Hindi means matched the original functions at full precision for both words and code points.

- `python fertility_ablate.py --only whitespace` and the same command with `--lines` showed exactly one extra field per language. English line 7 kept 10 tokens while its count fell from 8 to 7 words. Hindi line 10 kept 45 tokens while its count fell from 6 to 5. The ratio rose from 5.887148 to 5.922121. This defect explains little of the magnitude.
- `python fertility_ablate.py --only case` and `--lines` showed a larger change than splitting. Preserving case removed one GPT-2 token each on English lines 2, 6 and 10, giving 96 instead of 99 tokens. Hindi stayed at 459. The ratio rose to 6.058958. Preserving case increased the relative gap even though it reduced English token use.
- `python fertility_ablate.py --only pooled` gave 5.907625. Each v0 line contributes equally. Pooling leaves text alone and weights by word count. The difference depends on the question being asked.

**Revision** — All three changes raised the ratio in isolation. I’ll keep the original case and specify how I weight the lines. Before combining changes, I want to see whether NFC or seeding matters.

### A2.4–5 · Two negative results

`python fertility_ablate.py --counts` showed zero changed texts, token counts or word counts for both the NFC-off and alternate-seed runs. Comparing each stripped input with its NFC form also found zero changes before lowercasing. The ratio stayed at 5.887148 with seed 0 and again with `--only seed --seed 42`. A decomposed accent in a separate control did change under NFC. The zero on these 20 lines cannot be generalized to other Unicode data.

### A2.6 · Check the units and content

The report attributes the gap to longer Hindi words. In the observed text, excluding whitespace but retaining punctuation, English had 379 code points in 78 words and Hindi had 238 in 61. This goes in the opposite direction. The combined sample run gave 6.113730× per word and 4.781250× per line. Neither is an estimate of the cost of translating a request.

The train and cricket examples appear in both files in different positions. Comparing English 4, 5 with Hindi 6, 7 and then 7, 6 changed the number of matching meanings from zero to two, yet both orders yielded 7.113402× per word. The computation ignores pairing. Selecting these two pairs changes the sentence mix as well, so the difference from the ten-line ratio cannot quantify an alignment bias.

**Revision** — I decided to use shared translation IDs and feed the same texts to every tokenizer. I kept the starter sample for regression tests. [Detailed comparisons and reproduction commands](partA/analysis.md)

### A2 · Verification

`python -B -m unittest -v test_metrics` passed all six tests. The original and reimplemented means agreed at full precision. The independent NFC control changed GPT-2 counts from four tokens to three. Repeating the three CSV commands produced identical bytes. Recomputing all 28 summary rows from the 140 individual observations reproduced their rates and ratios. The six starter file hashes still matched.

<a id="corpus"></a>

## 14 December 2026 · A1 · Candidate access and coverage

**Question** — Can I get both prose and short assistant requests in all four languages from sources anyone can download?

**Access** — Anonymous requests to FLORES+ and the AI4Bharat BPCC archive links returned HTTP 401. [Meta's original FLORES-200 release](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) and [Amazon's MASSIVE 1.1](https://github.com/alexa/massive) downloaded directly. No account conditions were accepted. The archives stay in the local cache. From the project root, I used these commands to obtain the [candidate profile and archive hashes](partA/results/corpus_candidates.json). I reuse the verified files on later runs.

```powershell
New-Item -ItemType Directory -Force .cache/corpora | Out-Null
curl.exe -fL https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz -o .cache/corpora/flores200_dataset.tar.gz
curl.exe -fL https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz -o .cache/corpora/amazon-massive-dataset-1.1.tar.gz
.\.venv\Scripts\python.exe -B Sajjad-Chaus/partA/inspect_corpora.py .cache/corpora
```

**Observed** — FLORES-200 has 997 dev and 1,012 devtest rows per language. Each file matches its metadata length and has zero blanks. Devtest contains 341 Wikinews, 351 Wikibooks and 320 Wikivoyage rows. Double spaces occur in 213 Kannada devtest rows versus zero English rows. MASSIVE test has 2,974 distinct shared IDs and zero intent disagreements. Median English length is 21 whitespace words on FLORES devtest and six on MASSIVE test.

**Proposed use** — I’ll use FLORES dev for pipeline checks and devtest for the main comparison. I’ll keep the original row numbers, check alignment and measure the effect of whitespace separately. I’ll use MASSIVE test IDs for a second comparison. [MASSIVE localizes slot values](https://huggingface.co/datasets/AmazonScience/massive), so agreement on intent does not guarantee identical wording or entities. I’ll report the two domains separately.

## 14 December 2026 · A1 and A3 · Design before scoring

**Selection** — I chose both archives. I’ll keep the raw text and reject missing languages, blank text, duplicate IDs or mismatched intent. I’ll keep repeated utterances if the IDs differ. I’ll use FLORES dev only for development.

**Prediction** — I expect the ratio to English to vary with the tokenizer and possibly the domain. I chose GPT-2, o200k_base, Qwen3-0.6B and DeepSeek-R1. The latter two are public tokenizer releases. The official Llama 3.2 repository requires approval. No request was submitted. The first DeepSeek download check assumed a Git LFS digest, but the publisher used an ordinary Git blob. Checking the pinned Git blob ID succeeded.

**Measurement** — I’ll trim each string and apply NFC, preserving case, internal spaces and punctuation, including the unusual Tamil quotes. I’ll exclude templates and automatic special tokens. I’ll calculate the ratio of sums over shared IDs and repeat after collapsing whitespace. For the 10,000 paired bootstrap draws (seed 1337), I’ll resample whole FLORES articles to keep neighboring sentences together. For MASSIVE I’ll resample IDs, keeping all languages and tokenizers together. These intervals measure sensitivity within each source.

### Build and review

I ran `python prepare_corpus.py` from `Sajjad-Chaus/partA`. Both input hashes matched. The build retained 997 development rows, 1,012 primary evaluation rows and 2,974 secondary rows with four nonblank fields each. No rows needed exclusion. The [initial automated review](AI_USAGE.md#tokenizer-audit) covered the first, middle and last records in each split, keyed by the [corpus manifest](partA/results/corpus_manifest.json).

- FLORES dev 1, 499 and 997 all covered the same topics across languages. Tamil dev 1 appears to end partway through a price. Development data stays out of the estimates.
- FLORES devtest 1, 507 and 1012 concerned mice, accounts of children in the wild and workplace decisions. Tamil 1 has repeated quotes. Hindi 507 appears to differ on the sense of “brought up”. These spot checks can identify obvious row shifts but cannot certify translation quality.
- MASSIVE test IDs 0, 8559 and 17179 covered an alarm, calendar check and email. The final example changes the sender's name between locales. I’ll keep the sources separate and avoid claiming exact translation equivalence for MASSIVE.

### First scores

All four tokenizers reproduced the prepared text after encoding and decoding each development item. I ran `python evaluate.py` on the two evaluation splits. All 63,776 evaluation cases passed the same check. The Hindi ratio on FLORES ranged from 1.5721× to 7.4208×. The tokenizer ordering also held for the localized requests. This supports investigating tokenizer choice before setting any language budget. Another surprise was that NFC changed 93 Hindi strings on FLORES devtest after trimming, despite zero changes in the starter data. I’ll check its numerical effect and repeat the original isolated controls on the larger sets.

### Sensitivity checks and rerun

`python fertility_ablate.py --aligned` showed that correcting just the word counter moved the FLORES Kannada/English fertility ratio from 17.5318× to 17.8809×. The analogous MASSIVE ratio was unchanged. With case preserved on FLORES, removing external NFC changed GPT-2 Hindi tokens by −221 out of 200,688. Retain NFC as an explicit policy and keep the raw strings available.

Repeated the [build, evaluation, controls and tests](README.md) using the local cache. All three JSONL files, the manifest and three result CSVs matched byte for byte. Twelve tests passed, including an independent check of the paired bootstrap on a small array and reconstruction of each aggregate from the per-ID counts. See [the full results](partA/corpus.md).

## 14 December 2026 · Follow-up verification

The first comparison had four reversible encoders and nine spot checks. The review raised three questions. Does the result survive a multilingual SentencePiece comparison when unknown tokens are counted? How much of the gap between 5.89× and 7.42× is a change of denominator? Does a broader alignment check find obvious mismatches?

I’ll keep the four results fixed, check XLM-R separately for unknown IDs and mismatched decodes, and measure GPT-2 token byte lengths. I’ll keep the FLORES rows fixed when switching from words to messages. For additional alignment checks I’ll sample four rows per FLORES devtest domain and one per MASSIVE scenario with seed 1337, excluding the initial three rows in each split.

### Alignment sample

I ran `python verify_controls.py --show-sample` from `Sajjad-Chaus/partA/`. The automated review covered all four texts for each additional row. At this point I had no independent human ratings.

- FLORES devtest IDs 659, 616, 530, 635, 301, 86, 172, 198, 877, 850, 893 and 797 showed similar topics. The English sense of reduced growth in 530 appears closer to increased depression in Hindi. The repeated instruction in 198 loses some directional detail in Hindi.
- MASSIVE test IDs 5623, 5579, 7894, 9956, 3960, 16874, 3128, 3568, 10915, 4268, 2386, 11502, 14170, 12073, 13400, 5840, 12381 and 6178 covered all 18 scenarios. ID 12381 changes the train route. ID 16874 appears to ask for email addresses in Tamil versus phone numbers in English. In 14170 the brand name appears to be interpreted as conversation in Hindi and the Tamil entry appears to be just a name.

**Revision** — I kept all rows and treated MASSIVE as a comparison of localized requests. Matching IDs and intent labels cannot establish semantic equivalence. There were 39 total spot checks including the original nine.

### A2 evidence index

All commands below use the same environment and directory. Values are Hindi/English GPT-2 fertility unless otherwise specified. I compared each standalone variant directly to v0.

| Command | Before → after | Reason |
| --- | --- | --- |
| `python fertility_ablate.py --only whitespace` | 5.887148 → 5.922121 | Empty fields lowered the Hindi line mean proportionally more than the English one. |
| `python fertility_ablate.py --only case` | 5.887148 → 6.058958 | Restoring English casing removed three tokens while Hindi held steady. |
| `python fertility_ablate.py --only pooled` | 5.887148 → 5.907625 | Weighting by words reduced English fertility proportionally more than Hindi fertility. |
| `python fertility_ablate.py --only no_nfc` | 5.887148 → 5.887148 | All 20 starter lines were already NFC. |
| `python fertility_ablate.py --only seed --seed 42` | 5.887148 → 5.887148 | The script never samples observations. |
| `python fertility_ablate.py --only v0 --counts` | Predicted Hindi longer, observed English 4.859 vs Hindi 3.902 | Dividing non-whitespace code points by actual whitespace words gives the reverse order. |
| `python fertility_ablate.py --only v0 --eng-lines 5 --hin-lines 6` | 5.714 per sentence → 6.857 per word → 8.095 per code point | Same translated train message, different denominators. |
| `python fertility_ablate.py --only v0 --eng-lines 4 5 --hin-lines 6 7` then `python fertility_ablate.py --only v0 --eng-lines 4 5 --hin-lines 7 6` | 7.113402 → 7.113402 | Reordering the translations fixes the two pairings but leaves both marginal means unchanged. |
| `python fertility_ablate.py --aligned` | Kannada/English FLORES 17.5318 → 17.8809 | The bug deflated the ratio by adding 377 Kannada word fields and zero English fields. The corrected ratio is 1.99% above v0. |

### A3 controls

`python verify_controls.py` measured zero unknown tokens for XLM-R across 15,944 texts. A separate U+10FFFD probe produced an unknown ID. Kannada FLORES still had 460 mismatched decodes. This is why exact recovery and unknown counts are separate checks. See [coverage](partA/results/coverage.csv).

Hindi GPT-2 used 0.595 tokens per UTF-8 byte on FLORES versus 0.205 for English. A claim of one token per Hindi byte would overstate the result. The original 5.8871× became 6.1095× after switching only the data, then 6.3379× after applying the combined measurement changes, and 7.4208× after switching only the denominator to messages. [Full arithmetic](partA/corpus.md)

**Verification** — I reproduced the four A2 CSVs and the coverage CSV, cross-checked all 32 main evaluation rows and reran the twelve tests successfully. The [routing memo](partA/memo.md) keeps the production tokenizer explicitly unknown.

## 14 December 2026 · My English–Hindi review

I rated 30 fresh English–Hindi pairs without suggested answers. The local worksheet used Python 3.12, seed 20261214, four rows per FLORES devtest domain and one per MASSIVE test scenario. It excluded the earlier automated spot checks. The export matched the worksheet SHA-256, source and target languages, IDs, domains, order and regenerated corpus sample. All 30 decisions were present, including 13 notes. I kept my raw notes outside the submission.

I marked 12/12 FLORES and 9/18 MASSIVE pairs as preserving meaning. On MASSIVE I marked two localized, four changed and three unsure. I was the only reviewer. Some changes to names or locations could count as localization. I kept my original ratings and the full corpus. After seeing the results I decided to check the effect of excluding first the four changed IDs, then all nine I hadn’t rated as preserving meaning, from both languages.

**Result** — I ran `python hindi_review.py` from `Sajjad-Chaus/partA/`. The [review file](partA/results/hindi_review.csv) contains only IDs, domains and decisions. Removing MASSIVE IDs 5552, 1995, 1176 and 13774 in the sensitivity calculation left 2,970 requests. The largest relative shift was +0.03145% for DeepSeek-R1, from 62,195 / 22,281 to 62,128 / 22,250. Removing all nine flagged or uncertain rows left 2,965 requests and moved the four ratios by at most 0.01308% in absolute relative terms. [All calculations](partA/results/hindi_sensitivity.csv)

**Decision** — I kept all pairs and used FLORES for the main comparison. The flagged examples made little difference to the MASSIVE ratios. I can’t estimate the impact of other possible translation issues from my small English–Hindi sample.

## 14–15 December 2026 · Final Part A check

Could the shorter Hindi words in the starter samples be an artifact of unmatched content? A preliminary count on aligned FLORES devtest gave the same direction. To reproduce that check, I’ll extend `python fertility_ablate.py --aligned` with the same non-whitespace code point and whitespace word counts used by `--counts`. I’ll compare v0 and case-preserved text and verify the existing results in a fresh environment.

**Result.** The [aligned controls](partA/results/aligned_controls.csv) gave 106,543 / 25,643 = 4.155 for Hindi versus 111,077 / 21,901 = 5.072 for English with case preserved. Hindi averaged 18.08% fewer code points per whitespace word, compared with 19.70% fewer on the starter samples. Lowercasing added one English code point on FLORES. In devtest row 943 the initial İ in İzmir becomes i plus a combining dot. The conclusion survives both casing choices.

**Verification.** This check used a fresh Python 3.12.10 environment with 17 pinned packages, cached corpora and tokenizer files. Ran the default evaluation in a temporary output directory. Both CSVs matched byte for byte. Repeated `python fertility_ablate.py` with no flags, `--lines`, `--counts` and `--aligned`. All previous fields matched, including all 56 aligned rows. All 13 tests passed with `python -B -m unittest discover -s Sajjad-Chaus/partA -v`. All six starter hashes matched. The A4 memo fits an estimated one A4 page at 11 pt with one-inch margins. Markdown pagination depends on the renderer.

**Decision.** I froze [Part A](partA/memo.md) with FLORES as the primary evidence. The MASSIVE omissions test only the flagged examples. The bootstrap interval does not predict the deployed tokenizer's performance.

<a id="capacity"></a>

## 15 December 2026 · Part B plan

I suspect the batch-24 counter includes prompt tokens. I’ll check all 13 runs, allowing for printed precision. Separately, I’ll derive KV capacity using the eight KV heads and see if the predicted limit explains the jump from zero to seven preempted sequences. I’ll keep any predictions for queued requests separate from the logged observations.

### B1–B4 · Reconciliation

I ran `python -B Sajjad-Chaus/partB/capacity.py` from the project root against the original CSV and checked the calculations with `python -B -m unittest discover -s Sajjad-Chaus/partB -v`. [Derivations and long sweep](partB/analysis.md)

**Memory.** With 114,688 bytes per token, the decimal budget fits 25 full sequences and predicts 93.33% occupancy at 24. The log gives 93%. The binary-unit interpretations fit 28 or 29 and predict about 83% or 82%. Retain decimal GB. The long sweep peaks at 24, then 7 of 32 and 23 of 48 sequences are preempted. The match supports the cache explanation without identifying the scheduler's recovery policy.

**Counter.** At batch 24, 98,304 / 61.16 gives 1,607.325 total tok/s. Rounding that rate alone does not recover 1,607.4. Reversing the calculation gives 61.15715 s, which rounds to the printed time. All 13 implied times are within 4.80 ms of the log. Counting generated tokens reverses the batch-16 comparison from +48.5% to −44.3%. The long batch-48 rate of 162.31 generated tok/s falls 59.4% below the projection converted to the same units.

**Unexpected timing issue.** The reported p95 exceeds the duration of the whole run in 12 rows, including the single-request case. The timing boundaries are unresolved. Retain the raw values and avoid using them to promise a latency target.

**Next test.** Two serial groups of 24 would give 200.92 output tok/s if both repeat the measured run, up 23.8% with a wait of about a minute for the second group. Verify usable KV slots and client-side waiting time before changing scheduling. The log has no language labels, so Part B provides no basis for changing the Part A routing recommendation.

### 15 December 2026 · Testing the limits of the Part B recommendation

A review raised four questions about a smaller burst, FP8 cache storage, median inter-token timing and prompt recomputation. A preliminary calculation suggested that two waves could lose at batch 32. I’ll reproduce both burst comparisons from the CSV and calculate how much extra time each can tolerate. I’ll also check whether the decimal memory budget predicts peak usage to the displayed precision across **every** run without preemptions. I’ll exclude preempted runs from this comparison because all their sequences may never be resident together.

**Result.** I repeated `python -B Sajjad-Chaus/partB/capacity.py`. At 32 the predicted split takes 97.46 s versus 94.71 s logged (−2.82% output rate). At 48 the split takes 122.32 s versus 151.41 s (+23.78%). A total delay of 29.09 s would erase the second gain. The decimal estimate matched 11/11 peaks within 0.005 utilization, versus 3/11 for each GiB interpretation.

**Revision.** I’d test the split at 48 and keep 32 as a counterexample. A rolling concurrency limit needs a separate experiment. FP8 could fit 51 full sequences before overhead, with throughput and quality still unknown. The median ITL illustration gives 249.82 decode tok/s, but cannot bound throughput or explain the 11.57 s timing gap. Replaying all seven preempted prompts once at 32 would add 25,088 positions. The log has no direct replay measurement. I chose usable KV token slots as my single B4 counter.

**Verification.** I ran `python -B -m unittest discover -s Sajjad-Chaus/partB -v`. All seven tests passed, including unequal waves, the change in direction, memory units, timing, replay arithmetic and invalid inputs. I froze the calculations and tests here.

## 15 December 2026 · Review against the assignment

After checking A1–A4 and B1–B4 against the original brief, I revised the wording of my decisions and separated my own Hindi review from the automated checks. I also made the multilingual control easier to check by showing XLM-R’s per-word figures alongside its message ratios. These figures come from the existing [coverage table](partA/results/coverage.csv). I kept the scripts, inputs and measurements unchanged. My next priority is the Part C recommendation and practising the live defense.

<a id="style-pilot"></a>

## 15 December 2026 · Part C · Before the local pilot

I want replies that sound like something a helpful person would say in the user's language. A shorter reply that drops a price, changes a time, promises an unconfirmed booking or sounds disrespectful fails. I’ll assess correctness before style. A translation into English can help me spot a problem, but it loses the tone I need to judge.

**Hypothesis.** Changing the system prompt costs fewer generation steps than passing the answer through a rewriter, but either could damage the answer. I’ll compare the same four synthetic requests in Hindi, Kannada, Tamil, Telugu, Bengali and Marathi. I’ll use a neutral prompt, a conversational prompt and one rewrite of the neutral answer. The small local Qwen3 model is a proxy for both stages. I don’t have FLM-4B weights or the production prompt. I’ll compare SFT by resource requirements only.

**Checks chosen before generation.** Keep decoding fixed. Count tokens and flag empty, truncated or unexpected-script replies and changed digit groups. Use a separate multilingual encoder to check which of four English topic descriptions is closest. Test whether this check misses a reversed fact. It cannot grade tone or certify meaning. Keep any Hindi A/B ratings separate from model checks. I have no human judgments for this pilot yet.

**A failed check.** Using the local E5 model, I compared “The room booking is still awaiting confirmation.” with “कमरे की बुकिंग अभी पक्की नहीं हुई है।” and the reversed “कमरे की बुकिंग पक्की हो गई है।” The cosine scores were 0.8614 for the correct Hindi meaning and 0.8625 for the reversal. I dropped any idea of using a similarity threshold as a correctness test. The model can still flag replies closer to a different topic. The [pilot commands](partC/pilot/README.md) reproduce the control.

**What I’ll compare.** On day one I’d measure the existing prompt against a style-only change on matched requests. For the rewriter I’d also charge for the first model’s generation. For SFT I’d budget both generating and checking training pairs. At 90 seconds per comparison the 30 reviewer hours buy at most 1,200 checks, even if every minute goes to rating. That makes it hard to verify a large synthetic set, especially for languages the reviewer cannot read.

### Part C · Local results and revision

The first download of the 919 MB model stalled. The download resumed in chunks. The final SHA-256 matched the pinned release. From `Sajjad-Chaus/partC/pilot` I used `python -B generate.py --output replies.jsonl`, `python -B check.py replies.jsonl` and `python -B summary.py`. The [pilot instructions](partC/pilot/README.md) use a separate output file so the original remains intact.

**Result.** The neutral, style-prompt and rewrite steps produced 1,652, 1,724 and 1,626 tokens respectively across 24 requests. The full rewrite path therefore generated 3,278 tokens. The style instruction added 15 input tokens per request. The five checks flagged 7, 10 and 6 replies respectively. The rewriter left 17 replies identical to the neutral text. A low flag count alone would have been misleading.

**Surprise.** The Kannada train-delay replies copied the question. After seeing that, I compared each output to its input after trimming. All 15 exact copies passed the original checks. This additional check was exploratory. I would include it from the outset on a fresh set. I would also look at truncation by language because 14 of 72 generations reached the fixed token ceiling.

**Decision.** I’d test prompting first for speed of iteration and ease of rollback. I cannot claim a style improvement from this pilot. My [Part C memo](partC/memo.md) requires fresh blind preferences and error checks before rollout. At this point I had only the automated checks.

### 15 December 2026 · My blind Hindi review

**Question.** Could I actually send any of the messages that passed the checks? I rated each shuffled Hindi reply before looking at the method labels. I kept my free-text notes outside the submission. The export matched the worksheet digest, the rendered text and the seeded shuffle. I used `python -B Sajjad-Chaus/partC/pilot/summary.py` from the project root for the comparison.

**Result.** I chose “None usable” on all four tasks. I marked 8 major issues and 4 minor issues across 12 slots. The automated checks flagged only the style-prompt train reply. All four rewrites duplicated the neutral replies, leaving 8 distinct texts. In the library case, every answer preserved both numbers and still asked me to write the notice. The [ratings and examples](partC/pilot/README.md) show why preserving the numbers wasn’t enough.

**Revision.** I can’t compare conversational quality if neither answer does the job. I’d check task completion first and give zero wins for “neither” in the FLM-4B test. I’d report those failures separately so a style change can’t hide them. I won’t generalize four Hindi requests to other languages or the production model.

### 15 December 2026 · Second local pilot, before inference

I want to know if a stronger instruction model can produce usable messages for the same requests. I’ll use Qwen3-4B-Instruct-2507 Q4_K_M for the neutral and conversational answers. For the rewrite condition I’ll pass its neutral reply to the original 0.6B rewriter so it stays below the 1B limit. I’ll keep the 24 requests, system instructions, greedy decoding, 96-token ceiling and five checks fixed. I’ll also count exact copies and unchanged rewrites.

My prediction is that the new baseline will echo fewer requests. Only a fresh blind review can tell me whether I’d actually send these Hindi messages. I’ve seen the four tasks already. Model tuning, quantization, native chat formatting and inference runtime also change, so I can’t isolate parameter count as the cause of any difference.

### 15 December 2026 · Getting the second model running

Windows Smart App Control blocked the llama.cpp executable and its Python package's native library. I left that protection enabled. The replacement [runner for this checkpoint](partC/pilot/qwen4.py) uses NVIDIA CUDA for packed matrix products and CPU PyTorch for the other operations. The NVIDIA compiler initially couldn't locate its built-in library. Loading the dependency from the installed package resolved that error.

The 2.50 GB GGUF matched the pinned SHA-256 after retrying interrupted downloads. I checked three rows from each of 253 projection matrices against the GGUF reader's unpacked weights on nine synthetic input vectors. The cached, padded and full unpadded calculations agreed within the [test tolerances](partC/pilot/qwen4.py) on a separate arithmetic prompt. These are implementation checks. None of them tells me whether a message is appropriate for a Hindi speaker.

### 15 December 2026 · Second run, before human ratings

I generated 48 direct replies and 24 rewrites. I prepared the Hindi worksheet as soon as the first eight direct answers were ready, then verified that rerunning those four rewrites with the full set gave the same worksheet and shuffle. I kept the first review separate.

My prediction about copying held on this sample. Exact copies of the request in the neutral arm fell from 6/24 to 3/24. What surprised me was the length. The two direct arms together hit the 96-token ceiling 24/48 times, up from 10/48. This makes it hard to tell if an incomplete response is a problem with the model or the budget. I kept the limit fixed for comparability. I won't count fewer copies as evidence of better tone. I used `python -B Sajjad-Chaus/partC/pilot/summary.py --round2` for the [second-run counts](partC/pilot/README.md).

### 15 December 2026 · My second blind Hindi review

I marked three replies usable this time, compared with zero in the first round. After checking the worksheet digest and undoing the shuffle, I had picked neutral for the fee, the style prompt for library hours and booking, and “Unsure” for the train delay. The 0.6B rewriter got three major ratings and one minor. It reversed the status of the booking without triggering a single flag.

**What changed my interpretation.** I noticed the booking reply had been cut short even as I picked it. Looking back, the library pick also stopped halfway through its second sentence. I kept my [ratings](partC/pilot/hindi_ratings_4b.json) unchanged. Only the fee reply among my three picks was complete as displayed. This extra check came after I rated the replies. It doesn't tell me which method would win with a larger output budget.

**Decision.** I’d still try prompting first on FLM-4B because I can roll it back quickly. In the [day-one test](partC/memo.md) I’d require the full message to be accurate and complete before asking which sounds more natural. I’d log stop reasons and keep failed tasks in the denominator. One reviewer seeing four familiar questions twice is too little evidence for a launch decision.

### 15 December 2026 · Third local pilot, testing the output limit

Both style replies I picked in round two stopped at 96 tokens. I raised the limit to 192 tokens per generation and kept the same 24 requests, instructions, models, greedy decoding and five checks. Qwen3-4B-Instruct-2507 writes both direct replies. The rewrite path starts with that same neutral reply and passes it to Qwen3-0.6B. If the neutral answer continues past 96 tokens, the rewriter now sees a longer input.

I’ll check how many previously capped replies reach a stop token, whether the uncapped direct replies stay the same and how many extra tokens each approach generates. A stop token alone can’t tell me whether the message is accurate or ready to send. The Hindi worksheet uses a fresh shuffle, though the four requests are familiar.

### 15 December 2026 · Third run and Hindi review

All 24 direct answers that previously stopped below 96 tokens stayed identical. Of the 24 that reached the old limit, 18 stopped within the new budget. The style prompt generated 3,020 tokens across 24 tasks, up from 2,108. The [paired results and ratings](partC/pilot/README.md) are reproducible with `python -B Sajjad-Chaus/partC/pilot/summary.py --round3`.

I chose the style reply for the fee, library hours and booking. I chose “None usable” for the train after receiving [help interpreting the replies](AI_USAGE.md#conversational-replies) while labels were hidden. All three selections finished. A separate check found that the fee reply invented a free-delivery policy and the booking reply promised completion soon. Neither claim came from the request. Both passed every automated check. I kept my selections unchanged. In the FLM-4B test I’d have the reviewer check any added promises or conditions before choosing a preferred reply.

<a id="revisions"></a>

## 15 December 2026 · Reproduction check

Could a reviewer rebuild the tables without my generated data or a GPU? I used [one runner](reproduce.py) with the original starter files. The first package installation failed at DNS resolution in the restricted environment. With network access, the pinned core packages installed in a separate environment. A copy without the cache or prepared data fetched the public assets and reproduced the Part A tables. The default command, `python reproduce.py` from this directory, passed 36 tests including five checks on the runner.

I also tested `python reproduce.py --quick` on a disposable copy. It passed offline, then returned a failure when the benchmark log changed. It also caught a changed Round 3 ratings file. I kept verification of the saved ratings separate from regenerating model outputs because a new reply would need a new judgment.

I ran the model regeneration stage of `--full` separately with the cached weights and the original pilot environment. The 216 fresh replies and three checks tables matched the six saved files byte for byte on this machine. In the new pilot environment I also verified kernel compilation, one generated Hindi reply and all 72 automated checks for round three. I did not repeat the multi-gigabyte model downloads.

### 15 December 2026 · Revising the Part C decision

**Serving work.** I had focused on the cost of the extra instruction. Comparing the two direct methods within round three showed a larger change in generated length. I ran `python partC/pilot/summary.py --round3` from this directory. The instruction added 360 input tokens and the replies added 843 generated tokens across 24 matched requests. The 38.7% increase applies to this capped Qwen run. For FLM-4B I’d agree on the latency budget before testing and measure p95 end-to-end time for both prompts under the same load.

**Review time.** My original plan used all ten hours in week two. At 100 seconds a pair, 400 pairs would take 11 hours 7 minutes. I’d freeze the prompt by day 4 and keep the day-one sample separate. Week one has 60 development pairs plus 160 fresh comparisons. Week two has 240 fresh comparisons. At 90 seconds per pair this leaves 4.5 and 4 hours for calibration and rechecks. Even at 120 seconds it leaves 2 hours 40 minutes and 2 hours. I’d keep week three for disputed cases and launch review, with no tuning on the scored set.

**Scoring proposal for FLM-4B.** I’d ask the reviewer to judge both replies independently against the request before revealing the method. A false confirmation or invented commitment is critical. An omitted fee, wrong language or unfinished task is major. Awkward phrasing alone is minor if meaning and usability survive. I’d reject replies with critical or major errors before comparing tone. A sole eligible reply wins. If both qualify, the reviewer picks the more natural one or records a tie. I’d keep neither and unsure in the denominator. After unblinding, I’d count a new major error when the prompted reply fails a requirement the baseline met. The proposed limit of four affected pairs out of 200 is 2% per language. A critical error in the prompted reply stops that language immediately. These are proposed thresholds for the new evaluation. I kept the original pilot ratings unchanged.

**Training alternative.** The illustrative SFT workload of 5.12 million training tokens divided by 336 GPU-hours needs at least 4.23 training tokens/s if every second goes to training. Generation, evaluation and setup would reduce the available time. I have no measured training rate. My stronger concern is supervision quality. Reviewing 250 pairs at 90 seconds each costs 6.25 hours for a sample, and the reviewer can assess only Hindi and Kannada.

### 16 December 2026 · Which counter would distinguish prompt replay?

I originally chose usable KV slots for B4. That would check how many sequences fit, but a server that restores cached state and one that recomputes the prompt could have the same capacity. I moved the slot check to B1 and chose prompt positions actually processed for B4.

Running `python -B Sajjad-Chaus/partB/capacity.py` from the project root gives a control of 86,016 positions at long batch 24. At batch 32, the same 114,688 submitted positions could require 139,776 executions if all seven preempted sequences replayed their prompts once. The [new test](partB/test_capacity.py) holds batch 32 fixed and changes the assumed number of preempted sequences to zero and four, yielding 114,688 and 129,024. These are hypothetical counts. The CSV records distinct sequences preempted at least once, so it cannot establish how many prompt positions ran again. A near-baseline count would weaken the replay explanation even if the cache were still full.

### 16 December 2026 · A third translation in the starter files

The two-pair check above left out the Mysuru trip. Would adding it change the conclusion? From `Sajjad-Chaus/partA/`, I ran `python fertility_ablate.py --only v0 --eng-lines 4 5 8 --hin-lines 7 6 4` and repeated it with `--hin-lines 4 7 6`. Including Mysuru moved the two-pair result from 7.113402× to 6.225000×. Breaking all three matches left it at 6.225000×. Selection matters, and v0 cannot detect the order. I updated [A2](partA/analysis.md) and added a regression test for both orders. I also separated the empty-field bug from the choices of case and weighting. A change in the number alone doesn’t establish a bug.

### 16 December 2026 · Does the average hide differences between tasks?

The overall GPT-2 Hindi ratios looked close across FLORES (7.42×) and MASSIVE (7.15×). I checked whether that held within each source. The command `python evaluate.py --draws 10000 --seed 1337` now groups the original IDs by domain in a [separate table](partA/results/domains.csv). The three FLORES domains ranged from 7.34× to 7.51×. MASSIVE ranged from 5.66× for date and time to 8.19× for recommendations. Those two scenarios contain just 103 and 94 requests. I’d use the production mix to forecast demand. The original per-ID measurements and all human ratings stayed unchanged.

### 16 December 2026 · Checking the routing forecast

I initially picked cost per successful request for A4. A change in pricing or reply length could move that figure even if the input forecast were accurate. I changed the production metric to the signed percentage error in the language-to-English input-token ratio. As an offline check, `python reproduce.py --quick` compares the GPT-2 Hindi ratio on MASSIVE (7.1505×) with FLORES (7.4208×). The result is −3.64%. A live comparison needs the deployed tokenizer and matched task weights.

For submission, `python fertility_ablate.py --line-counts` exports all 140 starter observations by line number without copying the original sentences. The earlier `--lines` command still displays them locally.
