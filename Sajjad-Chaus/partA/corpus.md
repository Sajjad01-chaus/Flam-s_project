# A1 and A3 · Token demand for the same messages

**I wanted to know how many input tokens it takes to say the same thing in each language.** Across 1,012 matched FLORES messages, Hindi used 7.42 times the English input tokens with GPT-2, 4.42 with Qwen3, 2.79 with DeepSeek-R1 and 1.57 with o200k_base. That spread is why I would check the deployed tokenizer before setting a Hindi budget.

## A1 · What went into the corpus

| Source and role | Shared rows | Texts in four languages | Matching key |
| --- | ---: | ---: | --- |
| FLORES-200 dev, development checks only | 997 | 3,988 | Split and original line number |
| FLORES-200 devtest, primary comparison | 1,012 | 4,048 | Split and original line number |
| MASSIVE 1.1 test, short-request comparison | 2,974 | 11,896 | Original utterance ID |

**What counts as one example?** A shared ID has four texts, one per language. I scored 3,986 IDs (15,944 texts) with four tokenizers. That gives 63,776 counts. The 997 development IDs were for testing the pipeline only.

[FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) lets me compare translations of the same sentences. The primary set covers 281 article URLs, with 341 Wikinews, 351 Wikibooks and 320 Wikivoyage sentences. The development and evaluation splits share zero article URLs and zero identical raw sentences within each language. I checked this with `python -B -m unittest test_corpus.CorpusTests.test_flores_dev_and_evaluation_are_disjoint` after [setup](../README.md).

[Amazon MASSIVE 1.1](https://github.com/alexa/massive) covers 18 assistant scenarios. The median English request has six words versus 21 in FLORES. I kept these shorter, sometimes localized requests separate. In the [manifest](results/corpus_manifest.json), the 2,974 IDs include 2,970 distinct English texts and 2,945 distinct Hindi texts. Some wording repeats. Eight Hindi entries contain only ASCII characters, including Romanized Hindi and names. Two Kannada entries do too. I retained them. A locale label alone does not guarantee a particular script.

The [builder](prepare_corpus.py) verifies both archive hashes, preserves the raw strings and keeps one row with four language fields. FLORES has positional alignment. All four file lengths must match the metadata before any cleaning. MASSIVE is joined by ID and checked for equal scenario and intent across locales. No blank or missing texts, duplicate IDs or exclusions occurred. Identical text under separate IDs remains in the sample to preserve the original distribution. [Source profile](results/corpus_candidates.json) · [Build manifest](results/corpus_manifest.json)

| Language | FLORES field | MASSIVE locale |
| --- | --- | --- |
| English | eng_Latn | en-US |
| Hindi | hin_Deva | hi-IN |
| Kannada | kan_Knda | kn-IN |
| Tamil | tam_Taml | ta-IN |

### My English–Hindi review

I rated 30 English–Hindi pairs without seeing suggested answers. I used four pairs from each FLORES devtest domain and one from each MASSIVE scenario. None overlapped with the 39 records screened earlier in the [notebook](../NOTEBOOK.md).

| Source | Same meaning | Localized | Meaning changed | Unsure |
| --- | ---: | ---: | ---: | ---: |
| FLORES devtest | 12 | 0 | 0 | 0 |
| MASSIVE test | 9 | 2 | 4 | 3 |

I counted the transliterated “user friendly” in MASSIVE 1084 as preserving the meaning. In 5552, I flagged काम (work) where I expected कम (less). Some calls were less clear. I marked 13774 as changed because both locations differed, though the request still asks for a distance. Someone else might call that localization. I kept my [original ratings](results/hindi_review.csv).

I ran `python hindi_review.py` from this directory to verify the sample and [repeat the sensitivity analysis](results/hindi_sensitivity.csv). Omitting the four changed pairs from both sides moved the MASSIVE Hindi/English ratios by at most 0.032% relative to the full set. The largest change was DeepSeek-R1, from 2.79139× to 2.79227×. Omitting all nine reviewed pairs outside “same meaning” moved each ratio by less than 0.014%. These checks address only those specific rows. All primary estimates retain the complete splits.

**Limits.** I rated only 9 of 18 MASSIVE pairs as having the same meaning. I didn’t review the remaining 2,956 English–Hindi pairs, so dropping the nine flagged examples tells me little about possible differences elsewhere. I use FLORES for the headline comparison and MASSIVE to check whether the four tokenizers rank in the same order on localized requests. They do for each language. I had no human review for Kannada or Tamil. Neither benchmark tells me how often users switch languages, how long real chats and replies are, or how good the answers will be.

## A3 · Which number belongs in a routing discussion?

My headline number is **total input tokens in the target language divided by total English input tokens for the same message IDs, using the same tokenizer**. If I replay the same 1,012 requests, this ratio tells me how much input the model processes relative to English. I sum first because averaging individual ratios would give a two-token English request as much weight as a 50-token one. Translations can change both word count and byte length, so I use those units to explain the gap.

I ran `python evaluate.py --draws 10000 --seed 1337` from this directory after [setup](../README.md). The English column gives mean input tokens per message. The other columns give multiples of that count. For example, GPT-2 averages 26.72 tokens per English FLORES sentence and 198.31 per Hindi sentence, a ratio of 7.42×.

Parentheses give 95% paired bootstrap intervals. I drew 10,000 new samples with replacement, keeping translations and tokenizer results together. I sampled whole FLORES articles because sentences in one article often share vocabulary. For MASSIVE I sampled request IDs. Repeated templates may make those intervals too narrow. The intervals describe variation within each source.

### FLORES-200 devtest

| Tokenizer | English tokens/message | Hindi | Kannada | Tamil |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 | 26.72 | 7.42 (7.31–7.54) | 13.58 (13.38–13.78) | 15.54 (15.31–15.76) |
| Qwen3-0.6B | 27.29 | 4.42 (4.35–4.49) | 6.92 (6.81–7.03) | 6.11 (6.01–6.21) |
| DeepSeek-R1 | 26.72 | 2.79 (2.76–2.83) | 3.68 (3.64–3.73) | 3.07 (3.03–3.11) |
| o200k_base | 26.55 | 1.57 (1.55–1.59) | 1.97 (1.94–1.99) | 1.98 (1.95–2.00) |

### MASSIVE 1.1 test

| Tokenizer | English tokens/request | Hindi | Kannada | Tamil |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 | 7.56 | 7.15 (7.07–7.23) | 13.75 (13.60–13.89) | 15.53 (15.35–15.70) |
| Qwen3-0.6B | 7.37 | 4.39 (4.34–4.43) | 7.28 (7.21–7.36) | 6.35 (6.28–6.42) |
| DeepSeek-R1 | 7.49 | 2.79 (2.76–2.82) | 3.77 (3.73–3.80) | 3.11 (3.07–3.14) |
| o200k_base | 7.29 | 1.54 (1.52–1.55) | 2.06 (2.03–2.08) | 2.01 (1.99–2.04) |

### Does the type of request change the answer?

I repeated the same calculation within each [domain](results/domains.csv) using the command above. For GPT-2, the Hindi/English ratio ranges from 7.34× to 7.51× across the three FLORES sources. The MASSIVE average of 7.15× hides a wider spread.

| MASSIVE scenario | IDs | GPT-2 Hindi / English | o200k_base Hindi / English |
| --- | ---: | ---: | ---: |
| Date and time | 103 | 4,703 / 831 = 5.66× | 932 / 776 = 1.20× |
| Recommendations | 94 | 6,652 / 812 = 8.19× | 1,258 / 791 = 1.59× |

These are the lowest and highest MASSIVE scenarios for GPT-2 Hindi. The four tokenizers kept the same order by relative input demand in all 21 domains for each target language. The size of the gap still depends on the requests. Some scenarios have as few as 57 IDs, and content and localization vary together. I would measure the actual traffic mix before forecasting costs. The `ascii_only` field counts texts consisting entirely of ASCII characters. I sum it for one tokenizer and language at a time to avoid counting each text four times.

### How would I catch a bad forecast?

I ran `python reproduce.py --quick` from the repository root. I treated the FLORES Hindi/English GPT-2 ratio as a prediction and the MASSIVE ratio as a separate observation. Using [the recorded totals](results/evaluation.csv), the signed percentage error is **100 × ((160,714 / 22,476) / (200,688 / 27,044) − 1) = −3.64%**. The observed ratio is lower than predicted. This is a check across two public datasets with different domains. It does not measure production error.

In production I would first establish the reference with the deployed tokenizer. For each detected language and English, I’d average the user-message token counts within each shared task category, then combine those means with the same task weights. I’d divide the language average by the English average. Equal weights across languages prevent a different mix of tasks from driving the comparison. I’d use the same preprocessing and exclude instructions, chat history and generated replies because the [forecast](memo.md) covers user text only.

### Check the denominator

For the Hindi and English FLORES rows, the text occupies 337,439 and 132,096 UTF-8 bytes respectively, a constant 2.5545× across encoders. The Hindi/English token ratio equals **relative byte length × relative tokens per byte**.

| Tokenizer | Hindi / English token totals | Relative tokens per word | Relative tokens per byte | Relative tokens per message |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 | 200,688 / 27,044 | 6.338 | 2.905 | 7.421 |
| Qwen3-0.6B | 121,957 / 27,621 | 3.771 | 1.728 | 4.415 |
| DeepSeek-R1 | 75,484 / 27,041 | 2.384 | 1.093 | 2.791 |
| o200k_base | 42,247 / 26,873 | 1.343 | 0.615 | 1.572 |

With o200k_base, Hindi needs fewer tokens per byte yet more tokens per message. That reversal illustrates the risk of using compression as a request-cost proxy. English totals are similar across the four encoders. Most of the variation in these ratios comes from how each represents Hindi.

### Reconciling 5.89× with 7.42×

I ran `python fertility_ablate.py`, `python fertility_ablate.py --aligned` and `python verify_controls.py`. The first change replaces the sample, the second combines the three adjustments isolated in [A2](analysis.md), and the last changes the unit.

| GPT-2 calculation | Hindi / English | Difference from prior step |
| --- | ---: | ---: |
| Starter data, original line-mean fertility | 5.8871× | — |
| FLORES devtest, same v0 calculation | 6.1095× | +0.2223× |
| Same FLORES rows, preserve case, split on whitespace and pool by word | 6.3379× | +0.2284× |
| Identical prepared text, pool by matched message | 7.4208× | +1.0829× |

The split between effects depends on the order of changes. Only the last comparison isolates the denominator on the final prepared strings. Hindi has 25,643 whitespace words versus 21,901 in English across the same 1,012 messages. Hence 6.3379 × (25,643 / 21,901) = 7.4208 after rounding. More Hindi words per message shrink the per-word ratio. They do not explain the entire difference from the starter report.

| FLORES language | Words/message | GPT-2 tokens/UTF-8 byte | GPT-2 tokens spanning one byte |
| --- | ---: | ---: | ---: |
| English | 21.64 | 0.205 | 11.1% |
| Hindi | 25.34 | 0.595 | 48.3% |
| Kannada | 15.91 | 0.979 | 98.0% |
| Tamil | 16.58 | 0.997 | 99.8% |

Hindi uses 200,688 tokens for 337,439 bytes. Directly inspecting GPT-2 token byte lengths finds 96,953 single-byte tokens. The near-one-token-per-byte description fits Kannada and Tamil much better. These are whole-language file results, including spaces, numerals and punctuation.

### Supplementary multilingual control

I included [XLM-R base](https://huggingface.co/FacebookAI/xlm-roberta-base) as a multilingual SentencePiece comparison. On FLORES, XLM-R used **1.40, 1.49, 2.58 and 2.47 tokens per whitespace word** for English, Hindi, Kannada and Tamil respectively. Its Hindi/English ratio is about 1.06× per word and 1.25× per message. I ran `python verify_controls.py` for the [rates per byte, word and message](results/coverage.csv). The table shows message ratios relative to English with the same paired bootstrap.

| Source | Hindi | Kannada | Tamil | Unknown tokens |
| --- | ---: | ---: | ---: | ---: |
| FLORES devtest | 1.25 (1.23–1.26) | 1.35 (1.34–1.37) | 1.35 (1.33–1.36) | 0 |
| MASSIVE test | 1.21 (1.20–1.22) | 1.35 (1.34–1.37) | 1.31 (1.29–1.32) | 0 |

I checked that the unknown-token detector fired on a separate private-use character. Even with zero unknown tokens on the benchmark, 460 of 1,012 Kannada FLORES rows changed on decoding. Of these, 169 matched after whitespace collapse alone and 289 more matched after treating joiners as spaces and collapsing whitespace. Only 505 FLORES rows round-tripped exactly in all four languages. On this selected subset, the Hindi, Kannada and Tamil ratios were 1.24×, 1.33× and 1.34×. I kept XLM-R separate because the other four encoders recovered the prepared text exactly.

### Controls and reproducibility

- Each run encodes one case-preserved, boundary-trimmed NFC string without prompts, padding, truncation or added special tokens. Every primary encoding decoded exactly to that prepared string. The two Hugging Face assets are [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer.json) and [DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/tokenizer.json). See [pinned revisions and hashes](encoders.py) and [dependency versions](../requirements.txt).
- Changing only internal whitespace by collapsing runs reduced Kannada FLORES o200k_base tokens from 52,886 to 52,534 (−0.67%). Omitting external NFC reduced Hindi FLORES GPT-2 tokens from 200,688 to 200,467 (−0.11%). The Qwen tokenizer applies NFC internally. Neither change explains the gap across tokenizers.
- [Full measurements](results/evaluation.csv) include counts per message, word, byte and code point, sensitivity runs and intervals. [Per-ID token counts](results/token_counts.csv) allow independent aggregation. The [original-script controls](analysis.md) change the word counter separately from the input text.
- Input token demand alone cannot select a serving model. A usable route requires a compatible tokenizer and model, measured answer quality, generation length, latency and actual serving rates. The measurements here cover text encoding only.
