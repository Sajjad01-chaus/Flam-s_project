# A2 · What the 5.89× ratio measures

**I reproduced the 5.89× figure. I wouldn’t use it to set the Hindi budget.** The script compares average tokens per word on two different sets of sentences. Fixing the word counter still leaves the question of what it costs to serve equivalent requests.

**Fertility means tokens per word.** One translated sentence gives ratios from 3.036× to 8.095× depending on the unit. Treating any of these as a serving cost multiplier is the conceptual error. The last two checks below show why the unit and the choice of messages matter.

## One change at a time

I compared each change with v0. Only the last row combines changes. EN and HI are tokens per word. Percentages use unrounded Hindi/English ratios. The last column compares tokens per Unicode code point, which the report calls tokens per character. I ran the commands from `Sajjad-Chaus/partA/` after [setup](../README.md).

The [unrounded means](results/v0_precision.txt) give 5.887148×. Dividing the displayed 7.45 by 1.27 gives 5.866142×. The difference comes from rounding.

| Run | What it tests | EN | HI | HI / EN | Change | HI / EN per code point |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v0 | Baseline | 1.265206 | 7.448452 | 5.887148× | — | 6.998478× |
| Whitespace split | Counting bug | 1.283063 | 7.598452 | 5.922121× | +0.594% | 6.998478× |
| Preserve case | Preprocessing choice | 1.229329 | 7.448452 | 6.058958× | +2.918% | 7.192069× |
| Pool counts | Weighting choice | 1.253165 | 7.403226 | 5.907625× | +0.348% | 7.162382× |
| Disable NFC | Normalization control | 1.265206 | 7.448452 | 5.887148× | 0% | 6.998478× |
| Seed 0 instead of 1337 | Determinism control | 1.265206 | 7.448452 | 5.887148× | 0% | 6.998478× |
| Whitespace + preserve case + pool | Combined effect | 1.230769 | 7.524590 | 6.113730× | +3.849% | 7.386207× |

```text
python fertility_ablate.py
python fertility_ablate.py --counts
python fertility_ablate.py --line-counts
```

The [ratios](results/ablations.csv), [totals and changed-line counts](results/counts.csv) and [individual counts](results/lines.csv) preserve the evidence. I use `--lines` locally to include the supplied sample text. Ratios use full precision. The default applies NFC, lowercases each stripped nonblank line, splits on literal spaces and averages line rates, just like [the original run](results/v0_stdout.txt).

### 1. Repeated spaces create empty words

`python fertility_ablate.py --only whitespace --lines`

I kept the input to GPT-2 fixed and changed only the word counter from `split(" ")` to `split()`. English line 7 contains two spaces after “books”. Its 10 tokens went from 10/8 = 1.25 to 10/7 = 1.429 tokens per word. Hindi line 10 contains two spaces after “किताबें”. Its 45 tokens went from 45/6 = 7.5 to 45/5 = 9. Counting empty fields depressed both means and understated their ratio by 0.034973×.

### 2. Lowercasing changes what GPT-2 sees

`python fertility_ablate.py --only case --lines`

When I restored the original case of “NASA and ISRO” on English line 6, the count fell from 11 to 10. Lines 2 and 10 also lost one token each. English fell from 99 to 96 tokens and Hindi stayed at 459. This raised the ratio by 0.171810×. I kept the original case in the main comparison because lowercasing changes the text a model would receive. The direction could change with the corpus or tokenizer.

### 3. The aggregation rule defines the question

`python fertility_ablate.py --only pooled --eng-lines 3 8 --hin-lines 2 5`

For English lines 3 and 8, equally weighting the sentences gives (13/12 + 9/6)/2 = 1.2917. Weighting each counted word equally gives (13 + 9)/(12 + 6) = 1.2222. The shorter line has the higher rate and gets less weight in the second calculation. On all ten lines per language, pooling alone raises the ratio by 0.020477×. I use the pooled figure for corpus tokens per word. Both calculations still depend on which sentences went into the sample.

### 4. Two checks with zero effect on the samples

```text
python fertility_ablate.py --only no_nfc --counts
python fertility_ablate.py --only seed --seed 0
python fertility_ablate.py --only seed --seed 42
python -B -m unittest -v test_metrics
```

All 20 source lines were already NFC. Removing normalization changed zero texts or token counts. As a positive control, the test uses `cafe\u0301` with a combining accent. NFC reduces five code points to four and four GPT-2 tokens to three. That control shows the switch can matter on other inputs.

The original functions and the audit agree for seeds 1337, 0 and 42. This deterministic benchmark has no sampling step. Both checks leave the ratio unchanged, so neither justifies a defect claim here.

The NFC result depends on the text. On FLORES devtest, NFC changed [93 of 1,012 trimmed Hindi strings](results/corpus_manifest.json). With case preserved, disabling NFC reduced [Hindi GPT-2 tokens](results/evaluation.csv) from 200,688 to 200,467 (−221, or −0.11%). English stayed at 27,044. The effect is small on this corpus and zero on the starter lines. I checked this with `python prepare_corpus.py` and `python evaluate.py --draws 10000 --seed 1337`.

## Does the character metric confirm the cost claim?

`python fertility_ablate.py --only v0 --counts`

The report predicts longer Hindi words. Counting non-whitespace code points including punctuation gives **238/61 = 3.902 for Hindi and 379/78 = 4.859 for English**. The Hindi average is about 20% lower on these samples. This contradicts that proposed explanation within the sample. It cannot establish a general property of either language.

**Does the result survive matching the content?** I ran `python fertility_ablate.py --aligned`. For each language, I divided `non_space_codepoints` by `whitespace_words` in the [FLORES devtest rows](results/aligned_controls.csv). I used the same whitespace rule even when v0 counts empty fields.

| Text across 1,012 matched messages | English | Hindi | Hindi relative to English |
| --- | ---: | ---: | ---: |
| v0, lowercased | 111,078 / 21,901 = 5.072 | 106,543 / 25,643 = 4.155 | −18.08% |
| Combined, original case | 111,077 / 21,901 = 5.072 | 106,543 / 25,643 = 4.155 | −18.08% |

Hindi has more whitespace words per message but fewer code points per word. GPT-2 still uses 6.34 times as many tokens per word on the case-preserved text. Longer words cannot explain that gap here. Code points count combining marks separately and whitespace boundaries can differ across languages.

I used a single matched example to check whether the character ratio independently confirms the word ratio. English line 5 and Hindi line 6 both describe a train arriving exactly on time.

```text
python fertility_ablate.py --only v0 --eng-lines 5 --hin-lines 6
```

| Unit | English | Hindi | Hindi / English |
| --- | ---: | ---: | ---: |
| Tokens per sentence | 7 | 40 | 5.714× |
| Tokens per word | 7/6 | 40/5 | 6.857× |
| Tokens per code point | 7/34 | 40/24 | 8.095× |
| Tokens per UTF-8 byte | 7/34 | 40/64 | 3.036× |

All four ratios reuse the same token counts. Changing the denominator alone produces a range from 3.036× to 8.095×. For example, the word ratio multiplies the sentence ratio by 6/5 because the translations contain different word counts. A sentence-level comparison holds the message approximately constant. Actual serving cost also depends on generated responses and the serving configuration.

## The sample cannot establish a matched comparison

English line 1 concerns airport traffic and Hindi line 1 concerns morning tea. I selected three translations elsewhere in the files. Cricket maps from English line 4 to Hindi line 7, the train from 5 to 6, and the Mysuru trip next week from 8 to 4. I then shuffled only the Hindi order.

```text
python fertility_ablate.py --only v0 --eng-lines 4 5 8 --hin-lines 7 6 4 --lines
python fertility_ablate.py --only v0 --eng-lines 4 5 8 --hin-lines 7 6 4
python fertility_ablate.py --only v0 --eng-lines 4 5 8 --hin-lines 4 7 6
```

| English order | Hindi order | Matching meanings | Word ratio |
| --- | --- | ---: | ---: |
| Cricket, train, Mysuru | Cricket, train, Mysuru | 3 of 3 | 6.225000× |
| Cricket, train, Mysuru | Mysuru, cricket, train | 0 of 3 | 6.225000× |

Both orders give 1.269841 English and 7.904762 Hindi tokens per word. The script averages each language independently, so breaking all three pairs changes the ratio by zero. Selecting these three messages instead of all ten raises the ratio by 0.337852×. That difference shows sensitivity to content selection. It cannot isolate the bias due to mismatching.

**Follow-up on the prepared corpora** — I ran `python fertility_ablate.py --aligned` to reproduce [all 56 control rows](results/aligned_controls.csv). Literal-space splitting **understated** Kannada/English fertility on FLORES. It counted 377 extra Kannada fields (16,477 instead of 16,100) while English stayed at 21,901. Dividing the same Kannada token counts by larger word counts lowered its line mean. Fixing only the counter left the 367,388 Kannada GPT-2 tokens unchanged and took the ratio from 17.5318× to 17.8809×. The correction raises the original by 1.99%. Equivalently, the original was 1.95% below the corrected value. The same change on MASSIVE left the ratio at 17.5626×. See [the matched comparison](corpus.md) for the effect of changing the tokenizer and the unit.
