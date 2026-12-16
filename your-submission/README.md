# Audit of the tokenizer and serving report

**My decisions.** Wait for production measurements before approving a sixfold Hindi budget. Test splitting a burst of 48 long requests into two groups of 24. Try a reversible prompt change for conversational replies and check factual accuracy before tone.

## Run it yourself

From a Git checkout, extract the supplied `starter_kit.zip` into the repository root. Skip this step if `starter_kit/fertility.py` is already present. Open PowerShell in the folder containing `reproduce.py`, `starter_kit` and `your-submission`. Use Python 3.12 and run

```powershell
python reproduce.py
```

The first run needs internet for missing packages, datasets and tokenizers. It runs on CPU without an API key. If Windows selects another Python version, use `py -3.12 reproduce.py`. The same command works inside `your-submission` if the original `starter_kit` stays beside it.

| Command | What to expect |
| --- | --- |
| `python reproduce.py --quick` | Offline. Checks the six inputs and 25 evidence files, totals the saved counts, recalculates B and decodes all three saved Hindi reviews. Runs 24 tests. |
| `python reproduce.py` | Adds a fresh corpus build, tokenization, domain results, intervals and controls. Compares rebuilt evidence with the submitted files. Runs 40 tests including the quick checks. |
| `python reproduce.py --full` | Also regenerates all 216 local Qwen replies and automated flags. Requires compatible Windows NVIDIA hardware and about 3.6 GB of weights plus packages. See [pilot requirements](partC/pilot/README.md). |

**How to recognize success.** Look for `PASS - core reproduction` and exit code 0 for the default run. On failure, read the first error above `FAIL`. A checksum mismatch identifies a changed input. Restore that file from the ZIP or redownload the named cache asset. Keep both copies if a rebuilt result differs.

The default and full runs print a new folder under `.cache/replay-*`. Open its `your-submission/partA/results` for the rebuilt tables, `capacity.txt` for B and `round3.txt` for the final pilot summary. Dependencies go under `.cache/reproduce` when needed. The runner leaves the submitted evidence untouched. Human judgments stay tied to the original outputs. Generation may differ across hardware.

## Read the evidence

| Question | Explanation | Check one number |
| --- | --- | --- |
| Which texts did we use? | [A1 corpus and limits](partA/corpus.md) | [Manifest](partA/results/corpus_manifest.json) · 1,012 FLORES and 2,974 MASSIVE evaluation IDs |
| Why does 5.89× mislead? | [A2 controlled tests](partA/analysis.md) | [Word ratios](partA/results/ablations.csv) · fixing the counter alone gives 5.9221× |
| What changes with the tokenizer? | [A3 matched comparison](partA/corpus.md) | [Results](partA/results/evaluation.csv) · Hindi/English on FLORES ranges from 1.57× to 7.42× |
| Does the task matter? | [Breakdown by domain](partA/results/domains.csv) | GPT-2 on MASSIVE Hindi/English ranges from 5.66× to 8.19× |
| How should we route requests? | [A4 memo](partA/memo.md) | Track the signed percentage error in the predicted input-token ratio to English |
| How much can one L4 serve? | [B1–B4 calculations](partB/analysis.md) | Long batch 24 generates about 201 tokens/s |
| Which style intervention should we try? | [C memo](partC/memo.md) · [Local pilot](partC/pilot/README.md) | Style prompting generated 3,020 tokens versus 2,177 neutral in round three |

[Lab notebook](NOTEBOOK.md) · [AI disclosure](AI_USAGE.md) · [Evidence hashes](evidence.sha256)

<details>
<summary>Optional individual experiments and new inputs</summary>

From the extracted root, these two commands use the standard library. For earlier pilot rounds, use `--round2` or omit the round flag for round one.

```powershell
python -B your-submission/partB/capacity.py
python -B your-submission/partC/pilot/summary.py --round3
```

For the short commands in A2 and A3, use a working copy. Manual builds write to that copy. After the default run, reuse its cached archives and pinned packages. In PowerShell, use `& $py` in place of `python` for individual experiments.

```powershell
$env:TIKTOKEN_CACHE_DIR = (Resolve-Path .cache/tiktoken).Path
$py = if (Test-Path .cache/reproduce/core/Scripts/python.exe) {
    (Resolve-Path .cache/reproduce/core/Scripts/python.exe).Path
} else { "python" }
Set-Location your-submission/partA
& $py prepare_corpus.py
& $py fertility_ablate.py --only whitespace --lines
& $py evaluate.py --draws 10000 --seed 1337
& $py hindi_review.py
& $py verify_controls.py
& $py -B -m unittest discover -v
```

For two new UTF-8 files, use `python fertility_ablate.py --english EN.txt --hindi HI.txt --only whitespace --counts`. Replace the filenames with your own paths. Use `--lines` instead of `--counts` to inspect the individual texts. Line numbers start at 1 and include blank lines, which are skipped. Verify translations before treating the rows as pairs.

The original benchmark (`starter_kit/fertility.py`) uses the first language as its reference. Run this from the same Part A directory to compare with [the saved baseline](partA/results/v0_stdout.txt).

```powershell
& $py ../../starter_kit/fertility.py --corpus eng=../../starter_kit/corpus_sample/eng_sample.txt --corpus hin=../../starter_kit/corpus_sample/hin_sample.txt --tokenizer gpt2
```

</details>
