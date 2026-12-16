# My experiments and reproduction commands

**Sajjad Chaus · AI Intern assignment · Flam**

I’d wait for production measurements before approving a sixfold Hindi budget. For the L4, I’d test splitting a burst of 48 long requests into two groups of 24. For conversational replies, I’d try a prompt change first and check factual accuracy before tone.

## How I ran the audit

I extracted the supplied `starter_kit.zip` into the repository root. With `starter_kit/fertility.py` in place, I ran the following command in PowerShell from the folder containing `reproduce.py`, `starter_kit` and `Sajjad-Chaus`.

```powershell
python reproduce.py
```

I used Python 3.12 on CPU without an API key. The first run needs internet for missing packages, datasets and tokenizers. On Windows, `py -3.12 reproduce.py` selects the same Python version. The command also works inside `Sajjad-Chaus` with `starter_kit` beside it.

| Command | What to expect |
| --- | --- |
| `python reproduce.py --quick` | Offline. Checks the six inputs and 25 evidence files, totals the saved counts, recalculates B and decodes all three saved Hindi reviews. Runs 24 tests. |
| `python reproduce.py` | Adds a fresh corpus build, tokenization, domain results, intervals and controls. Compares rebuilt evidence with the submitted files. Runs 40 tests including the quick checks. |
| `python reproduce.py --full` | Also regenerates all 216 local Qwen replies and automated flags. Requires compatible Windows NVIDIA hardware and about 3.6 GB of weights plus packages. See [pilot requirements](partC/pilot/README.md). |

**How I checked the run.** The default command finished with `PASS - core reproduction` and exit code 0. On failure, the first error above `FAIL` identifies the failing step. A checksum mismatch means a file differs from the recorded version. I keep both copies when comparing results.

Each default or full run prints a new folder under `.cache/replay-*`. I check `Sajjad-Chaus/partA/results` for the rebuilt tables, `capacity.txt` for B and `round3.txt` for the final pilot summary. Dependencies go under `.cache/reproduce` when needed. The runner leaves my saved evidence untouched. My ratings apply only to the original outputs. Generation may differ across hardware.

## Where I recorded the evidence

| Question | Explanation | Check one number |
| --- | --- | --- |
| Which texts did I use? | [A1 corpus and limits](partA/corpus.md) | [Manifest](partA/results/corpus_manifest.json) · 1,012 FLORES and 2,974 MASSIVE evaluation IDs |
| Why does 5.89× mislead? | [A2 controlled tests](partA/analysis.md) | [Word ratios](partA/results/ablations.csv) · fixing the counter alone gives 5.9221× |
| What changes with the tokenizer? | [A3 matched comparison](partA/corpus.md) | [Results](partA/results/evaluation.csv) · Hindi/English on FLORES ranges from 1.57× to 7.42× |
| Does the task matter? | [Breakdown by domain](partA/results/domains.csv) | GPT-2 on MASSIVE Hindi/English ranges from 5.66× to 8.19× |
| What would change my routing decision? | [A4 memo](partA/memo.md) | I’d track the signed percentage error in the predicted input-token ratio to English |
| How much can one L4 serve? | [B1–B4 calculations](partB/analysis.md) | Long batch 24 generates about 201 tokens/s |
| Which style intervention would I try first? | [C memo](partC/memo.md) · [Local pilot](partC/pilot/README.md) | Style prompting generated 3,020 tokens versus 2,177 neutral in round three |

[Lab notebook](NOTEBOOK.md) · [AI disclosure](AI_USAGE.md) · [Evidence hashes](evidence.sha256)

<details>
<summary>Optional individual experiments and new inputs</summary>

I ran these standard-library checks from the root. The `--round2` flag selects the second pilot. Omitting the flag selects the first.

```powershell
python -B Sajjad-Chaus/partB/capacity.py
python -B Sajjad-Chaus/partC/pilot/summary.py --round3
```

I use a working copy for individual A2 and A3 experiments because manual builds write to that copy. After the default run, I can reuse its cached archives and pinned packages. In PowerShell, `& $py` selects the interpreter for each experiment.

```powershell
$env:TIKTOKEN_CACHE_DIR = (Resolve-Path .cache/tiktoken).Path
$py = if (Test-Path .cache/reproduce/core/Scripts/python.exe) {
    (Resolve-Path .cache/reproduce/core/Scripts/python.exe).Path
} else { "python" }
Set-Location Sajjad-Chaus/partA
& $py prepare_corpus.py
& $py fertility_ablate.py --only whitespace --lines
& $py evaluate.py --draws 10000 --seed 1337
& $py hindi_review.py
& $py verify_controls.py
& $py -B -m unittest discover -v
```

For two new UTF-8 files, my command is `python fertility_ablate.py --english EN.txt --hindi HI.txt --only whitespace --counts`. I use `--lines` instead of `--counts` to inspect individual texts. Source line numbers start at 1 and include blank lines, which the script skips. I check translations before treating rows as pairs.

The original benchmark (`starter_kit/fertility.py`) uses the first language as its reference. From the same Part A directory, this is how I compare its output with [my saved baseline](partA/results/v0_stdout.txt).

```powershell
& $py ../../starter_kit/fertility.py --corpus eng=../../starter_kit/corpus_sample/eng_sample.txt --corpus hin=../../starter_kit/corpus_sample/hin_sample.txt --tokenizer gpt2
```

</details>
