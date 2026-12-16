# Tokenizer and serving audit

The audit tests the proposed Hindi budget, reconciles the L4 throughput log and recommends a first experiment for conversational replies.

| Decision | Evidence |
| --- | --- |
| [A4 · Routing memo](your-submission/partA/memo.md) · [One-page PDF](your-submission/partA/memo.pdf) | [A1 and A3 · Corpus and comparison](your-submission/partA/corpus.md) · [A2 · Controlled tests](your-submission/partA/analysis.md) |
| [B1–B4 · L4 capacity and throughput](your-submission/partB/analysis.md) | [Calculations](your-submission/partB/capacity.py) |
| [C · Conversational replies](your-submission/partC/memo.md) · [One-page PDF](your-submission/partC/memo.pdf) | [Optional local experiments](your-submission/partC/pilot/README.md) |

## Reproduce the results

Use Python 3.12. The private repository excludes the original assignment materials. Extract the supplied `starter_kit.zip` here so that `starter_kit/fertility.py` sits beside the `your-submission` folder under the same root. Skip extraction if that file is already present.

```powershell
python reproduce.py
```

The CPU run rebuilds Part A, recalculates Part B and checks the saved Part C replies and ratings. The first run downloads missing dependencies and public datasets and tokenizers. For a shorter offline check after placing the starter kit, run `python reproduce.py --quick`.

[Detailed commands](your-submission/README.md) · [Lab notebook](your-submission/NOTEBOOK.md) · [AI disclosure](your-submission/AI_USAGE.md)
