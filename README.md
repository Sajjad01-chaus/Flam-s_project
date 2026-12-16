# My audit of the tokenizer and serving report

**Sajjad Chaus · AI Intern assignment · Flam**

I started by trying to reproduce the claim that Hindi would cost six times as much to serve. I got the same 5.89× figure, but it measured tokens per word. When I compared translations of the same messages, the Hindi input ratio ranged from 1.57× to 7.42× across tokenizers. I’d check the deployed tokenizer before setting a budget.

I also found that the L4 throughput counter includes prompt tokens. At long batch 24, the reported 1,607.4 tokens/s worked out to about 201 generated tokens/s. For conversational replies, I’d test prompting first and check factual accuracy before scoring tone.

| Decision | Evidence |
| --- | --- |
| [A4 · Routing memo](Sajjad-Chaus/partA/memo.md) · [One-page PDF](Sajjad-Chaus/partA/memo.pdf) | [A1 and A3 · Corpus and comparison](Sajjad-Chaus/partA/corpus.md) · [A2 · Controlled tests](Sajjad-Chaus/partA/analysis.md) |
| [B1–B4 · L4 capacity and throughput](Sajjad-Chaus/partB/analysis.md) | [Calculations](Sajjad-Chaus/partB/capacity.py) |
| [C · Conversational replies](Sajjad-Chaus/partC/memo.md) · [One-page PDF](Sajjad-Chaus/partC/memo.pdf) | [Optional local experiments](Sajjad-Chaus/partC/pilot/README.md) |

## How I reproduced the results

I used Python 3.12 and kept the original assignment files out of Git. My setup has the supplied `starter_kit.zip` extracted at the repository root, with `starter_kit/` and `Sajjad-Chaus/` side by side. I ran this command from the root.

```powershell
python reproduce.py
```

The CPU run rebuilds Part A, recalculates Part B and checks the saved Part C replies and ratings. The first run downloads missing packages, public datasets and tokenizers. I use `python reproduce.py --quick` for an offline check with the starter kit in place.

[Detailed commands](Sajjad-Chaus/README.md) · [Lab notebook](Sajjad-Chaus/NOTEBOOK.md) · [AI disclosure](Sajjad-Chaus/AI_USAGE.md)
