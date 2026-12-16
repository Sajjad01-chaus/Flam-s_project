# A4 · Should Indic requests get a separate route?

**I recommend holding off on a separate Indic route and a sixfold Hindi budget.** I reproduced the 5.89× figure, but it answers a different question. It compares GPT-2 tokens per word across two sets of sentences with different content. For a routing decision, I want to know what it costs to handle the same task in each language.

**What I measured.** I compared the same 1,012 FLORES messages in four languages. For each tokenizer, I divided each language’s total input tokens by the English total.

| Tokenizer | Hindi | Kannada | Tamil |
| --- | ---: | ---: | ---: |
| o200k_base | 1.57× | 1.97× | 1.98× |
| DeepSeek-R1 | 2.79× | 3.68× | 3.07× |
| Qwen3-0.6B | 4.42× | 6.92× | 6.11× |
| GPT-2 | 7.42× | 13.58× | 15.54× |

For Hindi with o200k_base, the 95% interval was 1.55–1.59× when I resampled FLORES articles. Even the order of Kannada and Tamil changes. GPT-2 uses more tokens for Tamil, while Qwen3 uses more for Kannada. That makes a single multiplier for all Indic traffic hard to justify.

**Biggest caveat.** I can’t identify FLM-4B’s tokenizer from its 128k vocabulary size. I measured inputs only. Reply lengths, batching and answer quality can all affect serving cost. The interval describes variation within FLORES.

**One production metric.** I’d track the **percentage error in the predicted input-token ratio** for each language. I’d first run the deployed tokenizer on the matched FLORES set to establish the predicted ratio to English. Each week, I’d divide mean user-message tokens per request in that language by the English mean. I’d weight both means to the same mix of tasks and count only user text in both settings.

**Error = 100 × (observed ratio / predicted ratio − 1).** A positive value means I underestimated input demand. As an [offline example](corpus.md), GPT-2’s Hindi ratio falls from 7.42× on FLORES to 7.15× on MASSIVE, an error of −3.64% using unrounded values. If production consistently misses the forecast, I’d check language labels and workload differences, then revise the forecast before changing routes.

[Measurements, intervals and methodology](corpus.md) · [Original benchmark audit](analysis.md)
