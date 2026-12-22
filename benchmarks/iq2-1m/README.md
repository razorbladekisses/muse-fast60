# IQ2 quality records

All four builds report token agreement, perplexity, KL divergence and retrieval.

| Results | Additional exams |
|---|---|
| [38c](iq2-1m-38c-quality.csv) | Six exams, 100 questions each |
| [38b](iq2-1m-38b-quality.csv) | — |
| [38a](iq2-1m-38a-quality.csv) | Three completed exams and 17 MATH-500 questions |
| [22a](iq2-1m-22a-quality.csv) | — |

The 38c exams used a 1M window, a 120 W RTX 3060 limit and deterministic samples with seed 170. GSM8K, GPQA Diamond, MMLU-Pro, MATH-500 and HumanEval+ allowed reasoning with a 16,384-token reasoning budget and 24,576 total output tokens. IFEval used direct answers with an 8,192-token limit. None of the six sets had a truncated answer.

For MMLU-Pro question 10238, the main table uses the corrected key (G). The CSV also scores the same answers with the upstream key (F).

Agreement and KL use the same-quantization stock reference over 8,160 scored positions. KL is in nats per token. Short retrieval measures three depot codes per prompt. [Long-context retrieval](../iq2-38c/adaptive/README.md) uses separate questions and scoring.

[Standard reference](../iq2-standard/iq2-standard-patched-quality.csv) · [Stock reference](../iq2-base/iq2-base-stock-quality.csv) · [Speculative consistency](../speculative/README.md)
