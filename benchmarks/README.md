# Benchmark results

Choose a measurement, then a version. **38f-fastpp** uses GSQ-RCO IQ3_XXS. **base-dflash2** uses the same target on stock llama.cpp. IQ2 runs carry the iq2 prefix.

| Measurement | Contents |
|---|---|
| [Decode](decode/README.md) | Python, C++ and prose generation in tokens/s. |
| [Prefill](prefill/README.md) | Prompt processing speed in tokens/s. |
| [Retrieval](retrieval/README.md) | File paths, synthetic inventory and source questions. |
| [Quality](quality/README.md) | Six exams with shared questions and one score file per version. |
| [Consistency](consistency/README.md) | Six greedy completions per version with and without drafting, capped at 96 tokens. |
| [Token agreement](token-agreement/README.md) | Top prediction compared with the same-quantization baseline. |
| [Perplexity](perplexity/README.md) | WikiText-2 target logits. |
| [KL divergence](kl-divergence/README.md) | KL divergence in nats from the baseline distribution to the tested distribution. |
| [Real world](real-world/README.md) | Nine historical Goose tasks. |

## Earlier runs and verification

[Historical comparisons](history.md) · [Original reports, replay scripts and diagnostics](archive/README.md)

Raw logs, private source snapshots, cache files, keys, reasoning traces and reference logits are excluded.
