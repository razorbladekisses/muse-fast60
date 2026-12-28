# Benchmark results

## 38i and 38f-fastpp

The [README performance tables](../README.md#38i) use the same GSQ-RCO IQ3_XXS model and [four prompts](decode/38f-fastpp-prompts.json) on one RTX 3060. [Compare both profiles](iq3-38i/readme-matched/results.md) at 0, 262K, 512K and 1M context. Each rate uses the total timed tokens divided by the total server time for that operation.

| Profile | Runs per task | Prefill | Complete responses | File paths |
|---|---:|---|---|---|
| 38i | 2 | [Pooled rates](iq3-38i/readme-matched/summary.csv) | [Rates and latency](iq3-38i/readme-matched/rounds.csv) | [Scores per run](iq3-38i/readme-matched/measurements.csv) |
| 38f-fastpp (default) | 1 | [Rates](prefill/38f-fastpp.csv) | [Rates and prompts](decode/38f-fastpp-full.csv) | [Scores](retrieval/38f-fastpp.csv) |

[Per-run comparison](iq3-38i/readme-matched/comparison.csv) · [All 48 requests for 38i](iq3-38i/readme-matched/measurements.csv)

## By measurement

**base-dflash2** uses the same target on stock llama.cpp. IQ2 runs carry the iq2 prefix.

| Measurement | Contents |
|---|---|
| [Decode](decode/README.md) | Python, C++, prose and Java generation in tokens/s. |
| [Prefill](prefill/README.md) | Prompt processing speed in tokens/s. |
| [Retrieval](retrieval/README.md) | File paths, synthetic inventory and source questions. |
| [Quality](quality/README.md) | Six exams with shared questions and one score file per version. |
| [Consistency](consistency/README.md) | Six greedy completions per version with and without drafting, capped at 96 tokens. |
| [Token agreement](token-agreement/README.md) | Top prediction compared with the same-quantization baseline. |
| [Perplexity](perplexity/README.md) | WikiText-2 target logits. |
| [KL divergence](kl-divergence/README.md) | KL divergence in nats from the baseline distribution to the tested distribution. |
| [Real world](real-world/README.md) | Nine historical Goose tasks. |

## Earlier runs and verification

- [38i vs 38f-fastpp on four Python tasks](iq3-38i/README.md) pools LRU, merge intervals, topological sort and JSONL answers. The README uses only LRU for Python.
- [38k-next](iq3-38k-next/results.md) uses a separate workload with different C++ and prose prompts.
- [Historical comparisons](history.md) include the [384-token 38f-fastpp runs](decode/38f-fastpp.csv).
- [Original reports, replay scripts and diagnostics](archive/README.md)

Raw logs, private source snapshots, cache files, keys, reasoning traces and reference logits are excluded.
