# Muse benchmark results

[38f-fastpp performance](../../README.md#performance) · [Historical profiles and results](../history.md) · [IQ2 quality](../history.md#quality) · [Goose cases](../history.md#real-world-results)

## Real inputs

| Measurement | Report and data |
|---|---|
| GSQ-RCO IQ3_XXS | [38f-fastpp vs 38f and 38c-fastpp](iq3-38f-fastpp/requests.csv) · [File-path retrieval](iq3-38f-fastpp/retrieval.csv) |
| GSQ-RCO IQ3_XXS | [38e vs 38d, draft acceptance and quality](iq3-38e/README.md) |
| GSQ-RCO IQ3_XXS | [38d validation and same-weight control](iq3-38d/README.md) |
| Empty-cache decode and prefill | [IQ2 profiles](iq2-decode/README.md#empty-cache-and-prefill) · [38b methodology](iq2-decode/38b.md) |
| IQ2 Java DTO | [Request](iq2-decode/java-dto-request.json) / [Results](iq2-decode/java-dto.csv) |
| 262K decode | [Three Python tasks](iq2-decode/README.md#python-at-262144-tokens) · [Standalone LRU and writing](iq2-38c/adaptive/README.md#decode-speed) |
| Quality and retrieval | [Exam results](iq2-1m/README.md) · [Adaptive 38c](iq2-38c/adaptive/README.md#retrieval) |
| Speculative decoding | [Token agreement and acceptance](speculative/README.md) |
| Release comparisons | [Original 38c and 38b](iq2-38c/README.md) · [38c data index](iq2-38c/results/README.md) · [38a and 22a](iq2-38a/README.md) |
| Longer documents | [38b-sparse at 512K and 1M](iq2-38a-long/README.md#real-prompts) |

The 1M setting specifies capacity. The longest 38c input was 262,144 tokens. [Simulated widths](iq2-38a-long/README.md#simulated-cache-width) cover prefill diagnostics only.

## Baselines and historical data

| Profile | Scope |
|---|---|
| [IQ2 Standard](iq2-standard/README.md) · [IQ2 Base](iq2-base/README.md) | Stock and patched controls, prefill and quality |
| [IQ3 Standard](iq3-standard/README.md) · [IQ3 Base](iq3-base/README.md) | Stock and patched controls, including a partial prefill attempt |
| [IQ2 Fast](iq2-fast/README.md) | Historical preset, separate from Standard |
| [Earlier runs](results.csv) | Independent experiments with different layouts, sampling and output budgets |

## Diagnostics and verification

[Attention traces](iq2-38c/attention/README.md) · [Glimmer Turbo review](iq2-38c/turbo-review.md) · [Replay instructions](iq2-38c/replay.md)

Run these offline checks from the repository root. They read saved results without loading a model.

```powershell
python -B benchmarks/archive/iq2-decode/check_38b.py
python -B benchmarks/archive/iq2-38a-long/tests/check_results.py
python -B benchmarks/archive/iq2-38c/tests/check_results.py
```
