# Muse benchmark results

[Performance and quality tables](../README.md#iq2-performance-toks)

## Real inputs

| Measurement | Report and data |
|---|---|
| Empty-cache decode and prefill | [IQ2 profiles](iq2-decode/README.md#empty-cache-and-prefill) · [38b methodology](iq2-decode/38b.md) |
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
python -B benchmarks/check_results.py
python -B benchmarks/iq2-decode/check_38b.py
python -B benchmarks/iq2-38a-long/tests/check_results.py
python -B benchmarks/iq2-38c/tests/check_results.py
```
