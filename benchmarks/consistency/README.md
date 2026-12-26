# Consistency

Six greedy completions per version with and without drafting, capped at 96 tokens. Prompt numbers start at 1 in prompts.json. See the [metric definitions](../archive/speculative/README.md).

[Benchmark index](../README.md)

[prompts.json](prompts.json)

| Version | Rows |
|---|---:|
| [38f-fastpp](38f-fastpp.csv) | 6 |
| [base-dflash2](base-dflash2.csv) | 6 |
| [iq2-1m-22a](iq2-1m-22a.csv) | 6 |
| [iq2-1m-38a](iq2-1m-38a.csv) | 6 |
| [iq2-1m-38b](iq2-1m-38b.csv) | 6 |
| [iq2-1m-38c](iq2-1m-38c.csv) | 6 |
| [iq2-standard-patched](iq2-standard-patched.csv) | 6 |

## 38d vs 38e

These runs compare the two profiles directly. All six greedy completions and the direct LRU answer matched token for token. See the [original comparison](../archive/iq3-38e/README.md).

| Version | Rows |
|---|---:|
| [38e](38e.csv) | 7 |
| [38d](38d.csv) | 7 |
