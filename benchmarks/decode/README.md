# Decode

The [README comparison](../iq3-38i/readme-matched/results.md) uses [four prompts](38f-fastpp-prompts.json) at each depth. Python and C++ implement an LRU cache, prose explains transformer inference and Java implements an EmployeeDTO class. Context 0 starts with an empty slot.

Full responses ran to the end of sequence with reasoning off. Rates divide generated tokens after the first by decode seconds, excluding prompt processing and cache restoration. The 38i rows pool [two runs](../iq3-38i/readme-matched/measurements.csv) per task. The older 38f-fastpp series stops at 384 tokens.

[Benchmark index](../README.md)

[Capped](capped/README.md) · [Chat](chat/README.md) · [Coding](coding/README.md) · [Copy](copy/README.md) · [Java](java/README.md) · [Open long](open-long/README.md) · [Sampled long](sampled-long/README.md) · [Short](short/README.md) · [Suites](suites/README.md) · [Validation](validation/README.md)

| Version | Rows |
|---|---:|
| [38i full, two runs pooled](../iq3-38i/readme-matched/rounds.csv) | 16 |
| [38f-fastpp full, one run](38f-fastpp-full.csv) | 16 |
| [38f-fastpp capped at 384 tokens](38f-fastpp.csv) | 12 |
| [38c-fastpp](38c-fastpp.csv) | 1 |
| [38f](38f.csv) | 7 |
| [iq2-1m-22a](iq2-1m-22a.csv) | 7 |
| [iq2-1m-38a](iq2-1m-38a.csv) | 7 |
| [iq2-1m-38b](iq2-1m-38b.csv) | 10 |
| [iq2-1m-38b-sparse](iq2-1m-38b-sparse.csv) | 7 |
| [iq2-1m-38c](iq2-1m-38c.csv) | 10 |
| [iq2-base-patched](iq2-base-patched.csv) | 7 |
| [iq2-base-stock](iq2-base-stock.csv) | 7 |
| [iq2-standard-patched](iq2-standard-patched.csv) | 7 |
| [iq2-standard-stock](iq2-standard-stock.csv) | 7 |
