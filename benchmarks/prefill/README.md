# Prefill

38i and 38f-fastpp process 4,096 new llama.cpp source tokens at each depth. The first row starts with an empty slot. Longer runs restore a saved prefix before timing the new tokens. Rates exclude the original fill and the restore. See the `prefill` rows in the [per-run comparison](../iq3-38i/readme-matched/comparison.csv).

[Benchmark index](../README.md)

[Progress](progress/README.md)

| Version | Rows |
|---|---:|
| [38i, pooled prefill](../iq3-38i/readme-matched/summary.csv) | 4 |
| [38f-fastpp](38f-fastpp.csv) | 4 |
| [38c-fastpp](38c-fastpp.csv) | 2 |
| [38d](38d.csv) | 4 |
| [38f](38f.csv) | 4 |
| [gsq-control](gsq-control.csv) | 3 |
| [iq2-1m-22a](iq2-1m-22a.csv) | 2 |
| [iq2-1m-38a](iq2-1m-38a.csv) | 2 |
| [iq2-1m-38b](iq2-1m-38b.csv) | 3 |
| [iq2-1m-38b-sparse](iq2-1m-38b-sparse.csv) | 3 |
| [iq2-1m-38c](iq2-1m-38c.csv) | 3 |
| [iq2-base-patched](iq2-base-patched.csv) | 2 |
| [iq2-base-stock](iq2-base-stock.csv) | 2 |
| [iq2-fast-patched](iq2-fast-patched.csv) | 3 |
| [iq2-fast-stock](iq2-fast-stock.csv) | 3 |
| [iq2-standard-patched](iq2-standard-patched.csv) | 2 |
| [iq2-standard-stock](iq2-standard-stock.csv) | 2 |
| [iq3-base-patched](iq3-base-patched.csv) | 2 |
| [iq3-base-stock](iq3-base-stock.csv) | 2 |
| [iq3-standard-patched](iq3-standard-patched.csv) | 1 |
| [iq3-standard-stock](iq3-standard-stock.csv) | 1 |
