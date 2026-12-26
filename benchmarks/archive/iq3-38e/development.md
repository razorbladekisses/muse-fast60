# 38e development results

These are exploratory measurements from real prompts on one RTX 3060 at 170 W. The [main comparison](README.md) uses the final profile. Each trial ran on its own. The rates below pool the tokens generated after the first token over total decode time and include reasoning.

## Which changes helped on short requests?

Each row uses the same four prompts at seed 42 and stops after 384 output tokens per prompt. The first six rows change one component at a time from a compact 38d configuration in an instrumented build. All rows have counters enabled. The early tree limited the number of paths once, at the first position. Joint verification used a shared race fraction of 0.99.

| Configuration | Prose tok/s | Code tok/s | Prose tokens/step | Code tokens/step |
|---|---:|---:|---:|---:|
| Compact draft, counters only | 45.19 | 78.16 | 2.55 | 4.70 |
| Higher draft precision | 45.73 | 76.98 | 2.60 | 4.59 |
| Sampling-aware shortlist | 45.23 | 78.30 | 2.55 | 4.70 |
| Adaptive branch allocation | 45.05 | 78.61 | 2.54 | 4.59 |
| Suffix proposals | 45.54 | 77.83 | 2.57 | 4.67 |
| Joint verification | 44.10 | 76.21 | 2.50 | 4.61 |
| All six | 45.88 | 76.17 | 2.59 | 4.40 |
| All except joint verification, force 15 proposals | 37.20 | 63.60 | 2.91 | 5.25 |
| All six, score 64 candidates per parent | 45.87 | 74.92 | 2.63 | 4.40 |

Forcing the wider tree increased tokens per step and cost more time per token. The shorter trials include the initial reasoning period, so their coding rates differ from rates for complete answers. The [36 individual requests](ablation.csv) include build hashes, generation limits, draft settings and output hashes. The last row required a separate build to expose the 64-by-64 transition scores.

## Initial complete answers

The [first paired run](initial-chat.csv) used three seeds per task with the initial tree policy. [First-run counters](initial-diagnostics.csv) describe only this version. These rows precede tuning and are separate from the final comparison.

| Workload | 38d tok/s | Initial 38e tok/s | 38d tokens/step | Initial 38e tokens/step |
|---|---:|---:|---:|---:|
| Two stories | 45.60 | 44.21 | 2.63 | 2.58 |
| LRU and topological sort | 96.46 | 93.04 | 6.52 | 6.19 |

The independent algorithm checks passed on five of six 38d answers and six of six initial 38e answers. A 38d sort failed when it had to infer the vertex list. Both profiles sometimes supplied incorrect tests even when the algorithm passed the independent checks.

## Final candidate selection

The revised tree can reopen sibling paths when a strong continuation becomes ambiguous. The shared fraction is 0.999 and the depth multiplier is 1.10. Each [512-token trial](tuning.csv) used the same four prompts and seeds 42 and 43. All three settings used the rebuilt server.

| Configuration | Prose tok/s | Code tok/s | Prose slots accepted | Code slots accepted |
|---|---:|---:|---:|---:|
| 38d | 43.90 | 78.27 | 21.72% | 45.21% |
| 38e, one shortlist per position | 44.18 | 76.51 | 22.08% | 45.16% |
| 38e, separate shortlist per parent | 43.53 | 77.77 | 22.00% | 47.39% |

The separate shortlist recovered eight accepted tokens with candidate indices beyond the first 16. It increased code acceptance and slowed prose. The default uses a single shortlist per position. Small differences can reflect variation between generated continuations or GPU clocks.

To repeat the two final variants use the [benchmark harness](bench.py) with `38e probe --limit 512 --seeds 42 43` and add `--option POOL=1` on the second run. Use `38d probe --limit 512 --seeds 42 43` for the reference. Supply the model directory and a fresh output directory each time. [probes.py](probes.py) accepts `--out tuning.csv` and one `label=directory` argument per run. Historical build hashes distinguish earlier implementations from the current patch.
