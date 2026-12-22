# IQ2 38c result files

The first table covers the original 38c schedule. For current results, see [adaptive refresh](../adaptive/README.md) and [Python at 262K](../../iq2-decode/README.md#python-at-262144-tokens).

| Purpose | Records |
|---|---|
| Original side-by-side comparison | [Per-task table](comparison.csv) · [38b](38b.json) · [38c](38c.json) |
| Empty cache | [Short decode and prefill](short.json) |
| Input checks | [Restart consistency](snapshots.json) · [Cold prefill](cold.json) |
| Output checks | [Inventory answers](visible-lines.json) · [C++ audit](code-audit.json) · [LRU checks](lru-check.json) |
| Repeatability | [Same-build control](same-build.json) · [Repeat runs](repeats.json) |
| Diagnostics | [Draft counters](drafts.json) · [Initial 48 tokens](initial48.json) · [Staging](staging.json) · [Development settings](experiments.json) |
| Separate model | [Portability probe](portable.json) |

## Adaptive refresh and attention

| Purpose | Records |
|---|---|
| Current 38c | [Summary](../adaptive/results/summary.json) · [Per-question comparison](../adaptive/results/paired.csv) · [Runs](../adaptive/results/runs.json) |
| Verification | [Sessions](../adaptive/results/sessions.json) · [Cross-check](../adaptive/results/crosscheck.json) |
| Four traced misses | [Trace report](../attention/README.md) · [Table](../attention/results/attention.csv) · [Viewer](../attention/results/compare.html) · [Summary](../attention/results/summary.json) |
| Trace inputs | [Per-head data](../attention/results/heads.npz) · [Rounds](../attention/results/rounds.txt) |

[Original report](../README.md) · [Replay instructions](../replay.md) · [Benchmark index](../../README.md)
