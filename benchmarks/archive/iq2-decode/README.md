# IQ2 decode measurements

## Python at 262,144 tokens

[Requests](python-262k.csv) · [Prompts](prompts.json) · [Setup](../iq2-38c/replay.md#select-the-model-and-cache)

| Python task | 38c tok/s | 38b tok/s | 38c tokens | 38b tokens |
|---|---:|---:|---:|---:|
| Streaming CSV validator | 90.33 | 42.85 | 6,348 | 6,121 |
| LRU with expiration | 105.20 | 44.36 | 6,293 | 5,673 |
| Topological sort with cycle detection | 94.67 | 42.65 | 3,512 | 2,782 |
| **Pooled** | **96.62** | **43.38** | **16,153** | **14,576** |

38c with adaptive refresh decoded **2.23×** as many tokens per second as 38b in question mode. Both used the same IQ2_XS model, compact DFlash2 draft and RTX 3060 12 GB at 170 W. The profiles ran sequentially, 38c first. Draft limits were 15 and 7, respectively.

Each request reused 262,016 inventory tokens and processed a 128-token tail. The [paired benchmark](../iq2-38c/paired.py) substituted `python2`, `python0` and `python1` for the standalone LRU prompt, in that order. Input hashes matched between builds. All six answers ended naturally with temperature 0, seed 42, reasoning off and a 32,768-token limit. Generated code was not executed.

Pooled throughput excludes prompt processing and the first output token of each answer. Each task ran once per build. The [standalone LRU test](../iq2-38c/adaptive/README.md#decode-speed) uses a different prompt.

## Empty cache and prefill

| File | Contents |
|---|---|
| [empty-cache.csv](empty-cache.csv) | Seven direct responses each for IQ2 Base and Standard, stock and patched, plus 22a |
| [38b.csv](38b.csv) | 38a, 38b and 38b-sparse direct responses, plus prefill for both 38b variants |
| [short.json](../iq2-38c/results/short.json) | Original 38c direct responses and three prefill lengths |
| [prefill.csv](prefill.csv) | 22a and 38a prefill at 16,384 and 42,165 tokens |
| [requests.csv](requests.csv) | Earlier reasoning-enabled runs with separate output limits |

[Short test method](38b.md) · [Recalculate the 38b comparison](check_38b.py)

Python pools three requests. Prose uses the median of three stories capped at 1,024 tokens. LRU uses one request. Base Python allowed 2,048 tokens and the other Python runs allowed 32,768. Capped and boundary stops are included in these speed measurements. Each row records its actual limit.
