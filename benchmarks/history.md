# Historical profiles and benchmark comparisons

On a single **RTX 3060 12 GB**, IQ2 38c with DFlash2 achieved a median of **51.28 tok/s writing**, **96.50 tok/s Python** pooled across three tasks and **126.72 tok/s on LRU** with an empty 1M window. With **262,144 real input tokens**, [38c with adaptive refresh](archive/iq2-38c/adaptive/README.md) completed the Python LRU task at **99.37 tok/s** and writing at **35.47 tok/s**. On 20 new inventory questions, it recovered **28/28 fields**, up from 19/28 with adaptive refresh off. See [installation](../INSTALL.md) for build, conversion and launch commands.

https://github.com/user-attachments/assets/b09408c3-2f04-43de-8949-2a5aa1d7fde3

### IQ2 profiles

| Profile | Context | GPUs | Draft | Global attention |
|---|---:|---|---|---|
| **38c** | 1M | RTX 3060 | Compact | Adaptive sparse with targeted refresh |
| **38b** | 1M | RTX 3060 | Compact | Full question tail and verification batches up to 8 rows |
| **38b-sparse** | 1M | RTX 3060 | Compact | Sparse with CPU assistance |
| **38a** | 1M | RTX 3060 | Compact | Full with RAM-backed KV |
| **Standard** | 8K | RTX 3060 + GTX 1650 SUPER | Prepared | Full |

### IQ3 profiles

| Profile | Context | GPUs | Draft | Global attention |
|---|---:|---|---|---|
| [**38f-fastpp**](../src/38g/VALIDATION.md#38f-fastpp) · GSQ-RCO | 1M | RTX 3060 | Compact | Adaptive sparse with a 65,536-row GPU prefix |
| [**38f**](../INSTALL.md#iq3-38f) · GSQ-RCO | 1M | RTX 3060 | Compact | Adaptive sparse with a 65,536-row GPU prefix |
| [**38e**](archive/iq3-38e/README.md) · GSQ-RCO | 1M | RTX 3060 | Selective precision | Adaptive sparse with a 65,536-row GPU prefix |
| **38d** · GSQ-RCO | 1M | RTX 3060 | Compact | Adaptive sparse with a 65,536-row GPU prefix |
| **Standard** | 32K | RTX 3060 + GTX 1650 SUPER | Prepared | Full |

### Benchmark references

| Reference | Configuration |
|---|---|
| **22a** | Earlier IQ2 release with a 1M window |
| **Standard Stock** | Unmodified llama.cpp with speculative decoding |
| **Base Patched** | Patched runtime without drafting |
| **Base Stock** | Unmodified llama.cpp without drafting |

## Modifications

**38f** keeps 38d's GSQ-RCO weights, compact draft and sampling policy. In [synthetic CUDA checks](../tests/38f/README.md) on the RTX 3060, all **313 target projections** ran on specialized kernels and all **52 FFN gate/up pairs** ran fused. Outputs matched 38d byte for byte at verification widths of 2–16 tokens and prefill widths of 64 and 128 tokens.

**38e** adds a sampling-aware draft shortlist, adaptive branching, joint verification of alternative paths, and proposals from matching text in the request. Its [draft converter](../src/iq3/prepare_38e.py) restores 21 tensors to higher precision. Request-level counters distinguish missing candidates from branches removed before verification. [38e measurements and quality checks](archive/iq3-38e/README.md)

**38d** uses [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/main) with the shared 38c runtime. The input embedding stays in system RAM so all 52 transformer layers and five draft blocks fit on one RTX 3060. It keeps the first 65,536 global KV rows on the GPU and reuses that allocation after switching to RAM-backed attention. It adds CUDA kernels for mixed-precision FFN pairs, wider prompt batches and adaptive DFlash2 for sampled requests.

**38c** scores pages while reading the question. It gives priority to likely source pages and can read the full history for one batch when the model starts copying an ambiguous record. Periodic refreshes remain active. Use `--adaptive-refresh off` for the original behavior. The 1M allocation was tested with up to 262,144 actual input tokens. See the [paired comparison and limits](archive/iq2-38c/adaptive/README.md).

**38b** uses sparse attention for long documents. It reads all global rows for the final 128 uncached prompt positions and for verification batches of up to eight rows. [Wider batches can use sparse attention](archive/iq2-38c/attention/README.md). **38b-sparse** also selects pages during the answer and splits attention with the CPU. All three use Q4_0 global KV, recent rows in VRAM and asynchronous transfers. **38a** keeps Q8_0 global KV and full attention. The [older long-input tests](archive/iq2-38a-long/README.md) include real 512K and 1M measurements for 38b-sparse.

The dual-GPU profiles use llama.cpp 88405c1af and the Muse-Glimmer Q4_K_M DFlash2 draft. Apply each patch to a separate source tree. See [installation](../INSTALL.md) for build, conversion and launch commands.

1. **Draft quantization.** The [converter](../src/convert.py) prepares the draft with Q8_0 convolution weights. A second pass compresses selected tensors for IQ2 1m, reducing the draft from 1.78 GB to 1.19 GB. The target weights stay unchanged.
2. **Speculative decoding.** Most IQ2 DFlash2 profiles propose up to seven tokens. On eligible long greedy requests, 38c can probe three or fifteen proposals and adjust based on acceptance and measured cost. Grouped branches share attention work, and n-gram reuse accelerates edits that repeat input text.
3. **CUDA kernel optimization.** Specialized kernels accelerate quantized matrix operations during verification. The IQ2 build also packs the shared vocabulary projection in GPU memory and fuses SwiGLU operations.
4. **GPU placement.** IQ2 1m keeps all five draft blocks alongside the target on the RTX. The CPU handles selector lookups.
5. **Prefill optimization.** The IQ2 build adjusts prompt processing to the batch size and uses CUDA graphs to reduce launch overhead.

## IQ2 Performance (tok/s)

**≈** marks projections. **—** marks no available result (yet).

### Decode @ context (tok/s)

| Context (tokens) | Workload | 1M · 38c | 1M · 38b | 1M · 38a | 1M · 22a | Standard · Patched | Standard · Stock | Base · Patched | Base · Stock |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Python | **96.50** | 96.35 | 91.75 | 89.01 | 94.95 | 47.50 | 12.36 | 12.40 |
| 0 | LRU | **126.72** | 126.24 | 125.62 | 120.83 | 106.46 | 54.38 | 12.33 | 12.39 |
| 0 | Prose | **51.28** | 51.04 | 47.43 | 45.88 | 41.62 | 18.94 | 12.43 | 12.40 |
| 262k | Python | **96.62** | 43.38 | — | — | — | — | — | — |
| 262k | LRU | **99.37** | 44.72 | — | — | — | — | — | — |
| 262k | Prose | **35.47** | 19.98 | — | — | — | — | — | — |

### Prefill @ context (tok/s)

| Context (tokens) | 1M · 38c | 1M · 38b | 1M · 38a | 1M · 22a | Standard · Patched | Standard · Stock | Base · Patched | Base · Stock |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | **555.9** | 550.6 | 541.4 | 549.5 | 559.6 | 405.1 | 518.4 | 519.8 |
| 42,165 | **521.8** | 518.7 | 491.0 | 506.2 | 533.2 | 387.1 | 474.1 | 472.9 |
| 168,561 | **452.0** | 449.4 | ≈337 | ≈365 | ≈433 | ≈318 | ≈334 | ≈328 |
| 262,144 | 442.4 | **444.2** | 174.7 | — | — | — | — | — |

## IQ3 Performance (tok/s)

### GSQ-RCO IQ3_XXS on one RTX 3060

| [Prefill · 4,096 new tokens](archive/iq3-38f-fastpp/requests.csv) | Cached tokens | 38f-fastpp | 38f | 38c-fastpp |
|---|---:|---:|---:|---:|
| 4K | 0 | 541.30 | 423.14 | 547.91 |
| 262K | 253,952 | 333.22 | 282.55 | 337.45 |
| 512K | 516,096 | 270.12 | 251.41 | — |
| 1M | 1,040,384 | 226.13 | 217.32 | — |

| Decode · 384 tokens | Cached tokens | 38f-fastpp | 38f | 38c-fastpp |
|---|---:|---:|---:|---:|
| 262K · Python | 253,952 | 88.35 | 88.33 | 74.84 |
| 512K · Python | 516,096 | 78.56 | 77.73 | — |
| 512K · C++ | 516,096 | 50.83 | 50.05 | — |
| 512K · Prose | 516,096 | 46.81 | 46.32 | — |
| 1M · Python | 1,040,384 | 44.24 | 44.03 | — |
| 1M · C++ | 1,040,384 | 47.58 | 47.42 | — |
| 1M · Prose | 1,040,384 | 42.98 | 42.98 | — |

| [File-path retrieval](archive/iq3-38f-fastpp/retrieval.csv) | Cached tokens | 38f-fastpp | 38f | 38c-fastpp |
|---|---:|---:|---:|---:|
| 262K | 253,952 | 3/3 | 3/3 | 3/3 |
| 512K | 516,096 | 3/3 | 3/3 | — |
| 1M | 1,040,384 | 2/3 | 2/3 | — |

#### 38e and 38d

Both profiles allocate 1M positions. The sampled chat rows pool three complete answers per prompt, including reasoning. The direct LRU row uses one identical greedy answer. [Full comparison, quality checks and per-request data](archive/iq3-38e/README.md)

| Workload | 38e | 38d |
|---|---:|---:|
| LRU · direct | 125.00 | 124.88 |
| LRU · sampled chat | 101.36 | **108.61** |
| Topological sort · sampled chat | **90.93** | 89.72 |
| Both coding tasks · sampled chat | 94.11 | **95.82** |
| Both stories · sampled chat | 45.45 | 45.31 |
| HumanEval+ · 20 problems with high reasoning | 85.47 | 84.16 |
| Retrieval · 41 reasoning questions at 262,144 | 57.02 | 57.00 |
| LRU · sampled follow-up with reasoning at 262,144 | 85.82 | 85.91 |
| Lighthouse · sampled follow-up with reasoning at 262,144 | 33.27 | 35.64 |
| LRU · sampled direct follow-up at 262,144 | 89.67 | 88.76 |

38e recovered **64/70 fields** with **35/41 exact answers** on one 262K inventory. 38d recovered **62/70** with **33/41** exact. Both passed 5/6 independent checks on the complete coding answers and [20/20 on a small HumanEval+ sample](archive/iq3-38e/README.md#additional-python-tests). The higher-precision 38e draft adds 130 MiB and showed no consistent speed advantage on short chats.

All 12 sampled LRU follow-ups at 262K passed 10,000 operations each. Allowing reasoning produced six complete stories, all longer than requested. [Forcing the final answer](archive/iq3-38e/README.md#forcing-the-final-answer-channel) led to repetitive, unfinished stories in three of six attempts and inflated their throughput.

#### Earlier 38d comparison with the same target

Both columns use the same GSQ weights, compact draft and 1M allocation. The control applies the 38c settings to GSQ. Each measurement uses one real input. See [38d results and limitations](archive/iq3-38d/README.md).

| Workload | 38d | GSQ control |
|---|---:|---:|
| Prefill · 16,384 | 545.9 | 468.8 |
| Prefill · 73,600 | 481.9 | 413.6 |
| LRU · direct | 126.3 | 110.8 |
| LRU · direct at 73,728 | 101.1 | 99.1 |
| LRU · sampled chat | 118.0 | 105.7 |
| Topological sort · sampled chat | 95.1 (5/15 tests) | 89.6 (16/16 tests) |
| Lighthouse story · sampled chat | 48.4 | 47.9 |
| Train story · sampled chat | 47.6 | 47.6 |

At [262,144 real tokens](archive/iq3-38d/README.md#real-inventory-at-262144-tokens), GSQ 38d and IQ2 38c each recovered **62/70 fields** with **33/41 exact answers** on the same reasoning questions. They missed different questions. Cold prefill of 262,016 tokens ran at **401.19 tok/s** on 38d. The LRU follow-up ran at **93.06 tok/s** on 38d and **99.37 tok/s** on IQ2 38c.

### UD-IQ3_XXS

**≈** marks projections. **OOM** means out of VRAM.  **—** marks no available result.

| Profile | Standard | Standard | Base | Base |
| --- | ---: | ---: | ---: | ---: |
| **Build** | **Patched** | **Stock** | **Patched** | **Stock** |
| Decode Coding | **46.9** | 22.1 | 6.6 | 6.5 |
| Decode Prose | **31.3** | 18.7 | 6.8 | 6.6 |
| Prefill 16k | **602.6** | 254.5 | 449.4 | 448.8 |
| Prefill 42k | OOM | OOM | 411.4 | **412.6** |
| Prefill 262k | — | — | ≈291 | ≈296 |

## Quality

| Test | IQ2 1M · 38c | IQ2 1M · 38b | IQ2 1M · 38a | IQ2 1M · 22a | IQ2 standard · Patched | IQ2 base · Stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | **91.00%** | — | 85.00% | — | — | — |
| MMLU-Pro | 80.00% | — | **81.00%** | — | — | — |
| GSM8K | **99.00%** | — | 98.00% | — | — | — |
| MATH-500 | **100.00%** | — | — | — | — | — |
| IFEval | **88.00%** | — | — | — | — | — |
| HumanEval+ | **93.00%** | — | — | — | — | — |

### Token agreement and perplexity

| Test | IQ2 1M · 38c | IQ2 1M · 38b | IQ2 1M · 38a | IQ2 1M · 22a | IQ2 standard · Patched | IQ2 base · Stock |
|---|---:|---:|---:|---:|---:|---:|
| Top-1 agreement vs Stock | 98.76% | 98.76% | 98.76% | 98.76% | 98.76% | 100.00% |
| Perplexity (WikiText-2) | 6.4598 | 6.4598 | 6.4598 | 6.4598 | 6.4598 | 6.4623 |
| KL divergence vs Stock (nats/token) | 0.001040 | 0.001040 | 0.001040 | 0.001040 | 0.001040 | 0.000000 |

### Retrieval by context and difficulty

| Context | Difficulty | 1M · 38c | 1M · 38b | 1M · 38a | 1M · 22a | Standard · Patched | Base · Stock |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10K | Easy | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 42K | Easy | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 88K | Medium | 100.00% | 100.00% | 100.00% | — | — | — |
| 88K | Hard | 100.00% | 100.00% | — | — | — | — |
| 262K | Easy | 100.00% | 100.00% | 100.00% | — | — | — |
| 262K | Medium | 90.00% | 83.33% | 100.00% | — | — | — |
| 262K | Hard | 80.49% | 27.27% | — | — | — | — |

### Speculative decoding consistency

| Build | Same prefix | Accepted vs greedy | Same position | Outputs changed | Median first change | Draft acceptance |
|---|---:|---:|---:|---:|---:|---:|
| IQ2 1M · 38c | 98.44% | 99.50% (395/397) | 46.70% | 4/6 | 17 | 34.19% |
| IQ2 1M · 38b | 98.44% | 99.50% (395/397) | 46.70% | 4/6 | 17 | 34.19% |
| IQ2 1M · 38a | 98.51% | 99.47% (376/378) | 59.20% | 4/6 | 34.5 | 36.31% |
| IQ2 1M · 22a | 98.51% | 99.47% (376/378) | 59.20% | 4/6 | 34.5 | 36.31% |
| IQ2 standard · Patched | 98.51% | 99.46% (371/373) | 59.20% | 4/6 | 34.5 | 34.67% |

**Same position** compares token IDs in the two independent outputs, counting unmatched tails as differences. **Same prefix** checks each speculative output token against greedy decoding with the same preceding tokens. After a mismatch the reference restarts from the speculative prefix.

**Accepted vs greedy** measures verification agreement on accepted draft positions only. **Draft acceptance** divides accepted proposals by all proposals. The median uses one-based token positions from changed outputs only. Small numerical differences can change a greedy choice and the rest of a continuation. The [per-prompt results](archive/speculative/results.csv) measure consistency.

## Real world results

The following benchmarks are based off fixed issues in a real world high level codebase (futures & options app) from my professional work. Benchmarked at **high** with a 16,384-token reasoning budget per request using [Goose ](https://goose-docs.ai/)then verified by GPT-6.3 Astra xHigh.

|Case|Result|Context|Avg. prefill|Tool calls|Coding|Prose|
|:-|:-|:-|:-|:-|:-|:-|
|**Easy**|||||||
|Options weekly expiration|Pass|23,866|523.7|111.9|106.4|63.2|
|Mobile navigation|Pass|91,331|414.4|99.6|85.8|51.4|
|Portal deep links|Pass|53,119|486.7|101.5|79.5|57.8|
|**Medium**|||||||
|Calendar export|Pass|91,674|382.6|103.6|109.9|48.9|
|Test shutdown|Pass|122,387|348.0|91.4|92.8|53.5|
|Position freshness|Partial (2/3)|133,199|356.0|94.1|101.1|49.4|
|**Hard**|||||||
|Listener reconnect|Partial (2/4)|119,849|352.2|98.1|98.4|46.9|
|Concurrent sibling fills|Partial (2/3)|188,620|340.9|94.2|79.2|47.0|
|Late-fill flatten|Partial (2/3)|220,720|352.9|86.5|82.3|47.7|
|**Total / weighted avg.**|**55.6%**|**1,044,765**|**365.2**|**95.2**|**95.3**|**49.4**|

### Benchmark platform

| Component | Configuration |
|---|---|
| Model | Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS, UD-IQ3_XXS and UD-IQ2_XS |
| GPU | NVIDIA GeForce RTX 3060 12 GB (170w) + GTX 1650 SUPER 4 GB |
| CPU | Intel Core i5-14400F |
| Memory | 48 GB DDR4-3200 |
| Software | Windows 10 Pro x64, CUDA Toolkit 13.2, llama.cpp 88405c1af |
| [UEFI GPU unlock](https://github.com/mirabarukaso/nv_unlock_win) | ON |
