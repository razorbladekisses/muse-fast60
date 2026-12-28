# muse-fast60

On a single **RTX 3060 12 GB**, **IQ3 38f-fastpp** runs Muse-Glimmer-1.5-30B GSQ-RCO with a **1,048,576-token context window**, with reported peaks of up to 190 tok/s. The default profile combines GSQ-RCO IQ3_XXS weights, a compact DFlash2 draft, wide prefill and adaptive sparse attention. It keeps the first 65,536 tokens of the attention cache on the GPU and uses system RAM for longer histories.

With 516,096 tokens cached, 38f-fastpp generated **98.09 tok/s in Python**, **78.99 tok/s in C++** and **36.93 tok/s in prose**. It retrieved **3/3 file paths**. With 1,040,384 tokens cached, it processed the next 4,096 tokens at **226.13 tok/s**, generated Python at **65.16 tok/s** and retrieved **2/3 file paths**.

[Installation](INSTALL.md) · [Benchmark data](benchmarks/README.md) · [Previous profiles and results](benchmarks/history.md)

https://github.com/user-attachments/assets/b8f75b77-ab70-4d1c-a65e-1ee418720df0

```powershell
python src/run.py --models $models --key-file $key
```

## Profiles

| Profile | Context | GPUs | Draft | Global attention |
|---|---:|---|---|---|
| [**38i**](src/38i/VALIDATION.md#build-and-launch) · GSQ-RCO (experimental) | 1M | RTX 3060 | Compact | Wide prefill beyond 262K, adaptive sparse attention and a rolling GPU page cache |
| [**38f-fastpp**](src/38g/VALIDATION.md#38f-fastpp) · GSQ-RCO (default) | 1M | RTX 3060 | Compact | Wide prefill and adaptive sparse attention with a 65,536-row GPU prefix |
| [**38f**](INSTALL.md#iq3-38f) · GSQ-RCO | 1M | RTX 3060 | Compact | Adaptive sparse with a 65,536-row GPU prefix |
| [**38e**](benchmarks/archive/iq3-38e/README.md) · GSQ-RCO | 1M | RTX 3060 | Selective precision | Adaptive sparse with a 65,536-row GPU prefix |
| **38d** · GSQ-RCO | 1M | RTX 3060 | Compact | Adaptive sparse with a 65,536-row GPU prefix |
| **Standard** | 32K | RTX 3060 + GTX 1650 SUPER | Prepared | Full |

## 38i (experimental)

- **Model and CUDA kernels.** 38i uses the same GSQ-RCO IQ3_XXS weights and fused feed-forward kernels as 38f-fastpp. All 52 Muse layers run on the RTX 3060.
- **1M context.** The 13 global attention layers keep their full history in system RAM. The GPU holds the first 65,536 tokens, recent text and up to 60 frequently used pages per global layer.
- **FastPP.** 38i records the last visible position for each prompt token and builds attention masks only for selected pages. This lets it keep processing up to 256 tokens at a time beyond 262K.
- **Adaptive sparse attention.** Muse reuses relevant pages while testing new ones. When the question changes or attention shifts, it ranks the pages again. It can still miss details.
- **Speculative decoding.** N-gram matching reuses repeated text. On long prompts, 38i tests whether the compact DFlash2 draft makes better predictions when it gives less weight to text before the question. Muse verifies the predictions in batches.

### Performance

| Context | Prefill | Python | C++ | Prose | Java | Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 535.54 | 118.06 | 139.64 | 48.73 | 168.77 | 3/3 (inline excerpts) |
| 262K | 339.91 | 101.05 | 90.88 | 37.97 | 134.45 | 3/3 |
| 512K | 311.04 | 90.04 | 80.42 | 36.01 | 123.08 | 3/3 |
| 1M | 263.82 | 76.14 | 76.86 | 36.26 | 102.28 | 2/3 |

## 38f-fastpp (default)

- **Model and CUDA kernels.** GSQ-RCO IQ3_XXS weights keep all 52 Muse layers on the RTX 3060. Custom CUDA kernels combine feed-forward operations that share the same input.
- **1M context.** Most layers only need recent tokens. The 13 global attention layers keep their full history in system RAM and cache the beginning, recent text and selected passages on the GPU.
- **FastPP.** Processing up to 256 prompt tokens together lets the GPU reuse model weights across more tokens. Beyond 262K, the runtime switches to smaller batches.
- **Adaptive sparse attention.** Muse prioritizes passages relevant to the question and can reread the full history when several answers look plausible. It can still miss details.
- **Speculative decoding.** N-gram matching reuses repeated text, while a compact DFlash2 model predicts new text. Muse verifies several tokens together and adjusts draft length based on how many it accepts.

### Performance

| Context | Prefill | Python | C++ | Prose | Java | Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 541.30 | 117.55 | 128.78 | 48.39 | 165.09 | 3/3 (inline excerpts) |
| 262K | 333.22 | 91.86 | 87.63 | 35.09 | 130.78 | 3/3 |
| 512K | 270.12 | 98.09 | 78.99 | 36.93 | 118.18 | 3/3 |
| 1M | 226.13 | 65.16 | 76.38 | 34.92 | 98.12 | 2/3 |

### Quality

| Test | Base + DFlash2 | 38f-fastpp |
|---|---:|---:|
| GPQA Diamond | | 86% |
| MMLU-Pro | | 81% |
| GSM8K | | 98% |
| MATH-500 | | 99% |
| IFEval | | 88% |
| HumanEval+ | | 94% |
| Top-1 agreement vs Base + DFlash2 | 100.00% | 99.07% |
| Perplexity (WikiText-2) | 6.8400 | 6.8403 |
| KL divergence vs Base + DFlash2 (nats/token) | 0.000000 | 0.000740 |

### Speculative decoding consistency

| Metric | Base + DFlash2 | 38f-fastpp |
|---|---:|---:|
| Same prefix | 99.65% | 98.44% |
| Accepted vs greedy | 99.73% (363/364) | 99.01% (400/404) |
| Same position | 70.49% | 67.19% |
| Outputs changed | 2/6 | 4/6 |
| Median first change | 11 | 31.5 |
| Draft acceptance | 26.43% | 38.85% |

## Benchmark platform

| Component | Configuration |
|---|---|
| GPU for 38i and 38f-fastpp | NVIDIA GeForce RTX 3060 12 GB (170 W) |
| Additional GPU for Standard | NVIDIA GeForce GTX 1650 SUPER 4 GB |
| CPU | Intel Core i5-14400F |
| Memory | 48 GB DDR4-3200 |
| Software | Windows 10 Pro x64, CUDA Toolkit 13.2, llama.cpp 88405c1af |
| [UEFI GPU unlock](https://github.com/mirabarukaso/nv_unlock_win) | ON |
