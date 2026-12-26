# muse-fast60

On a single **RTX 3060 12 GB**, **IQ3 38f-fastpp** runs Muse-Glimmer-1.5-30B GSQ-RCO with a **1,048,576-token context window** at peaks of up to 190 tok/. The default profile combines GSQ-RCO IQ3_XXS weights, a compact DFlash2 draft, wide prefill and adaptive sparse attention. It keeps the first 65,536 tokens of the attention cache on the GPU and uses system RAM for longer histories. At **516,096 context**, 38f-fastpp generated **78.56 tok/s in Python**, **50.83 tok/s in C++** and **46.81 tok/s in prose**. It also retrieved **3/3 file paths**. At **1,040,384 context**, it prefilled at **226.13 tok/s**, generated Python at **44.24 tok/s**, and retrieved **2/3 file paths**.

[Installation](INSTALL.md) · [Benchmark data](benchmarks/README.md) · [Previous profiles and results](benchmarks/history.md)

https://github.com/user-attachments/assets/b8f75b77-ab70-4d1c-a65e-1ee418720df0

```powershell
python src/run.py --models $models --key-file $key
```

## Profiles

| Profile | Context | GPUs | Draft | Global attention |
|---|---:|---|---|---|
| [**38f-fastpp**](src/38g/VALIDATION.md#38f-fastpp) · GSQ-RCO (default) | 1M | RTX 3060 | Compact | Wide prefill and adaptive sparse attention with a 65,536-row GPU prefix |
| [**38f**](INSTALL.md#iq3-38f) · GSQ-RCO | 1M | RTX 3060 | Compact | Adaptive sparse with a 65,536-row GPU prefix |
| [**38e**](benchmarks/archive/iq3-38e/README.md) · GSQ-RCO | 1M | RTX 3060 | Selective precision | Adaptive sparse with a 65,536-row GPU prefix |
| **38d** · GSQ-RCO | 1M | RTX 3060 | Compact | Adaptive sparse with a 65,536-row GPU prefix |
| **Standard** | 32K | RTX 3060 + GTX 1650 SUPER | Prepared | Full |

## 38f-fastpp (default)

- **Model and CUDA kernels.** GSQ-RCO IQ3_XXS weights keep all 52 Muse layers on the RTX 3060. Custom CUDA kernels combine feed-forward operations that share the same input.
- **1M context.** Most layers only need recent tokens. The 13 global attention layers keep their full history in system RAM and cache the beginning, recent text and selected passages on the GPU.
- **FastPP.** Processing up to 256 prompt tokens together lets the GPU reuse model weights across more tokens. Beyond 262K, the runtime switches to smaller batches.
- **Adaptive sparse attention.** Muse prioritizes passages relevant to the question and can reread the full history when several answers look plausible. It can still miss details.
- **Speculative decoding.** N-gram matching reuses repeated text, while a compact DFlash2 model predicts new text. Muse verifies several tokens together and adjusts draft length based on how many it accepts.

### Performance

| Context | Prefill | Python | C++ | Prose | Retrieval |
|---|---:|---:|---:|---:|---:|
| 0 | 541.30 | 97.37 | 64.42 | 47.01 | — |
| 262K | 333.22 | 88.35 | 61.66 | 39.08 | 3/3 |
| 512K  | 270.12 | 78.56 | 50.83 | 46.81 | 3/3 |
| 1M  | 226.13 | 44.24 | 47.58 | 42.98 | 2/3 |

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

### Benchmark platform

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 12 GB (170w) + GTX 1650 SUPER 4 GB |
| CPU | Intel Core i5-14400F |
| Memory | 48 GB DDR4-3200 |
| Software | Windows 10 Pro x64, CUDA Toolkit 13.2, llama.cpp 88405c1af |
| [UEFI GPU unlock](https://github.com/mirabarukaso/nv_unlock_win) | ON |
