# Muse IQ2 decode on the RTX 3060

22a versus 38a · 20 December 2026 · Single request · Text only

Both 1M and the retired 262K RAM configuration ran the target and five draft blocks on the RTX 3060. The CPU handled token and selector lookups, sampling and server work.

## Measured decode speed

Arrows show 22a → 38a with the same prompts and window. Rates include reasoning. The single-token baseline disables drafting.

| Window and test | Generation | Writing | Change | Python | Change | Matched outputs |
|---|---|---:|---:|---:|---:|---:|
| 262K short | DFlash2 | 53.61 → 55.23 | +3.0% | 81.11 → 83.20 | +2.6% | 5/5 |
| 1M short | DFlash2 | 53.21 → 55.05 | +3.5% | 80.34 → 83.24 | +3.6% | 5/5 |
| 262K varied | DFlash2 | 49.98 → 51.35 | +2.8% | 86.14 → 88.39 | +2.6% | 20/20 |
| 8K single | target only | 25.72 → 26.71 | +3.9% | 25.58 → 26.56 | +3.8% | 6/6 |

**Short** uses two sampled stories and two greedy Python prompts, 193–209 input tokens and 320 generated tokens each. **Varied** uses ten sampled stories, four greedy Python prompts, four short tasks and two warm-ups. **Single** uses one story and one Python prompt with 256 generated tokens each, repeated twice on the new build. Against the same binary with only the one-token optimizations disabled, the control ran at 26.00 and 25.82 tok/s. The initial eight-row changes and the new one-token kernels each contributed to the gain over 22a.

Writing used temperature 1, top-p 0.95, top-k 64, min-p 0 and seed 1234 for the standard pair. Python used greedy sampling. Each request allowed 96 reasoning tokens with prompt caching off. Rates exclude edit and copy tasks.

Pooled decode divides timed tokens after each first token by total decode seconds. Match counts include warm-ups and compare SHA-256 digests of reasoning and visible output.

### Why the rates changed

The varied 262K comparison generated exactly the same text with identical draft counts. The model spent less time on each group. The time per group is estimated from elapsed decode time divided by timed tokens minus accepted proposals.

| Task | Requests | Accepted / proposed | Time per group | Median first visible answer |
|---|---:|---:|---:|---:|
| Writing | 10 | 2,231 / 10,153 | 50.36 → 49.01 ms | 1.63 → 1.59 s |
| Python | 4 | 1,178 / 2,463 | 50.24 → 48.96 ms | 1.73 → 1.68 s |

The standard single-token projection now computes only the required output column and preserves the original summation order. The paired feed-forward kernels reuse one quantized activation across the gate and up projections. Two more fusions handle attention gating and residual normalization. The verifier captures CUDA graphs sooner and moves accepted cache rows on the GPU stream. The mixed IQ2 and IQ3 kernels run on the existing IQ2_XS model, which stores different tensors at different precisions.

### Window capacity

The table measures short prompts at each configured capacity. Free memory is the lowest observed sample, which can overstate what the driver can allocate.

| Profile | Capacity | Short microbatch | Writing prefill tok/s | Python prefill tok/s | Minimum free VRAM |
|---|---:|---:|---:|---:|---:|
| 262K RAM (retired) | 262,144 | 64 | 521.2 | 529.1 | 375 MiB |
| `1m` | 1,048,576 | 64 | 521.2 | 522.0 | 397 MiB |

The 39 sliding layers and the draft keep their caches in VRAM. The 13 global layers reserve mapped Q8_0 RAM, about 1.73 GiB at 262K or 6.91 GiB at 1M. The new code keeps global attention in VRAM while its padded width fits 4,096 rows at 262K or 2,048 at 1M. When it grows past that point, the cache moves to RAM. Shrinking the active history can bring it back. The move preserves the quantized bytes. Active history in RAM costs PCIe bandwidth, so expect slower generation as real history grows.

At 1M the short microbatch stays at 64. Once history approaches 262,016 positions, the normal single-output prefill uses tiles of at most 32. A full-width 32-row half-precision mask takes 64 MiB and its transfer buffer takes 32 MiB. The final 1M GPU compute buffer reservation dropped from 155.91 to 104.14 MiB, allowing compact candidate transfers and a 2,048-row device cache. Very long prompt ingestion can take longer with the smaller tiles.

## Checks and limits

- All 11 CPU tests, the host packing test and 13 applicable GPU tests passed. The tests requiring a Turing GPU and two GPUs were skipped. The GPU suite covers single-token matrix results, paired projections, attention, cache operations, graph dispatch and normalization.
- The final 262K profile passed 34 short answer checks plus two warm-ups with a 192-token reasoning budget. All 36 streams matched an earlier 262K validation run. These synthetic checks cover a limited set of tasks.
- A separate short test reused 1,024 cached tokens, then revised the prompt. All five streams matched the 22a control. With cache reuse the writing / Python rates were 53.9 / 82.6 on the earlier 262K profile, 56.4 / 85.4 on the new 262K profile and 56.5 / 85.4 at 1M. These rates are separate from the uncached tests.
- Forcing the device cache boundary down to 256 rows exercised 14 migrations across both profiles. Each comparison covered all 26 key and value tensors. A second 512-row boundary check used the final build.
- A separate test library exposed masked global attention widths of 262,144 and 1,048,576 positions to the full model, with only 21 and 64 input tokens. All four requests returned the expected sequence. This verifies allocation and execution. It does not measure speed or retrieval with a million real tokens.
- All three installed profiles started with the correct context, rejected unauthenticated requests, generated with DFlash2, and reproduced the checked output. NVIDIA listed only the RTX 3060 for the inference process. The benchmark used the installed 38a build. The repository patch embeds the same CUDA dependencies for a standalone checkout.

Activity traces before the final one-token specialization measured roughly 38 ms of RTX 3060 activity per 39 ms without speculation, and 47 ms per 50 ms with DFlash2. The 1650 recorded no inference work. These are activity times. NVIDIA driver permissions prevented direct DRAM and stall measurements. No driver settings or clocks were changed.

The target's CUDA model allocation is 10,411.56 MiB. At the local streaming test's 340.75 GB/s, reading that many bytes once per token corresponds to roughly 31 tok/s before other costs. This is an estimate of what a dense single-pass method could deliver. Speculation verifies several candidates per pass. A sustained 50 or 80 tok/s without a draft would need a substantial reduction in work or bytes transferred per output token.

Experiments held out of the release included a wider verification tree, modified draft precision, shortened vocabulary scoring, a persistent vocabulary kernel and several alternative lookup or launch configurations. They lost throughput, changed the tested output or showed no repeatable benefit. Several trial memory layouts reached the CUDA allocation limit. The final profiles passed their own startup and request checks.

[Request records](requests.csv) label 22a as `old` and 38a as `new`. They include repeated prompts, identifiers, timings and digests. Exact replay requires the original prompts.

[Installation](../../../INSTALL.md) · [Current profiles](../../../src/iq2/profiles.json)
