# Glimmer Turbo on a 12 GB RTX 3060

The [Glimmer Turbo source](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/README.md) and [Windows port](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/c6a4635c55c3b981f1419ac73d422016af918a19/README.md) target a different runtime and weight layout. [Upstream pins](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/versions.env) include llama.cpp `e922afc6`. This project patches `88405c1af` and runs IQ2_XS, a compact DFlash2 draft and Q4_0 global KV in mapped RAM. Both GPU memory use and host transfers matter. All timings below come from the local RTX 3060.

## What we tested

| Idea | Status here | Evidence and limits |
|---|---|---|
| DFlash2 tree speculation | Already present, extended in 38c | The 8-row verifier can switch to 16 rows on predictable long greedy inputs. A 4-row probe checks low acceptance. See the [local trials](results/experiments.json). The larger Turbo trees and its sampling algorithm were not ported. |
| Constant-time draft history checks | An optional index was implemented and tested | `MUSE_LC_DIRECT_HISTORY` borrows a stable prompt and builds a four-token suffix index once per request. Repeated matches still require comparisons. The measured cost did not improve, so the option is off. The [Windows change](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/c6a4635c55c3b981f1419ac73d422016af918a19/patches/glimmer-v030-longctx.patch#L65) uses different history checks. |
| Mask-free attention | Open | 38c still uses masks. Tree branches, causal positions, selected pages and the question scorer depend on valid row masks. Contiguous, single-slot prefill is the first case to consider. |
| Grouped KV reuse | Active | Mapped-cache kernels group query heads and verification positions. 38c also scores the question using the keys already being transferred for attention. The [staging comparison](results/staging.json) isolates that additional change. |
| CUDA graph reuse | Partial | Draft capture and grouped paths already exist. Dynamic host staging, page selection, allocations and event dependencies restrict general replay across verifier shapes. |
| W8 attention dispatch | Different local kernel | Here, 8 verifier positions and an 8-column MMA tile are independent of Turbo's `smallops_attn` launch schedule. The [W8 discussion](https://github.com/NevermindNilas/glimmer-turbo/issues/1) applies to the upstream code. |
| Windows mmap release | Partial | Existing code can copy small CPU tensors and release unused weight mappings. Live host tensors can retain a mapping. No dedicated working-set result was measured. Mapped global KV has its own lifetime. |
| W16 prefill | Open | A separate upstream prefill specialization. 38c uses its existing K/V staging, Q4_0 global storage and 64-token microbatches. |
| Single-plane Q8 queries | Open | This changes query precision. The local Q4_0 and Q8_0 settings control keys and values. Query quantization would need separate quality tests. |

## Local comparisons

All tests below used the same real 262,016-token prefix with a 128-token tail. The [per-request measurements](results/experiments.json) include output hashes and library revisions. The two pairs of tree results used different experimental builds. Within each pair, the prompts match. Only the first pair used a fixed 512-token cap.

| Verifier experiment | Prose tok/s | LRU tok/s | End condition |
|---|---:|---:|---|
| Linear, 7 proposals | 30.25 | 73.12 | 512 tokens |
| Fixed tree, 15 proposals | 33.50 | 84.63 | 512 tokens |
| Adaptive, up to 7 | 35.74 | 90.51 | Both completed |
| Adaptive, up to 15 | 35.41 | 100.99 | Both completed |

Larger trees helped code more than prose. The early adaptive prototype and the final build differ. A different branch order can also change which sparse rows batches share. Use the [release comparison](README.md) to compare complete outputs. No claim of identical greedy tokens or sampling distributions follows from these throughput tests.

The history trial alternated off, on, on, off with fixed depth and a 512-token cap. Mean prose changed from 37.00 to 36.80 tok/s and LRU from 81.10 to 80.61. All four outputs matched within each task. This rules out a large benefit in those requests. It gives no worst-case bound on index lookup.

At 262,144 rows, two 128-wide Q4_0 heads use 144 bytes for keys plus 144 for values per token and global layer. Reading 13 layers once amounts to 936 MiB. A 24,576-row selection amounts to 87.75 MiB before VRAM hits, masks and repeated reads. These are storage calculations. Hardware traffic was not measured. See the [earlier bandwidth and kernel notes](../iq2-38a-long/research.md).

The highest-value transferable change in this test was sharing staged keys between attention and question scoring. In a traced A/B run the median cost of six 128-token tails fell from 2.885 to 2.512 seconds. All 14 output token hashes and all 26 captured page selections matched. The comparison checks the scorer implementation with the same attention rule. Sparse generation can still omit relevant history.

## Implementation map

After applying the [IQ2 patch](../../../src/iq2/muse.patch), see `tools/server/muse-draft.h`, `tools/server/server-context.cpp`, `common/draft-prefix-index.h` and `common/speculative.cpp` for scheduling and drafting. Under `ggml/src/ggml-cuda`, see `dense-attention-policy.h`, `dense-evidence.cuh`, `muse-cache-direct.cuh`, `muse-observe.cuh`, `muse-select.cuh` and `dense-portable.cuh` for attention, scoring and compaction. The two GPU paths share request state and page scores. The resident path uses the model's normal flash attention kernel after compacting its inputs.
