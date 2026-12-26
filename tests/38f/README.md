# 38f CUDA coverage and correctness

The [GSQ-RCO IQ3_XXS inventory](projections.csv) contains six large matrices in each of 52 layers and the output head. Each layer contributes attention query, gate and output plus feed-forward gate, up and down. The inventory covers **26,331,348,992 coefficients**. It excludes embeddings, the smaller key and value projections, convolution, normalization, KV cache operations and the draft model.

On the 12 GB RTX 3060 the synthetic graphs exercised every projection and fused every FFN gate/up pair at each supported width. The fixtures use names, formats and shapes from the GGUF header with synthetic weights and activations. They check which kernels ran and compare FP32 output bytes with 38d. Throughput, generated answers and coverage on real requests require a model run.

| Phase | Tokens per batch | Direct projections per width | Fused gate/up pairs per width | Output vs 38d |
|---|---|---:|---:|---|
| Verification | Every width from 2 to 16 | 313/313 | 52/52 | Byte-exact |
| Prefill | 64 and 128 | 313/313 | 52/52 | Byte-exact |

| Weight formats | Matrices | Verification path at 2–16 tokens |
|---|---:|---|
| IQ3_S, IQ3_XXS, IQ2_S | 174 | Packed integer Tensor Core kernels with separate activation ordering for IQ3_XXS. |
| Q2_K, Q2_0 | 31 | Direct integer Tensor Core kernels. Q2_K retains the reference partial sums and scale rounding. |
| IQ2_XS, IQ2_XXS, IQ1_S | 52 | Decode codebook entries once and redistribute values within a warp for both activation panels. |
| Q3_K, IQ4_XS | 39 | Dense tiles for the smallest batches. The few-row path starts at 3 tokens for Q3_K and 6 for IQ4_XS, including the 202,048-row output head. |
| Q4_K | 4 | Packed attention weights with shared loads across neighboring groups. |
| IQ1_M | 13 | Integer dot products through 8 tokens. At 9–16 tokens, decode directly into FP16 Tensor Core fragments on the tested configuration. |

The direct wide IQ1_M path avoids a 253.5 MiB FP16 weight buffer for a 6,656 × 19,968 projection. The reduction partitions reproduce the observed cuBLAS 13.3.0 FP16 order on the 28-SM 3060 with a 4 MiB workspace. The compatibility path uses cuBLAS when these guards fail. The auditor records this as a fallback. Actual peak VRAM changes remain unmeasured.

## Prefill and paired FFN

At 64 and 128 tokens the packed IQ3, IQ2_S and Q4_K kernels share decoded fragments across warps. The remaining integer formats reuse each fragment across multiple eight-token panels. IQ1_M uses FP16 fragments. For the 4,096-row IQ1_M projection, the kernel splits the 416 K16 steps into three segments at width 64 and five at 128. The 19,968-row projection accumulates them in order without a split.

All 52 FFN pairs use one activation preparation launch and one combined gate/up projection launch. The two projections retain separate outputs for SwiGLU. In 26 layers both weights use packed IQ formats. The other 26 layers include ordinary GGUF blocks. When the projections need different layouts, the packer reads the input once and writes both layouts. Matching layouts share a single buffer.

Fusion requires compatible, adjacent gate and up nodes in the same layer with a shared input and separate outputs. The profile uses a 128-token microbatch. Single tokens and other widths outside the table retain their previous paths. A short final batch can therefore use different kernels.

## Reproduce the checks

Use the developer shell and shared runtime from [Windows setup](../../INSTALL.md#build-the-runtime). From the repository root, set `$tree` to the patched source tree and `$models` to the GGUF directory.

```powershell
python tests/38f/coverage.py --gguf (Join-Path $models 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf')
python tests/38f/check.py $tree --gpu --pinned
```

The first command reads only metadata. The second compiles temporary test programs, checks the guard conditions, exercises the CUDA kernels and compares synthetic GGML graphs byte for byte with 38d. The optional `--pinned` flag also checks independent [archived reference hashes](reference.json). Omit both flags for host checks only. No server or model is started.

| Check | Result on the 12 GB RTX 3060 |
|---|---|
| Standalone projections | 59 format, shape and role combinations at 17 widths. All 885 verification and 118 prefill results matched 38d. |
| Layer graphs and output head | 4,695 verification and 626 prefill projections dispatched directly. All 884 gate/up pairs across the 17 widths ran fused. Graph outputs matched 38d. |
| Raw FFN outputs | All 28 ordered format combinations at widths 2, 3, 5, 8, 9, 16, 64 and 128 with the up node first. Both outputs matched before SwiGLU. |
| Reused graph inputs | IQ1_M and Q3_K returned zeros for a zero input and reproduced their original results when the input was restored at widths 8, 16 and 128. |
| Exclusions and boundaries | 16 excluded and 12 enabled projection requests. Widths 1, 17, 63, 65, 127 and 129 stayed outside the specialized paths. All outputs matched 38d. |
| Explicit precision | FP32 at widths 9 and 64, BF16 at 16 and 128. IQ1_M honored the requested accumulator via cuBLAS. Q3_K stayed on its direct path. Both outputs matched 38d. |

Each layer graph uses its own synthetic input. The attention branch uses a synthetic value tensor. The feed-forward branch includes SwiGLU. The graphs do not pass hidden state between layers. The reference file records the SHA-256 of each suite's concatenated FP32 outputs in fixture order. Dispatch counts are per projection, so one fused pair contributes two records. The tests discard raw tensors after comparison. Allow about 2 GiB of temporary space for the largest pair of output files.

## Check a future server run

Add `--gsq-audit` to an IQ3 38f launch and capture the server log from startup. This logs the projection name, format, dimensions, batch width and selected path once per unique dispatch. Graph replay does not increment a counter. Keep diagnostics off when measuring speed.

```powershell
python tests/38f/coverage.py --log .\38f.log
```

Use `--require-all` to fail if any of the 313 names never used a direct kernel or any requested name and width lacked a recorded direct dispatch. Real requests can use fewer output rows, so inspect the requested widths. To isolate a regression, restart with `--gsq-exclude IQ1_M,Q2_K` or another comma-separated set of formats. Excluding either member of a fused pair can return both members to the existing paired path.
