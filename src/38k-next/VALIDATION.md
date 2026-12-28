# IQ3 38k-next

This is an isolated overlay for [38k](../38k/VALIDATION.md). It targets Muse Glimmer 1.5 GSQ-RCO IQ3_XXS, the mixed IQ2_S DFlash2 draft and one SM86 GPU. The launcher inherits 38k’s text-only 1,048,576-token window and sampler defaults. The parent launcher and its build remain available.

## Build and check

Use an x64 Visual Studio developer prompt with CMake, Ninja, Python and CUDA. The conditional graph path needs CUDA 13. Set `PARENT` to the installed 38k source and `SOURCE_TREE` to a separate clean copy of that tree. Run from the repository root.

```bat
python -B src\38k-next\apply.py "%SOURCE_TREE%"
call build\build-38k-next.cmd "%SOURCE_TREE%"
python -B tests\38k-next\test-overlay.py --source "%SOURCE_TREE%" --parent "%PARENT%"
python -B tests\38k-next\check.py --source "%SOURCE_TREE%" --checked --cuda --runtime --long-kv --parent-build build-38k
```

On a busy Windows machine, add `--wait-for-memory 600 --fail-fast` to the last command to wait up to ten minutes for 2 GiB of available system commit before a fixture starts. The guard does not change GPU limits or test sizes.

The installer checks the affected regions before writing. Use `--verify` on an installed tree or `--reverse` to remove this overlay. The installer test applies and reverses it on temporary copies and exercises rollback on an injected failure. The other checks use generated data, including 1M-row attention buffers. They cover kernel arithmetic, dispatch, graph replay and fallback, sampling, cache state and launcher settings. A 1M-row fixture does not measure retrieval, model quality, VRAM fit or throughput with a populated prompt.

## Inspect the configuration

```bat
python -B src\38k-next\run.py --list
python -B src\38k-next\run.py --models "%MODELS%" --dry-run --verify-runtime --verify-models
python -B src\38k-next\run.py --models "%MODELS%" --dry-run --only none
python -B src\38k-next\run.py --models "%MODELS%" --dry-run --greedy --validate --disable 23,29
python -B src\38k-next\run.py --models "%MODELS%" --dry-run --greedy --device-rounds
```

`--dry-run` prints the command without starting a server. `--verify-runtime` checks the executable and library interfaces. `--verify-models` checks the target and mixed draft GGUF headers, dimensions, tensor types and byte ranges. The number of repack candidates describes the file layout. Actual GPU dispatch depends on the running process. A live launch requires `--key-file` pointing to a nonempty local key file. The server binds to loopback. `--validate` enables diagnostic checks and can change which eligible paths are exercised.

Use a comma-separated list of names or IDs with `--only` or `--disable`. `--only none` selects the 38k control on the new binary. Automatic mode requests 34 features. IDs 31 and 33 need explicit selection. A switch permits a path when its input shape, memory, graph and sampler requirements hold. Mutually exclusive paths cannot all run on one token. For example, selector tables placed on the GPU do not need the host-backed row cache.

## Switches and execution paths

| ID | Switch | Work performed and limits |
|---:|---|---|
| 1 | repack | Reorders eligible Q2_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS and IQ4_XS projection blocks on upload. Preserves logical bytes and GGUF files. |
| 2 | lookup | Uses vectorized signed codebook lookups for IQ2_XS and IQ2_XXS. |
| 3 | tune | Chooses SM86 projection variants using compiled resource usage, occupancy and wave counts. Optional live tuning learns from completed eager projections. |
| 4 | head | Fuses IQ4_XS output projection, scaling, softcap and candidate reduction on eligible eager greedy verification. |
| 5 | persistent | Keeps the compatible target graph executable for successive eight-row verification stages. |
| 6 | graphs | Replays resident attention at widths 8 and 16. Mapped attention keeps its live cache and event handling. |
| 7 | fusion | Combines residual normalization, sigmoid projection and packed FFN activation where consumer and alias checks permit. |
| 8 | prefill | Dispatches 256/512-row Tensor Core paths. Early 512-row appends require resident global and sliding-window KV and enough workspace. |
| 9 | scratch | Reuses a stream-ordered attention workspace. Eligible direct Q4 KV calls use FP32 accumulation to avoid drift on uniform inputs. |
| 10 | schedule | Uses format-specific staging and launch geometry when the compiled register and shared-memory budgets allow it. |
| 11 | selector | The launcher places both selector tables on CUDA0 if the selected physical GPU has sufficient free memory. `--selector cpu` keeps their backing on the host. |
| 12 | selector-cache | Caches 4,096 exact rows per host-backed selector table on CUDA. Disable 12 as well to force the ordinary host path. |
| 13 | depth | Chooses the proposal width before launching DFlash2. |
| 14 | round-cost | Learns committed tokens per elapsed round, including draft time. |
| 15 | gating | Tests combinations of candidate pooling, forks, recycling and second proposals with bounded exploration. |
| 16 | sample-tree | Evaluates supported sampled trees on CUDA with the target sampler’s filters and random draws. Unsupported chains use ordinary verification. |
| 17 | tree | Fuses DFlash2 candidate scoring and tree construction. |
| 18 | overlap | Prepares the verification batch while draft work is queued. |
| 19 | copy | Proposes local copy spans for the target to verify. Keeps longer native n-gram matches. |
| 20 | sampler | Applies eligible penalties, top-k, top-p, min-p and temperature on the GPU. Grammar, forced reasoning transitions and unsupported sampler orders fall back. |
| 21 | question | Widens eligible full-attention question observations to 32 query rows. |
| 22 | prefetch | Predicts upcoming historical pages from recent selections and transfers them without evicting active demand pages. |
| 23 | reuse | Reuses one protected page selection when the query and history pass stability tests. This can change the evidence read. |
| 24 | topk | Uses bounded selection for eligible page rankings. |
| 25 | keys | Shares reranked K blocks with attention when the selected page and layout match. |
| 26 | compact | Compacts resident and mapped page indices before split attention. |
| 27 | vram | Sizes caches against free VRAM. At migration, part of the resident prefix becomes a recent-row ring. Returning to short context restores the prefix from RAM. |
| 28 | refresh-overlap | Pipelines full-attention transfer and compute with three stage buffers and a completion event per slot. |
| 29 | refresh-cost | Uses complete dense and sparse round costs to schedule refreshes. Evidence changes can force refresh. Timing changes may affect retrieval. |
| 30 | slots | Supports immutable shared prefix storage and incremental Windows slot files. Writing the new format requires a separate option. |
| 31 | calibration | Collects activation importance and converts draft FFN projections to weighted IQ2_XS in a separate GGUF. |
| 32 | packed-iq3 | Streams compressed IQ3_XXS tiles into the Tensor Core projection path with the existing GGUF. |
| 33 | rotated-int8 | Applies a blockwise rotation before INT8 prefill. Rounding changes are expected. |
| 34 | pipeline | Queues a possible next draft in isolated scratch. A request, position, token sequence and shape match is required before consumption. Lookahead launches and hits are excluded from the ordinary draft strategy timing history. |
| 35 | multi-layer | Combines FFN post-normalization and residuals with the next layer’s attention normalization and query packing. A separate kernel commits accepted KV rows across layers. |
| 36 | device-loop | CUDA decides whether to run each remaining eight-row stage. With `--device-rounds` it can propose a different eight-token continuation from the same request. |

IDs 5 and 36 support 16-, 32- or 64-row linear proposals with a compatible greedy sampler, a resident 52-layer graph and positions through 32,768. Different verification widths can alter floating-point rounding. IDs 16 and 20 handle sampled paths.

`--device-rounds` requires both IDs and is included in `--only all`. When the first seven predictions agree and the eighth has a unique different winner, CUDA can use that winner and the preceding three tokens to find another continuation in the last 512 committed tokens. All eight raw embeddings must be available in a 256-row, 6.5 MiB request-local cache. Only the ordinary text embedding transfer is eligible. Missing rows, special tokens, incompatible graphs and ambiguous logits disable replacement. The server checks the request and source positions, verifies the candidates against the target logits and commits only accepted rows. The full and sliding-window caches must both match the original IDs before either bank is relabeled. Speculative reservations protect the existing sliding window until rollback is possible. The server still handles rollback, stopping and each new DFlash2 launch. The GPU can choose another history proposal only within the reserved group of up to 64 rows.

In this mode CUDA can return the unique greedy winner for each row and retain the original scores on the device. The optional buffer takes 12.33 to 49.33 MiB depending on the width. It requires at least 128 MiB of additional free VRAM at allocation and is released when the context exceeds 32,768 tokens. Ties, suppressed winners, nonfinite scores and requests for raw logits use the original scores. Memory pressure keeps the conventional transfer path. `--validate` also checks selected GPU winners against the restored rows.

`--live-tune` enables timing on feature 3 outside CUDA graph capture. It uses one pair of events per worker, never repeats an operation and checks only completed events. It retains at most 128 shape and format combinations with five valid samples per candidate. A replacement has to beat the initial median by both 5% and 2 microseconds. Captured graphs keep the resource-based choice. `--only all` includes live tuning.

## Optional artifacts

Incremental saving requires `--slot-save-path` and `--incremental-slots`. Use a new filename for the first save. Version 5 snapshots depend on the sibling `.muse-shared-kv` directory and the original model files. Keep the directory with the slots. A shared anchor can serve several snapshots. Automatic removal of anchors is disabled. A compatible target can survive a draft identity mismatch, in which case the old draft state is discarded. Use legacy files for the 38k control. New guarded version 4 writes omit the unbound draft state.

For a calibrated draft, use `--draft-calibration-output` with a fresh file when collecting representative draft activations. Use the original `dflash-Muse-Glimmer-1.5-30B-Q4_K_M-conv-Q8_0.gguf` as the conversion source. The existing mixed IQ2_S file is for inference. Collection requires at least 512 valid rows per FFN projection and aims for 4,096. Convert from a compatible higher-precision assistant file into a new output file.

```bat
python -B src\38k-next\calibrate_draft.py --ggml-base build-38k-next\bin\ggml-base.dll --imatrix "%IMPORTANCE%" "%DRAFT_SOURCE%" "%NEW_DRAFT%"
```

Use `--calibrated-draft` to select that artifact. The launcher validates its structure and enables tensor checks. `--rotated-int8` separately enables ID 33. `--only all` explicitly requests both and requires a calibration source or output option. No model conversion is part of the build or correctness suite.
