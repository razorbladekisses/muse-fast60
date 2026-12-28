# IQ3 38l validation

38l is an isolated overlay for [38k-next](../38k-next/VALIDATION.md). The target is a desktop RTX 3060 12 GB plus an RTX 3050 8 GB. Both use SM86. Text and DFlash2 stay on CUDA0. The secondary can compute parts of the target projections, attend to cached historical pages, and run the Muse vision encoder and projector.

## Build

Start from a separate copy of the prepared 38k-next source. Keep the original for comparison. From the repository root in an x64 Visual Studio developer prompt with Python, Ninja, CMake and CUDA 13.2, set `PARENT` to the original and `SOURCE_TREE` to the copy. Apply the overlay only once.

```bat
python -B src\38l\apply.py "%SOURCE_TREE%"
call build\build-38l.cmd "%SOURCE_TREE%"
python -B tests\38l\check.py --source "%SOURCE_TREE%" --parent "%PARENT%" --cuda
```

The build verifies the overlay before compiling. The local server goes to `build-38l\bin\llama-server.exe`. Use `apply.py "%SOURCE_TREE%" --verify` to check the installed changes or `--reverse` to restore 38k-next in the copy.

## Test the physical pair

After both cards are installed, check their order with `nvidia-smi -L`. Use the 3060 first, then the 3050. This example assumes indices 0 and 1. Full NVIDIA UUIDs also work.

```bat
python -B tests\38l\check.py --source "%SOURCE_TREE%" --pair 0,1
```

This command validates device identities and capacities before it runs synthetic projection, KV and vision graphs on the physical pair. It fails if the second card is missing or incompatible. The separate `--cuda` suite hides other cards, runs the two projection branches on the 3060 and exercises ggml virtual CUDA1 for KV and vision. Neither command loads a large model or measures throughput.

## Inspect and launch

Set `MODELS` to the Muse model folder, `KEY_FILE` to a nonempty local API key file and `MMPROJ` to a matching Muse vision projector GGUF. The first command inspects the text configuration, installed target and draft headers, and runtime markers without loading a model. Omit `--devices` only for a dry run using logical adapter names.

```bat
python -B src\run.py iq3 38l --models "%MODELS%" --dry-run --verify-runtime --verify-models
python -B src\run.py iq3 38l --models "%MODELS%" --devices 0,1 --key-file "%KEY_FILE%" --mmproj "%MMPROJ%" --validate
```

Omit `--mmproj` for text only. Supplying it selects `--mmproj-device CUDA1` and checks the device for every vision graph operation. Image embeddings return through the normal host handoff. `--image-max-tokens` can limit each image. Unsupported operators or an incompatible projector fail explicitly. The inherited server can restrict speculative paths on media prompts.

`--validate` also runs unsplit projections on CUDA0, checks numerical error and synchronizes each split. Remove it for normal inference. The log shows the first live FFN and attention split, any initial mirror fallback, historical KV use and actual execution of the vision graph. A successful dry run alone cannot establish VRAM fit.

## Projection and cache controls

Use `--only-38l all` for all eight switches, `--only-38l none` for the parent configuration, or a comma-separated subset. Vision is independent. The inherited `--only` and `--disable` switches select 38k-next features. Split projections cannot share a parent conditional device-round capture.

| Switch | Default | Live behavior |
|---|---|---|
| `tp` | On | Split gate and up by intermediate channels, apply SwiGLU on each device, split down by matching columns and sum the partial outputs. |
| `attn` | Off | Split eligible query, attention gate and output projections by output rows, then concatenate them. |
| `quant` | Off | Send 256 activations in a 260-byte Q8 packet and fuse unpacking with the FFN sum. This changes numerical precision. Raw transfers use FP32. |
| `persist` | Off | Reuse up to 32 CUDA blocks for successive transfer tiles within one launch. Workers exit after each transfer and never spin waiting for another device. |
| `overlap` | On | Overlap the CUDA0 branch with transfers and CUDA1 compute using pinned buffers and cross-device events. No direct peer-access requirement. |
| `graphs` | On | Capture and replay each compute branch on a dedicated stream with stable VMM scratch. Keep transfer dependencies outside capture. |
| `kv` | On | Mirror a bounded range of Q4 history. For eligible compact 8- and 16-row verification, CUDA1 attends to selected pages in that range and CUDA0 merges FP32 partial softmax states. Mapped RAM remains authoritative. |
| `balance` | On | Adjust the split by 256 channels at a time from completed branch timings, separately by projection width and batch size. |

The nominal secondary share is 38% (`--38l-share`). The default FFN split is 12,288 and 7,680 channels. The adaptive range is bounded by six percentage points on either side, available memory and block alignment. The launcher uses exact GGUF block sizes to reduce the mirror ceiling before dropping entire layers. It tags only target layers, keeping identically named draft weights out of the split.

| Secondary allocation | Text | With vision |
|---|---:|---:|
| `--38l-tp-mib` | 4,352 MiB | 3,072 MiB |
| `--38l-kv-mib` | 1,024 MiB | 512 MiB |

The projection budget covers mirrored weights. The launcher separately reserves space for the projector and workspace. The first use stages each eligible suffix through pinned host memory. CUDA0 keeps complete canonical weights for fallback, so 38l does not free their original VRAM. Parent packing is bypassed for the tagged projections. Graphs containing eligible splits use branch captures in place of the parent outer capture. The first fill, steady-state speed, quality with Q8 transport and real image memory use all need measurements on the physical pair.
