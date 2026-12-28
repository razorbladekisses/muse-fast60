# Windows setup

Use an x64 Visual Studio Developer PowerShell with MSVC, Git, Python 3.11 or newer, CMake, Ninja and CUDA Toolkit 13.2 on PATH. The default build targets SM 86 and assumes AVX2, F16C and FMA. AVX-VNNI is disabled for portability.

## Build the runtime

Extract the [pinned upstream archive](https://codeload.github.com/ggml-org/llama.cpp/tar.gz/88405c1af) into a directory outside this repository. For **IQ3 38f-fastpp**, apply the shared patch and then the 38g overlay to the same clean tree.
```powershell
$tree = (Resolve-Path -LiteralPath (Read-Host 'Path to extracted llama.cpp source') -ErrorAction Stop).Path
python src/apply.py iq2 $tree
python src/38g/apply.py $tree
.\build\build-38g.cmd $tree
```
For IQ2 and IQ3 38d, 38e or 38f, apply only the `iq2` patch and run `.\build\build.cmd iq2 $tree`. For legacy UD-IQ3 Standard, use `python src/apply.py iq3 $tree` and `.\build\build.cmd iq3 $tree` on a separate clean tree. To reverse the overlay first run `python src/38g/apply.py $tree --reverse`. The patches overlap. The verifier checks the affected files for each patch, so start with the specified upstream revision even if another revision passes. To undo an unchanged patch use `python src/apply.py iq2 $tree --reverse`.

## Prepare the draft

Place your target and original DFlash2 GGUF in a model directory. Use [Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/blob/main/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf) for 38f-fastpp, 38d, 38e and 38f, Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf for IQ2 or Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf for IQ3 Standard. No vision projector is needed. Use the DLL from your own build and run Python without optimization flags.
```powershell
$models = (Resolve-Path -LiteralPath (Read-Host 'Path to Muse model directory') -ErrorAction Stop).Path
$env:MUSE_GGML_BASE = (Resolve-Path .\build-38g\bin\ggml-base.dll).Path
$original = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'
$prepared = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M-conv-Q8_0.gguf'
$compact = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-mixed-IQ2_S.gguf'
python src/convert.py prepare $original $prepared
python src/convert.py compact $prepared $compact
```
For the older shared build, substitute `build-iq2` in the DLL path. IQ3 38f-fastpp, IQ2 1M, IQ3 38d and IQ3 38f use the same compact draft. If you already prepared it for 38c, reuse it. For IQ3 Standard use build-iq3 in the DLL path and stop after prepare. The converter checks input and output hashes and requires fresh output names. If a hash differs, check the file revision and DLL build. The launcher also searches an Experimental subdirectory.

### Build the 38e draft

[38e](benchmarks/archive/iq3-38e/README.md) uses both existing drafts as sources. The converter restores the convolution projections, attention query and output projections, and the final feed-forward down projection. It copies the other tensors from the compact draft. It checks both source hashes and verifies each tensor against its source. Keep both inputs.

```powershell
$selective = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-mixed-38e.gguf'
python src/iq3/prepare_38e.py $compact $prepared $selective
```

The default output is 1,329,515,808 bytes. Use a filesystem that supports hard links. If your source drafts are under `Experimental`, point the two input variables at their actual paths. The optional attention-only preset produces a different hash and is for experiments.

## Start the server

The default profile uses `build-38g/bin/llama-server.exe`. IQ3 38d, 38e, 38f and all IQ2 profiles use `build-iq2/bin/llama-server.exe` and its matching DLLs. IQ3 Standard uses `build-iq3/bin/llama-server.exe`. To switch profiles, stop the server and restart it with the new profile name. Rebuild the shared runtime if your DLLs lack the features required by the selected profile.

| Family | Profile argument | Context | Draft |
|---|---|---:|---|
| IQ3 | `38f-fastpp` (default GSQ-RCO) | 1,048,576 | Compact |
| IQ3 | `38f` (experimental GSQ-RCO) | 1,048,576 | Compact |
| IQ3 | `38e` (experimental GSQ-RCO) | 1,048,576 | Selective precision |
| IQ3 | `38d` (experimental GSQ-RCO) | 1,048,576 | Compact |
| IQ2 | `38c`, `38b`, `38b-sparse`, `38a` | 1,048,576 | Compact |
| IQ2 | `standard` | 8,192 | Prepared |
| IQ3 | `standard` | 32,768 | Prepared |

Existing commands using `1m-38c`, `1m-38b`, `1m-38b-sparse` and `1m` still work. The plain `1m` argument selects 38a. See the [profile choices](benchmarks/history.md#iq2-profiles) and [retrieval tradeoffs](benchmarks/archive/iq2-38c/adaptive/README.md).
```powershell
$key = Join-Path $HOME 'muse-local.key'
if (-not (Test-Path -LiteralPath $key)) {
    python -c "import secrets,sys; open(sys.argv[1],'x').write(secrets.token_hex(32))" $key
}
python src/run.py --models $models --devices 0 --dry-run --verify --verify-runtime
python src/run.py --models $models --devices 0 --key-file $key
```
For 38d use the following commands with the same key and a single RTX 3060. Use a separate slot directory if you save prompts. Saved IQ2 states depend on the IQ2 weights and cannot be reused with GSQ.
```powershell
python src/run.py iq3 38d --models $models --devices 0 --dry-run --verify --verify-runtime
python src/run.py iq3 38d --models $models --devices 0 --key-file $key
```
Append `--gsq-control` to run the GSQ target and compact draft with the original 38c settings. To check the new headers and compare the CUDA projections with their individual kernels on a free SM86 device, use `python tests/38d/check.py $tree --gpu`. Omit `--gpu` for host checks only.

For 38e, use a separate directory for saved slots. The [verified inventory snapshots](benchmarks/archive/iq3-38e/README.md) are a specific exception for the measured 38d and 38e builds.

```powershell
python src/run.py iq3 38e --models $models --devices 0 --dry-run --verify --verify-runtime
python src/run.py iq3 38e --models $models --devices 0 --key-file $key
```

Run `python tests/38e/check.py $tree` for the CPU tests of shortlist selection, suffix queries, tree packing and block probabilities. With the GPU free, `python tests/38e/switch.py --models $models --out "$env:TEMP/muse-switch-$([guid]::NewGuid())"` checks a sequence of sampled, greedy and grammar-constrained requests on one server. See the [benchmark instructions](benchmarks/archive/iq3-38e/README.md) for timing and quality tests.

For Standard on both GPUs, use `python src/run.py iq2 standard --models $models --devices 0,1 --key-file $key`. Substitute `iq3` for the IQ3 build.

### IQ3 38f

Use the same two GGUF files as 38d. The first command verifies both files and the shared runtime without loading a model. The second starts the server.

```powershell
python src/run.py iq3 38f --models $models --devices 0 --dry-run --verify --verify-runtime
python src/run.py iq3 38f --models $models --devices 0 --key-file $key
```

The launcher enables `MUSE_38F_GSQ=1` only for this profile. It uses the existing GGUF files and packed layouts. The [38f CUDA checks](tests/38f/README.md) cover all 313 large target projections and all 52 FFN gate/up pairs at 2–16, 64 and 128 tokens on the 12 GB RTX 3060. The launcher's 128-token microbatches use the specialized prefill path. Single-token generation and other batch widths retain the existing dispatch.

The wide IQ1_M kernels require the tested 28-SM configuration, cuBLAS 13.3.0 and a 4 MiB workspace. The paired kernels require adjacent gate and up operations with the same input and compatible weight layouts. When a guard fails, the runtime falls back to the compatible projection paths.

Run `python tests/38f/check.py $tree` in the developer shell to check the inventory and launcher. Add `--gpu --pinned` on the tested 3060 for untimed synthetic graph checks against both the local and archived 38d outputs. Use a separate slot directory until saved-state compatibility has been verified for this build.

For a diagnostic run, append `--gsq-audit` to the server command and capture its log. Inspect the log with `python tests/38f/coverage.py --log <log-file>`. To isolate a format, use a new launch with a comma-separated exclusion list such as `--gsq-exclude IQ1_M,Q2_K`. The excluded types use their 38d paths. Leave logging off for speed measurements.

## Long-cache experiments

Use the current IQ2 patch, the compact draft and a single RTX 3060. Rebuild after updating the patch. Keep `llama.dll`, `ggml-cuda.dll`, `llama-common.dll` and `llama-server-impl.dll` from the same build. For compatibility, `1m --long-cache all` still selects the original sparse configuration.

Use `--server` to select another compatible executable explicitly. During a dry run, `--verify-runtime` checks that the executable exists and checks DLL feature markers for long-cache modes. Use `--verify` to hash both GGUF files.

**38c, 38d, 38e and 38f enable adaptive refresh by default.** On long text requests they give priority to pages containing a distinctive phrase from the question. When the generated text starts copying a record with several possible continuations, the server can read the full global history for one verification batch. The [38c paired tests](benchmarks/archive/iq2-38c/adaptive/README.md) use 262,144 real input tokens.

Stop the current server before trying another setting. Append `--adaptive-refresh off` to disable targeted refresh. Use `--adaptive-refresh pages` for page priority alone or `--adaptive-refresh checks` for extra full reads alone. All four settings retain the periodic refresh schedule.
```powershell
python src/run.py iq2 1m-38b --models $models --devices 0 --key-file $key
# For a separate experiment, stop the first server before running the next command.
python src/run.py iq2 1m --long-cache fast --models $models --devices 0 --key-file $key
```
Choose `recall` instead of `fast` to test the query matcher. Keep enough room for the reply after the input. The normal chat launcher keeps the previous 96-token reasoning budget. For a long extraction task on `/v1/chat/completions`, a request can set `reasoning_budget_tokens` to 1,024 and `max_tokens` to 2,048. The first setting applies to templates with reasoning tags. The second covers all generated tokens. The published retrieval tests instead use raw `/completion` and report their total limits separately.

| Mode | Behavior |
|---|---|
| `fast` | Q4_0 global cache, recent rows in VRAM, asynchronous transfers and sparse attention during prefill and decode |
| **38b-sparse** | Q4_0 global KV, 8,192 recent rows in VRAM, asynchronous transfers, sparse attention and a CPU split over the first 256 rows |
| `recall` | Extends 38b-sparse and reserves up to 16 of its existing 24 shared pages for rare words or phrases from the recent query during decode. Tested on the harder 262K input. |
| `full` | Sparse prefill and full global attention on verification batches of up to eight rows, with Q4_0, recent rows in VRAM and asynchronous transfers |
| **38b** (`question`) | As in full, with full attention beginning up to 128 tokens before the prompt ends. The server processes those uncached tail tokens in chunks of eight or fewer. Answer batches of 9–64 rows can use the sparse prefill budget. See the [CUDA trace](benchmarks/archive/iq2-38c/attention/README.md). |
| **38c** | 38b document and question settings, with attention scores collected over the final 64 uncached prompt positions. Reads full global history at the start of the answer, periodically and at selected copy boundaries. Otherwise it selects 24,576 or 32,768 rows per global layer, prioritizing likely source pages. Eligible greedy DFlash2 verification can use 3, 7 or 15 proposals. |
| `dense` | Full global attention throughout, with Q4_0, recent rows in VRAM and asynchronous transfers |
| `q4`, `recent`, `async`, `hybrid`, `sparse` | Enable each individual experiment for measurement |

Q4_0 reduces the mapped global cache to 3.66 GiB. All modes keep the sliding-window and draft caches at Q8_0. Both Q4_0 and sparse attention can change answers. The host CPU split requires Windows x64 with AVX2, F16C and FMA. The long-attention kernels target SM 86. The server logs active paths once the global cache grows beyond 65,536 rows. A full cache can leave little VRAM for another application. For measurements and limitations, see the [long-input results](benchmarks/archive/iq2-38a-long/README.md).

The 38b, 38c, 38d, 38e and 38f question paths work with single-sequence text completions. Cached rows remain intact inside the 128-token window. A longer question can begin under sparse attention. For 38c, 38d, 38e and 38f, save the document before the question so each new question can score the pages. Restores invalidate the previous question's page scores. The standard 1M setting or the `q4` option reads every global row throughout.
