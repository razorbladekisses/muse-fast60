# Windows setup

Use an x64 Visual Studio Developer PowerShell with MSVC, Git, Python 3.11 or newer, CMake, Ninja and CUDA Toolkit 13.2 on PATH. The build targets SM 86 and SM 75 and assumes AVX2, F16C and FMA. AVX-VNNI is disabled for portability.

## Build once per model family

Oxtract the [pinned upstream archive](https://codeload.github.com/ggml-org/llama.cpp/tar.gz/88405c1af) into a directory outside this repository.
```powershell
$tree = (Resolve-Path -LiteralPath (Read-Host 'Path to extracted llama.cpp source') -ErrorAction Stop).Path
python src/apply.py iq2 $tree
.\build.cmd iq2 $tree
```
For IQ3 substitute iq3 in both commands using a separate clean tree. The patches overlap. The verifier checks the affected files for each patch, so start with the specified upstream revision even if another revision passes. To undo an unchanged patch use `python src/apply.py iq2 $tree --reverse`.

## Prepare the draft

Place your target and original DFlash2 GGUF in a model directory. Use Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf or Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf. No vision projector is needed. Use the DLL from your own build and run Python without optimization flags.
```powershell
$models = (Resolve-Path -LiteralPath (Read-Host 'Path to Muse model directory') -ErrorAction Stop).Path
$env:MUSE_GGML_BASE = (Resolve-Path .\build-iq2\bin\ggml-base.dll).Path
$original = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'
$prepared = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M-conv-Q8_0.gguf'
$compact = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-mixed-IQ2_S.gguf'
python src/convert.py prepare $original $prepared
python src/convert.py compact $prepared $compact
```
All IQ2 1M profiles need the second step. For IQ3 use build-iq3 in the DLL path and stop after prepare. The converter checks input and output hashes and requires fresh output names. If a hash differs, check the file revision and DLL build. The launcher also searches an Experimental subdirectory.

## Start the server

All IQ2 profiles use `build-iq2/bin/llama-server.exe` and its matching DLLs. IQ3 uses `build-iq3/bin/llama-server.exe`. To switch profiles, stop the server and restart it with the new profile name. No recompilation is needed within a family.

| Family | Profile argument | Context | Draft |
|---|---|---:|---|
| IQ2 | `38c` (recommended), `38b`, `38b-sparse`, `38a` | 1,048,576 | Compact |
| IQ2 | `standard` | 8,192 | Prepared |
| IQ3 | `standard` | 32,768 | Prepared |

Existing commands using `1m-38c`, `1m-38b`, `1m-38b-sparse` and `1m` still work. The plain `1m` argument selects 38a. See the [profile choices](README.md#iq2-profiles) and [retrieval tradeoffs](benchmarks/iq2-38c/adaptive/README.md).
```powershell
$key = Join-Path $HOME 'muse-local.key'
if (-not (Test-Path -LiteralPath $key)) {
    python -c "import secrets,sys; open(sys.argv[1],'x').write(secrets.token_hex(32))" $key
}
python src/run.py iq2 38c --models $models --devices 0 --dry-run --verify --verify-runtime
python src/run.py iq2 38c --models $models --devices 0 --key-file $key
```
For Standard on both GPUs, use `python src/run.py iq2 standard --models $models --devices 0,1 --key-file $key`. Substitute `iq3` for the IQ3 build.

## Long-cache experiments

Use the current IQ2 patch, the compact draft and a single RTX 3060. Rebuild after updating the patch. Keep `llama.dll`, `ggml-cuda.dll`, `llama-common.dll` and `llama-server-impl.dll` from the same build. For compatibility, `1m --long-cache all` still selects the original sparse configuration.

Use `--server` to select another compatible executable explicitly. During a dry run, `--verify-runtime` checks that the executable exists and checks DLL feature markers for long-cache modes. Use `--verify` to hash both GGUF files.

**38c enables adaptive refresh by default.** On long text requests it gives priority to pages containing a distinctive phrase from the question. When the generated text starts copying a record with several possible continuations, 38c can read the full global history for one verification batch. This preserves the saved KV format, model files and 1M allocation. The [paired tests](benchmarks/iq2-38c/adaptive/README.md) use 262,144 real input tokens.

Stop the current server before trying another setting. Append `--adaptive-refresh off` to restore the original 38c behavior. Use `--adaptive-refresh pages` for page priority alone or `--adaptive-refresh checks` for extra full reads alone. All four settings retain the periodic refresh schedule. The other IQ2 and IQ3 profiles are unchanged.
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
| **38b** (`question`) | As in full, with full attention beginning up to 128 tokens before the prompt ends. The server processes those uncached tail tokens in chunks of eight or fewer. Answer batches of 9–64 rows can use the sparse prefill budget. See the [CUDA trace](benchmarks/iq2-38c/attention/README.md). |
| **38c** | 38b document and question settings, with attention scores collected over the final 64 uncached prompt positions. Reads full global history at the start of the answer, periodically and at selected copy boundaries. Otherwise it selects 24,576 or 32,768 rows per global layer, prioritizing likely source pages. Eligible greedy DFlash2 verification can use 3, 7 or 15 proposals. |
| `dense` | Full global attention throughout, with Q4_0, recent rows in VRAM and asynchronous transfers |
| `q4`, `recent`, `async`, `hybrid`, `sparse` | Enable each individual experiment for measurement |

Q4_0 reduces the mapped global cache to 3.66 GiB. All modes keep the sliding-window and draft caches at Q8_0. Both Q4_0 and sparse attention can change answers. The host CPU split requires Windows x64 with AVX2, F16C and FMA. The long-attention kernels target SM 86. The server logs active paths once the global cache grows beyond 65,536 rows. A full cache can leave little VRAM for another application. For measurements and limitations, see the [long-input results](benchmarks/iq2-38a-long/README.md).

The 38b and 38c question paths work with single-sequence text completions. Cached rows remain intact inside the 128-token window. A longer question can begin under sparse attention. For 38c save the document before the question, so new tokens are available for scoring on each request. Restores invalidate the previous question's page scores. The standard 1M setting or the `q4` option reads every global row throughout.
