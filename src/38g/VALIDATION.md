# 38g experimental runtime

38g is a working release label. It retains the 52-layer Muse Glimmer 1.5 target, GSQ-RCO IQ3_XXS weights, compact mixed-IQ2_S DFlash2 draft and 1,048,576-token text-only profile. The changes are in llama.cpp scheduling, KV storage, sampling and SM86 CUDA execution. They do not change the checkpoint architecture. The profile uses one visible device and one request slot.

## Build from a separate copy

Start with a fresh llama.cpp source directory at the revision pinned for IQ2 in [INSTALL.md](../../INSTALL.md). Use the existing CUDA, Visual Studio, CMake and Ninja developer shell. The example assumes the directory is named `llama-38g` beside this repository. Keep the source used to build 38f separate.

```powershell
python src/apply.py iq2 ..\llama-38g
python src/38g/apply.py ..\llama-38g
.\build\build-38g.cmd ..\llama-38g
```

If the copy already has the matching IQ2 patch, start at the second command. The overlay validates the base manifest, its own patch, and the content of all affected files. Use `--verify` on the second command to validate the result, or `--reverse` to return that copy to the shared IQ2/GSQ state. The build writes to `build-38g`. Neither the existing IQ2 patch nor its output directory is a target of the overlay.

For the CUDA 13.2 build, keep `cublas64_13.dll` and `cublasLt64_13.dll` on the server process's PATH or put matching copies from the same toolkit in `build-38g\bin`. The CUDA test fixtures also need the developer shell for the compiler. The dry-run marker check reads the binaries without loading their dependencies.

## 38f-fastpp

The same build supports `python src/run.py iq3 38f-fastpp --models $models --dry-run --verify-runtime`. This profile keeps 38f's GSQ weights, DFlash2 draft, 65,536-row GPU prefix and decode settings. It uses the 38c wide prompt kernels and mapped attention through the shared scheduler. The 38f direct and paired verification kernels remain eligible at widths 2–16. All optional 38g decode features stay off.

Complete 256- or 512-token prompt batches can use 256-row microbatches within the GPU prefix after startup and inside the mapped region through position 262,144. Partial batches, batches crossing those boundaries and longer contexts retain the smaller fallback. The context limit remains 1,048,576. The server reports `Muse 38f FastPP mapped prefill active` when the mapped path runs. Rebuild the overlay if the launcher rejects an older DLL.

## Inspect the profile

```powershell
python src/run.py iq3 38g --models $models --dry-run --verify-runtime
python src/run.py iq3 38g --models $models --dry-run --38g-only none
python src/run.py iq3 38g --models $models --dry-run --38g-only budget,tree --38g-tree-rows 24
python src/run.py iq3 38g --models $models --dry-run --38g-disable heads,compensate,mixed,recovery
```

Set `$models` to the folder containing the target and its draft. The launcher also checks the `Experimental` subdirectory. A real launch uses the usual nonempty `--key-file`. The commands above only print the configuration. The launcher removes inherited tuning variables and checks the selected runtime for the required DLL exports and feature markers. The control uses the 38g binary with 38g switches absent and the 38f command settings. Use `iq3 38f` to select the original binary.

## Components

The preset enables the 15 switches below. Dispatch still depends on input shape, task phase, cache placement and sampler eligibility. The switch names are accepted by `--38g-only` or `--38g-disable`.

| Switch | Live path | Scope and fallback |
| --- | --- | --- |
| `hidraft` | DFlash2 history | Archive one Q8 KV row per 16 committed positions. Use request-scoped target evidence to stage at most 256 older rows. Continue with sliding-window drafting when history is unavailable. |
| `budget` | Draft and target scheduler | Choose proposal depth from past round cost, then use the proposal distribution to estimate useful commits for each verification width. Calibration is separate by context range. |
| `register` | GSQ matrix multiplication | Use register exchanges in eligible IQ2_XS verification projections at widths 2â€“16 and IQ4_XS at 6â€“16, including the output head. Other formats retain their existing paths. |
| `maskfree` | Resident tree attention | Generate visibility from compact branch ancestry and physical row information. Mapped global layers and unsupported layouts retain explicit masks. |
| `graph` | CUDA graph evaluator | Replay eligible compute intervals between attention calls after an eager warm-up. Track the four verifier widths separately. Check tensor metadata, addresses, stream and memory pool stability. Attention and final sampling stay eager. GSQ auditing disables segment capture. |
| `commit` | Greedy acceptance | Return a compact path and defer logits downloads for eligible greedy requests. Recheck sampler state per token. Materialize the needed row on fallback. Sampled requests and stateful penalties retain ordinary verification. |
| `pages` | Historical KV cache | Reuse selected mapped pages in a bounded GPU bank. Invalidate on writes, restores, rollback and release. |
| `overlap` | Verification batch preparation | Prepare single-slot batch metadata while DFlash2 is queued. Bind token IDs only after the lattice is available. Reject mismatched positions and unsupported batch layouts. |
| `prefill` | Prompt scheduling and GSQ kernels | Use a 512-row batch with 256-row microbatches inside the resident 65,536-token prefix, subject to boundary checks. Long-context prefill retains 64-row tiles. Disabling this switch restores the 128/128 configuration. |
| `tree` | DFlash2 proposal tree | Spend up to 24 or 32 rows on alternative siblings from a 16-row lattice. Keep at most 15 proposals on any path. Fall back to narrow verification on insufficient remaining space or valid candidates. Several specialized kernels only cover widths through 16. |
| `heads` | Mapped global attention | Rank and budget 256-token pages separately for the two KV groups. Keep protected evidence, the prefix, recent pages and the original branch mask. |
| `compensate` | Sparse attention | Approximate omitted attention mass with weighted samples of visible, unselected history. Exclude rows with branch-dependent visibility. |
| `recovery` | Sampler | Detect cycles in committed text. A pending cycle requests a full-history refresh when available and suppresses one repeated token for one ordinary sampling step. Grammar, forced selections and explicit probability reporting are protected. The intervention can change intentional repetition. |
| `persist` | Q/K projections | Fuse paired RMS normalization, weighting and RoPE for supported SM86 layouts. Reject alias hazards and observable intermediate tensors. |
| `mixed` | Mapped global Q4 KV | Capture recent F32 projection writes into a bounded F16 ring for sparse reads. Only matching K and V tags use F16. Older, unsupported and full-history reads keep Q4. |

The wider tree cap can be set to 16, 24 or 32. Each row is a token candidate for verification. Only the accepted path contributes to the response. The history archive, page selection, compensation, mixed precision and repetition intervention need separate quality evaluation. Correctness of their storage and numerical primitives does not establish quality equivalence.

## Cache semantics

The persistent slot format retains the original K/V representation. The additional historical draft samples, F16 ring and GPU page bank are transient. A restored 38f slot supplies the existing resident KV rows. New draft history and higher-precision rows accumulate as the request processes fresh data. A restored-prefix comparison cannot establish a cold-fill HiDraft acceptance gain. A cold 1M request can add about 680 MiB of host memory for draft samples. The activation thresholds and extra VRAM use still require testing on the full model.

## Untimed validation

```powershell
python validate.py ..\clean-llama
python tests/38g/check.py ..\llama-38g
python tests/38g/check.py ..\llama-38g --gpu --reference-build .\build-iq2
```

The first command takes an unpatched copy and tests patch application, reversal and launcher isolation. The other commands use the overlaid tree. Add `--build` if the runtime is elsewhere. Use `--only` to select suites. The GPU checks compile synthetic GGML fixtures, compare full graph outputs, and check activation markers. They do not start a server, load model weights or measure performance.

The optional `--mapped-head` allocates the large synthetic classifier matrix in mapped host RAM for both sides of numerical comparisons. It keeps the dimensions and CUDA math and reduces the VRAM required by the test. The production classifier allocation is unchanged. The `reference` suite checks archived 38f hashes with the new switches disabled. A separate `--reference-build` enables additional cross-binary checks at widths 24 and 32. Only use a compatible 38f build for that option.

The `commit` suite feeds a synthetic DFlash2 lattice through the server tree planner and the CUDA verifier. A test sampler exercises the handoff to CPU sampling when the winning logits tie or a token is forced after the first accepted row. The `markers` suite checks the log parser against the message formats embedded in the local DLLs. Model-level behavior still requires real requests.

## Check a saved server log

Use a fresh file containing stdout and stderr from one 38g process. The reader accepts UTF-8 and Windows PowerShell UTF-16 logs. It runs locally without contacting the server.

```powershell
python tests/38g/activation.py .\server-38g.log
python tests/38g/activation.py .\server-38g.log --require budget register overlap --json
```

`--require` returns exit code 1 when a requested marker is absent. The report lists the register formats and committed tree widths seen, plus any fallback notices. It omits prompt and response text.

An unseen marker can mean that the request was ineligible or logging was incomplete. A short prompt cannot exercise every path. The graph check requires replay, the commit check requires greedy acceptance, and the tree check requires a completed 24- or 32-row verification. The pages marker means that the bank was allocated. It does not measure cache hits. Repetition recovery only reports an actual intervention. Most markers appear once per process, so use separate logs for each configuration. Avoid `--gsq-audit` when checking graph replay.
