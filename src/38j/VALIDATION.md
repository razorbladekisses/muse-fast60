# 38j implementation and validation

38j adds ten independent controls to the 38i IQ3 profile. It uses the same GSQ-RCO IQ3_XXS target, mixed IQ2_S DFlash2 draft, single CUDA0 device, and 1,048,576-token window. It keeps the 38i model, context and sampling defaults. The optional `--38j-greedy` sets the server's default temperature to zero. Clients can still send their own temperature.

## Build an isolated copy

Start with a separate copy of the pinned llama.cpp tree after applying the IQ2, 38g and 38i patches in that order. In a Developer Command Prompt with MSVC, CMake, Ninja and CUDA on PATH, run these from the repository root. Replace `%SOURCE_TREE%` with that copy's path.

```bat
python -B src\38j\apply.py "%SOURCE_TREE%"
python -B src\38j\apply.py "%SOURCE_TREE%" --verify
call build\build-38j.cmd "%SOURCE_TREE%"
python -B tests\38j\check.py --source "%SOURCE_TREE%" --runtime --cuda --exhaustive
python -B tests\38j\check.py --source "%SOURCE_TREE%" --checked --only host
```

The overlay verifies normalized file lengths and the source lines in each patch hunk before writing. `--reverse` restores the 38i source. Keep changes outside the patched tree or back them up before reversing. Pass `--parent` with a second, unmodified 38i source tree to check refusal and rollback in a temporary directory.

## Execution controls

All ten switches are on in the full 38j preset. Each has its own eligibility checks. Use `--38j-only mask,paged,split` for a subset, `--38j-disable second,pool` to omit individual features, or `--38j-only none` for 38i settings on the 38j binary.

| Switch | Execution path | Guard or fallback |
|---|---|---|
| `mask` | Encodes verification ancestry and physical rows in a compact descriptor for 8 or 16 queries. | Ordinary masks for unsupported layouts or history order. |
| `paged` | Reads selected Q4_0 pages directly in the attention kernel. | Uses the packed implementation when the device, mask or workspace is incompatible. |
| `refresh` | Collects page evidence on the committed anchor during a full attention refresh. Stable evidence can extend the next interval. | A missing physical-row proof, rewritten KV, recovery or unstable evidence prevents deferral. |
| `gpu` | Builds the draft tree with a CUDA graph, checks greedy target logits, and moves accepted rows on eligible device and mapped caches. | The server still schedules each round. Unsafe sampler states, stop limits, ties and unsupported buffers retain host verification or commit. |
| `split` | Splits direct paged attention between resident and mapped pages on two streams and combines partial softmax states in FP32. | Uses the same direct page reader even when selected alone. Can fall back to a single stream or packed attention. |
| `fork` | Reranks off-primary continuations using pointwise mutual information from up to 256 verified output tokens. | Missing or stale local history supplies no evidence. |
| `recycle` | Uses the top four target scores on committed rows to propose up to three alternatives on later rounds. | Request-local hints expire. Every proposal still needs target verification. |
| `pool` | Expands a 16-candidate position to 64 when the leading conditional scores differ by at most 0.75 logits. | Keeps the original narrow prefix. CPU-pinned BF16 tables use host scoring and upload the current lattice to the GPU builder. |
| `budget` | Chooses 8 or 16 target rows and one of two leaf caps per width from measured verification cost and committed tokens. | Uses safe initial probes and omits truncated outcomes from calibration. |
| `second` | On uncertain long prompts, tries a second DFlash2 proposal with alternate question weighting in separate scratch KV. | Limited to the first 1,024 generated tokens above 65,536 prompt tokens with at least eight positions between attempts. Duplicate paths are discarded. |

For full mapped attention, eligible 8- and 16-row passes read the cache in strips. They keep the softmax sums and value accumulators in FP32 across strips, including when observing the question.

The proposal and GPU verifier paths require eligible greedy, single-slot DFlash2 rounds. Sampled requests keep the 38i drafting and sampling path. The compatible attention paths remain available. The speculative changes require no training. Long-context attention is still approximate.

## Validate a live session later

Check the installed libraries without starting inference.

```bat
python -B src\run.py iq3 38j --models "%MODELS%" --dry-run --verify-runtime --38j-greedy --38j-validate
```

When ready for inference, omit `--dry-run --verify-runtime` and supply a nonempty `--key-file`. Capture both output streams to a log. In validation mode, selected attention results are checked against gathered mapped bytes, tree choices against CPU construction, and recycled logits against the original rows. The GPU predicts which rows to commit and the host applies the update in validation mode. The diagnostic checks introduce extra synchronization. Use separate runs for performance measurements.

```bat
python -B tests\38j\live.py "%LOG%"
python -B tests\38j\live.py "%LOG%" --only mask,paged,refresh,split
```

The log reader exits with 0 for observed checks, 1 for errors and 2 for incomplete coverage. Short prompts may never reach mapped attention, a periodic refresh, a mixed-residency split or a useful alternate proposal. The numerical fixtures use generated tensors for live and shadow KV copies. They cover both verification widths, corrected cache rows, single and double buffering, and a 1,048,576-row mapped cache. This checks the CUDA implementation independently of model quality or speed. Run `live.py` on a server log to assess actual request coverage. A test log includes deliberately rejected inputs and has different coverage.
