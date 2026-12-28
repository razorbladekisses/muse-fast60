# IQ3 38i

38i is an experimental runtime for the same GSQ-RCO IQ3_XXS target and mixed IQ2_S DFlash2 draft as 38f-fastpp. It uses the same one-slot 1,048,576-token configuration. The target remains on CUDA device 0. The long global KV backing store remains in host memory.

## Build and launch

Use a separate copy of the pinned llama.cpp revision with the IQ2 and 38g overlays already applied. 38f-fastpp uses the 38g source with only its fast prefill switches. The 38h overlay and its auxiliary salience pass are unnecessary. In a Windows x64 Visual Studio and CUDA environment, run the following commands from the repository root.

```bat
python src\38i\apply.py "%SOURCE_TREE%"
call build\build-38i.cmd "%SOURCE_TREE%"
python -B tests\38i\check.py --source "%SOURCE_TREE%" --runtime
python -B tests\38i\check.py --source "%SOURCE_TREE%" --checked
python -B tests\38i\bench_check.py
python src\run.py iq3 38i --models "%MODELS%" --key-file "%KEY_FILE%" --devices 0
```

The normal launcher checks the weights. Set `SOURCE_TREE` to the patched standalone source directory, `MODELS` to the model directory and `KEY_FILE` to a nonempty local API key file. The default profile remains 38f-fastpp. To remove the 38i overlay from a clean source copy, use `python src\38i\apply.py "%SOURCE_TREE%" --reverse`.

## Inference paths

| Switch | Live behavior | Boundary |
|---|---|---|
| `prefill` | Replaces a dense global causal mask with one physical row limit per query. CUDA materializes the mask only for selected pages. | Above 262,144 tokens on compatible Ampere GPUs, for full 256-row tiles. Each cache position must equal its physical row. Other layouts keep the existing prompt path. |
| `draft` | Tests a mild attention bias on draft history before the question. It compares verified acceptances at matching proposal widths. | The first 1,024 generated tokens after 65,536 prompt tokens. Target verification, draft positions and visible positions are unchanged. |
| `reuse` | Scores retained historical pages and rotating candidates when the query is stable. Question evidence, initial pages and recent rows remain protected. | Requires eligible sparse verification with at least 768 pages. Falls back to full ranking on drift, a new request, an incompatible mutation, a refresh or more than 16 tokens since the last cycle began. |
| `transfer` | Replaces the frozen historical bank with at most 60 pages per global layer. After seeding, recurring pages can displace stale ones. | Mapped historical KV with recorded evidence. Rewrites mark cached rows dirty. Misses continue to read the backing store. |

Use `--38i-only none` as the same-build control. Either `--38i-only prefill,draft` or `--38i-disable reuse,transfer` enables the first two paths. The diagnostic flag `--38i-validate` adds GPU synchronization and host comparisons. Keep it out of timed runs.

The compact mask is exact for the rows chosen. Sparse attention and candidate reuse can choose different rows from the parent, so output identity and retrieval quality require separate checks. Saved slots contain the original target and DFlash state. The candidate list, control feedback and GPU page bank are transient.

See the [replay suite](../../benchmarks/iq3-38i/) for the prompts, scoring and measurements.
