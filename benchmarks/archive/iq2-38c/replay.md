# Reproduce the original 38c measurements

The commands below disable adaptive refresh to reproduce the historical results. For the current 38c default, see the [adaptive refresh comparison](adaptive/README.md).

Use the [Windows build instructions](../../../INSTALL.md) and a second, unmodified extraction of llama.cpp `88405c1af` for the source questions. All commands below run from the repository root. Use Python 3.11 or newer without `-O`. The server binds to loopback and uses the supplied local key. Keep its port free. Stop other inference jobs first. Run one command at a time.

## Validate the build and the archived results

```powershell
$bench = 'benchmarks/archive/iq2-38c'
$patched = (Resolve-Path -LiteralPath (Read-Host 'Patched llama.cpp tree')).Path
$clean = (Resolve-Path -LiteralPath (Read-Host 'Clean 88405c1af tree')).Path
python -B src/apply.py iq2 $patched --verify
python -B -m unittest discover -s "$bench/tests"
python -B "$bench/tests/check_results.py"
# Run the native checks in a Visual Studio x64 development shell with CUDA on PATH.
python -B "$bench/tests/check_native.py" $patched --arch sm_86 --device 0
```

The offline checks validate the archived timings, cache lengths, paired input hashes, answer scores, page traces and recorded limits. The [native tests](tests/check_native.py) exercise the scheduler, verifier policy, history index, CUDA scorer and selection kernels. Use `--skip-gpu` to compile the GPU tests without launching them. The archived results come from an SM 86 device.

## Select the model and cache

Set `$models` and `$key` as in [installation](../../../INSTALL.md). Select the GPU by CUDA index or UUID. Use a trusted working directory outside the repository.

```powershell
$cache = (Resolve-Path -LiteralPath (Read-Host 'Benchmark working directory')).Path
$device = '0'
$common = @('--models', $models, '--key-file', $key, '--cache', $cache, '--source', $clean, '--device', $device)
$run = "$bench/benchmark.py"
$reports = Join-Path $cache ('reports-' + [guid]::NewGuid().ToString('N'))
```

Run `fill` once for the inventory tasks and `source-fill` once for the C++ questions. Skip any inputs you already prepared. The runner checks existing inputs before use.

```powershell
python -B $run 38b fill @common --out "$reports/fill"
python -B $run 38b source-fill @common --out "$reports/source-fill"
```

## Compare answers and decode

Both profiles use identical input tokens, seed, stop policy and output limit per task. The runner validates model and prefix hashes, layout and prompt length. Use `--text` to keep visible answers for local inspection.

```powershell
python -B $run 38b historical extended heldout source speed reason audit @common --out "$reports/38b"
python -B $run 38c historical extended heldout source speed reason audit @common --adaptive-refresh off --out "$reports/38c"
python -B "$bench/compare.py" --control "$reports/38b" --candidate "$reports/38c" --out "$reports/comparison.csv"
```

In the [comparison CSV](results/comparison.csv), columns starting with `control_` refer to 38b and `candidate_` to 38c. `matched` counts scored fields. `exact` requires the whole answer to match. A blank score means the request measured speed only. The ratio divides candidate by control decode throughput. Tiny answers can have volatile rates. The `installed` group uses the original release binaries, while the two `same_build` groups use the same executable on both sides. Run [compare.py](compare.py) without arguments to print the archived comparison.

To isolate settings, append an identical `--server` path to each command. Choose a server that passes the 38c runtime checks. The main 38b comparison used the earlier installed 38b binaries. The separate same-build check uses the 38c binaries with each profile. To assess equal output lengths, run `speed` alone with `--limit 512` on each profile. This truncates both outputs on purpose. Never combine these timings with end-of-sequence numbers.

| Suite | Input | Scoring or timing |
|---|---|---|
| `historical` | Competing inventory at 262,144 tokens | Three named codes with up to 192 total generated tokens, then two direct requests for three numbered codes each with 96 tokens each |
| `extended` | Same prefix, new sets of 12 stations | Count matching lines by position and count perfectly reproduced lists separately. Each request allows 160 tokens. |
| `heldout` | Six new inventory tasks | Direct answers, 96 tokens. Five questions contribute 10 fields and the last asks for a sum. Wrong order or extra text can lose credit. |
| `reason` | Same six tasks with the assistant channel left open | Up to 2,048 total tokens. Only the visible final answer is scored. Missing final answers receive zero. |
| `source` | [Eight original questions](../iq2-38a-long/source_questions.py) on four source files | Six direct, two with reasoning. 128 or 2,048 tokens respectively. Whitespace and outer backticks are normalized. |
| `audit` | [Ten additional questions](audit_questions.py) on the same files | Six direct and four with reasoning. Same rules as `source`. Questions and expected answers were frozen after the build and before evaluation. |
| `speed` | Two independent continuations at 262,144 tokens | [Story and Python LRU instructions](../iq2-38a-long/followup.py), direct answers. Up to 6,144 and 4,096 tokens. `prose` or `python` selects just one. |

The inventory generator puts three distinctive records at 10%, 50% and 90% of the document. Every fifth inventory entry is another station with a different code. [New questions](heldout.py) verify that their supporting records occur exactly once in the saved prefix. No document locations, answers or retrieval labels are passed to the attention selector. The speed prompts add the same previous three-code answer and a new turn. They replace adjacent filler so the full input stays at 262,144 tokens. The story is never part of the LRU prompt.

The additional sensitivity test extends full attention at the start of each answer from eight committed tokens to 48. The override applies only to the replay process. It does not change either launcher's profile.

```powershell
python -B $run 38c extended reason audit speed @common --adaptive-refresh off --initial 48 --limit 512 --out "$reports/initial48"
```

For the source fixture the shared first 88,064 tokens are followed by the remaining 117 source/template tokens and an uncached question. The full-question window covers at most the final 128 uncached positions. Earlier source rows remain as computed during the fill.

## Cold prefill and short prompts

Each invocation starts a new server. `cold` uses no snapshot and performs a real 262,144-token prefill including the question. This is optional when comparing decode-only changes. Neither `short` nor the prefill fixtures restore a prefix. The short prompts use the [original 38b IDs and generation limits](../iq2-decode/38b.csv), including the initial date pinned by the benchmark. Python pools timed tokens and decode seconds over three tasks. Prose uses the median of three 1,024-token runs. LRU is separate.

```powershell
python -B $run 38c cold @common --adaptive-refresh off --out "$reports/cold"
python -B $run 38c short prefill @common --adaptive-refresh off --out "$reports/short"
python -B $run 38c prefill168 @common --adaptive-refresh off --out "$reports/168k"
```

Use `cold` to measure document prefill. Processing the prefix separately changes which tokens receive full attention at the end of the prompt.

## Portable attention check

This separate probe runs Qwen3.5-4B Q4_K_M first with full resident GQA, then with the opt-in page selector. Each server is stopped before the next one starts. It uses Q8_0 K/V, no draft, a 131,072-token input and a 128-token generation cap. Omit `--cache` for two cold runs.

```powershell
$server = (Resolve-Path -LiteralPath (Read-Host '38c llama-server.exe')).Path
$qwen = (Resolve-Path -LiteralPath (Read-Host 'Qwen3.5-4B-Q4_K_M.gguf')).Path
python -B "$bench/portable_probe.py" --server $server --model $qwen --device $device --key-file $key --cache $cache --out "$reports/resident" --initial 48
```

To reproduce the aggressive setting, use `--initial 8` and a new output path. Change `--rows` to 32,768, 49,152 or 65,536 without commas to vary the sparse budget. The checker separately records whether the model copied the code and mentioned both surrounding record numbers. The second check is specific to this fixture. The position numbers are independently derived from the token offsets. This small probe establishes dispatch and one example of quality sensitivity.
