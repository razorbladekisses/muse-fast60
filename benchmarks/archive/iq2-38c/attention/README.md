# Four missed station codes at 262K

This trace uses the original 38c schedule. The [adaptive follow-up](../adaptive/README.md) recovered 1875, 7310 and 11700.

**Full attention during generation recovered only station 11700.** Both controls generated identical tokens on all three questions. These tests isolate generation changes but cannot separate errors in document processing, KV quantization or model weights.

[Interactive layer comparison](results/compare.html) · [Per-record values](results/attention.csv) · [Per-head values](results/heads.npz) · [Checks and controls](results/summary.json) · [Question definitions](../heldout.py)

## Where the codes came from

The trace covers four selected misses from three [inventory questions](../README.md#retrieval-and-answer-quality). Each wrong code belonged to a unique station. Stations 9325 and 2080 stayed correct in both profiles and controls.

| Requested station | Correct code | 38b | 38c | Both with full decode |
|---:|---|---:|---:|---:|
| 15805 | LGC-2708 | 16805 | 16805 | 16805 |
| 1875 | AER-1148 | 11785 | 175 | 11785 |
| 7310 | QWX-6784 | 17310 | 17310 | 17310 |
| 11700 | QQE-5344 | **11700** | 16700 | **11700** |

## What the CUDA kernel saw

The percentages are the mean share of global attention assigned to the complete station line, including its code. Each cell compares **requested / competing** records. The query is the one predicting the first token of the earliest exact occurrence of the code eventually returned. This avoids counting the rest of an already chosen code as evidence for the initial choice. For 11700 the competing record is 16700 in both columns. For 1875 it is 11785 on 38b and 175 on 38c.

| Station | 38b attention | 38c attention | 38c code visible, layers out of 13 | Same 38c query rescored with every page |
|---:|---:|---:|---:|---:|
| 15805 | 3.80% / 4.30% | 5.88% / 7.17% | 12 / 8 | 3.12% / 3.09% |
| 1875 | 1.29% / 0.88% | 0.012% / 4.86% | 6 / 13 | 0.026% / 1.82% |
| 7310 | 1.11% / 4.27% | 0.98% / 4.56% | 10 / 4 | 0.38% / 2.37% |
| 11700 | 6.55% / 0.38% | 8.28% / 0.98% | 10 / 13 | 4.37% / 0.22% |

Both records were visible in all 13 layers for every 38b first-token comparison. 38c gave the wrong record more attention in three of four cases. All four wrong records led on the following token and when averaged across the final visible code. A high average alone cannot identify which heads or values determined the emitted token.

- **15805.** Restoring every page in the score calculation barely changed the ranking in favor of 15805. Rerunning the full computation still gave the wrong answer. The rescored column holds each layer's query fixed and cannot predict changes in later hidden states.
- **1875.** Its number straddles physical pages 99 and 100. Only five layers kept both pages at this point. Six kept the code on page 100. Station 175 is inside the always-retained prefix. It still led when every page was rescored. Full decode changed the wrong answer from AMK-4859 to UEQ-5093.
- **7310.** Even while the model read the two station-number tokens in the question, both profiles gave 17310 more attention than 7310, 2.42% versus 1.40%. During the first code decision, 17310 was visible in only four layers on 38c, but layers 39, 43 and 47 gave it substantial weight.
- **11700.** On 38c the correct record led 8.28% to 0.98% before the first code token. It trailed 2.20% to 17.07% before the second. Layers 35 and 51 had omitted the correct page. Testing the actual generation with an extra full batch was decisive here.

## Change only the relevant verification batch

Each replay forced one verification batch to read the entire history at the observed committed-token count. Earlier decisions and output IDs matched ordinary 38c through at least the start of the code. Periodic refresh stayed enabled.

| Station | Tokens before batch | Verification rows | Identical output prefix | Result for this field |
|---:|---:|---:|---:|---|
| 15805 | 51 | 16 | 64 | Still XZX-4348. The other field changed to another wrong code. |
| 1875 | 416 | 16 | 428 | No final answer within 2,048 tokens |
| 7310 | 43 | 16 | 240 | Still NQG-2313 |
| 11700 | 64 | 8 | 65 | **QQE-5344, correct** |

We also ran the ordinary 38c refresh controller on the 11700 question at four intervals. All four runs began with the same full verification batches at 1, 5 and 7 generated tokens. The CUDA page maps confirmed the additional full batches.

| Refresh interval | Additional full batches at generated token counts | Code returned |
|---:|---|---|
| 128, default | None | CKF-8770 |
| 56 | 56 | CKF-8770 |
| 64 | 64 | **QQE-5344** |
| 66 | 66 and 136 | CKF-8770 |

Both ways of switching at 64 produced the same 107 output token IDs. In the interval test, attention to 11700 versus 16700 at the first code token was 6.92% versus 0.19%. On the next token the model had resumed sparse attention and favored 11700 by 15.56% to 0.60%. We chose these timings after seeing the failures. The [follow-up](../adaptive/README.md) also tests a fixed 64-token interval on new questions.

## How the measurement works

- Both profiles used one RTX 3060, one server at a time and one 1M slot. Each request reused the same 262,016-token inventory prefix and added 128 prompt tokens.
- The [diagnostic patch](attention.patch) taps the actual Q4_0 CUDA MMA kernel after scaling and masking, before exponentiation. It records logits on watched physical pages and the maxima and row sums from the kernel's stream-K partitions. It recombines those partial normalizers and sums normalized mass over exact token spans. Both paths use the live branch mask. The compacted page map records whether a key was available regardless of its score.
- Every head in all 13 global layers contributes equally. A missing key contributes zero. The 39 sliding-window layers cannot reach any watched record. The observer independently recomputes attention with WMMA over the original keys and checks both the real selected subset and a same-query all-page calculation. All 1,710,592 query/head/layer checks passed, including rejected candidates. The maximum difference in watched masked logits was zero and the maximum absolute log-normalizer error was 0.00001145.
- The analyzer follows the accepted DFlash2 path and removes 1,913 uncommitted rows. The last prompt query predicts the first generated token. Truncating at the number of returned IDs prevents scoring speculative proposals beyond the end. The two profiles' mean and per-head results use their respective generated sequences. For the identical 128 prompt rows the maximum absolute difference in measured span mass was below 0.0000013.
- 38b used full attention for 374 of 395 committed decode positions after the initial token. Three wide verification batches used its 32,768-row prefill budget on the other 21. 38c used 24,576 rows on 963 of 1,036 positions and full history on 73. For the full-decode controls we disabled the wide-batch shortcut on 38b and set the initial full span to 2,048 on the installed 38c build. The output allowance stayed at 2,048.
- An initial instrumented 38c run reached the output cap and failed the hash check. Its timings had changed the draft controller's decisions. We excluded that run, measured the [173 DFlash2 rounds](results/rounds.txt) on the installed build, and replayed their elapsed times only after checking each proposed depth and accepted count. The six primary output ID hashes, visible answers, response hashes, draft counts and accepted counts matched the archived runs. Instrumented throughput is excluded from the speed benchmarks.

## Reproduce

Run PowerShell from the repository root. Follow the [replay guide](../replay.md) for prerequisites. Analysis requires NumPy. The diagnostic build supports a single inference stream and mapped Q4_0 global KV. Use it only for this fixture.

Verify the archived measurements without a GPU.

```powershell
$a = 'benchmarks/archive/iq2-38c/attention'
python -B "$a/test_attention.py"
python -B "$a/view.py"
```

For a fresh capture use a disposable source tree and isolated build directory. Apply the IQ2 patch first. If the copy is already patched, skip the first `apply.py` invocation. Verify before adding the optional instrumentation. The normal build wrapper verifies the uninstrumented tree, so use CMake directly here.

```powershell
$tree = (Resolve-Path (Read-Host 'Separate llama.cpp source tree')).Path
$build = (Read-Host 'New build directory outside the production build')
$patch = (Resolve-Path "$a/attention.patch").Path
python -B src/apply.py iq2 $tree
python -B src/apply.py iq2 $tree --verify
git -C $tree apply --check $patch
git -C $tree apply $patch
$flags = @('-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_ARCHITECTURES=86-real',
    '-DGGML_CUDA=ON','-DGGML_CUDA_FORCE_MMQ=ON','-DGGML_CUDA_GRAPHS=ON',
    '-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0;q4_0-q4_0','-DGGML_NATIVE=OFF',
    '-DGGML_AVX2=ON','-DGGML_AVX_VNNI=OFF','-DGGML_BACKEND_DL=OFF',
    '-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_EXAMPLES=OFF','-DLLAMA_BUILD_APP=OFF',
    '-DLLAMA_BUILD_UI=OFF','-DLLAMA_OPENSSL=OFF','-DLLAMA_BUILD_SERVER=ON',
    '-DBUILD_SHARED_LIBS=ON','-DGGML_RPC=OFF')
cmake -G Ninja -S $tree -B $build @flags
cmake --build $build --target llama-server -j 4
```

Keep the installed 38c executable and its DLLs together. Allow several GB for new diagnostic output. Run the commands sequentially.

```powershell
$diagnostic = (Resolve-Path "$build/bin/llama-server.exe").Path
$normal = (Resolve-Path 'build-iq2/bin/llama-server.exe').Path
$r = Read-Host 'New results directory'
$base = @('--models',(Read-Host 'Muse model directory'),'--cache',(Read-Host 'Saved slot directory'),
    '--key-file',(Read-Host 'Local API key file'),'--device','0')
python -B "$a/replay.py" 38b @base --server $diagnostic --out "$r/b"
python -B "$a/replay.py" 38c @base --server $normal --calibrate --out "$r/calibration"
python -B "$a/schedule.py" "$r/calibration" "$r/times.txt"
python -B "$a/replay.py" 38c @base --server $diagnostic --schedule "$r/times.txt" --out "$r/c"
python -B "$a/replay.py" 38b @base --server $diagnostic --dense-control --out "$r/full-b"
python -B "$a/replay.py" 38c @base --server $normal --dense-control --out "$r/full-c"
foreach ($i in 128,64,56,66) {
    python -B "$a/replay.py" 38c @base --server $diagnostic --refresh $i --out "$r/refresh$i"
    if ($LASTEXITCODE) { throw "Refresh replay failed at $i" }
}
```

Apply the [single-batch control](one-batch.patch) after the primary comparison. It changes only the requested verification call and leaves the controller's refresh history intact. The optional observer is disabled during these paired trials to avoid distorting draft timing. The control compares the baseline hash and generated prefix before reporting any difference.

```powershell
git -C $tree apply (Resolve-Path "$a/one-batch.patch").Path
cmake --build $build --target llama-server -j 4
python -B "$a/one_batch.py" @base --server $diagnostic --out "$r/once"
$inputs = @('--b',"$r/b",'--c',"$r/c",'--full-b',"$r/full-b",'--full-c',"$r/full-c",
    '--refresh-root',$r,'--schedule',"$r/times.txt",'--once',"$r/once")
python -B "$a/analyze.py" @inputs --out "$r/summary"
```

The CSV row number indexes `heads.npz`. The `head_mass` axes are CSV row, global layer, query head, calculation and span. The calculation axis is measured then rescored. The spans are record, number, code, first code token and the union of pages touched by that record. Mass is a fraction in the array and a percentage in the CSV. `page_counts` stores visibility at each record's first and last page. `full_counts` stores the number of full-history rows. The report contains no generated reasoning text or full output token lists.
