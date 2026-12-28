# 38k-next on one RTX 3060

Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS with the mixed IQ2_S DFlash2 draft and the profile’s ngram-simple strategy. One RTX 3060 12 GB at 170 W ran all requests in sequence with a 1,048,576-token window. The 38k-next launcher selected the GPU for both draft selector tables and enabled its 34 automatic switches. This was a text-only run.

## Results

Rates are tokens per second. The first column is the nominal context size. Each saved llama.cpp source prefix leaves 8,192 tokens for the prompt and output.

| Context | Reused tokens | Prefill | Python | C++ | Prose | Paths per pass |
|---|---:|---:|---:|---:|---:|---|
| Empty | 0 | 457.21 | 94.82 | 76.54 | 39.49 | 3/3 twice, inline |
| 262K | 253,952 | 315.17 | 84.49 | 77.27 | 40.66 | 3/3 twice |
| 512K | 516,096 | 289.55 | 79.66 | 70.36 | 37.25 | 3/3 twice |
| 1M | 1,040,384 | 246.34 | 71.89 | 67.81 | 35.91 | 2/3 twice |

Prefill measures appending 4,096 source tokens in two passes. Each pass used a fresh server. The run did not time a full cold fill of the source corpus. Each request checked restored bytes, restored tokens, actual prefix hits and new prompt tokens. Initial slot restores took 10.11, 19.00 and 37.25 seconds at 262K, 512K and 1M. Subsequent restores took a median of 0.55, 1.23 and 2.59 seconds, respectively.

Decode uses generated tokens after the first divided by server decode time, including any reasoning. Model loading, slot restore and prompt processing are excluded. Python pools two passes over LRU, interval merging, topological sorting and streaming log aggregation. Each context has one C++ response implementing a GGUF inspector and one prose explanation of inference. Natural completion alone does not establish correctness or compliance with the requested length.

## Checks

- All 32 Python responses ended naturally. They contained the expected API names and tests and passed static syntax checks. Generated code was not executed. The two fresh servers produced identical token IDs on 7 of 16 paired Python prompts, despite using temperature zero and seed 2345.
- Across 32 Python responses, 36,663 timed tokens took 452.314 seconds, or **81.06 tok/s**. Draft acceptance was 57.02%. At 1M, processing the short question itself averaged 4.60 seconds per Python request before decode.
- The 1M prompt asked for the file containing `common_grammar`. Both passes returned `common/json-schema-to-grammar.h`. The supplied source contains six exact occurrences, all in `common/common.h`. Each of the nine long-context lookup targets had a unique matching file. Repeats used the same probes.
- All 48 answers ended naturally. The other eight requests were prefill probes set to stop after one generated token. All four C++ answers contained a main function. The prose answers contained about 1,585, 2,462, 2,444 and 1,843 words in context order, including headings and code. The count excludes separate reasoning.
- Peak sampled GPU memory was 11,829 MiB. The server reported 53/53 target layers and 6/6 draft layers offloaded to CUDA0. The long-context cache is partly host-backed.

## Reproduce

Run from the repository root on Windows. Set `MODELS` to the Muse model directory and `CACHE` to the FastPP fixture root containing `kv`, `38f` and `remaining38f`. Use a new output folder for a new run. The launcher verifies the model headers and runtime. The benchmark reads the snapshots without writing into the fixture directory.

```powershell
$gpu = (nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader).Trim()
python -B benchmarks/iq3-38k-next/run.py --device $gpu --models $env:MODELS --cache-root $env:CACHE --out $env:RESULTS
python -B benchmarks/iq3-38k-next/report.py $env:RESULTS
```

[Context summary](summary.csv) · [Individual passes](passes.csv) · [Request timings](requests.csv) · [Shared Python prompts](../iq3-38i/suite.py) · [C++ and prose prompts](continuations.json)
