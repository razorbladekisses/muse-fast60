# 38i vs 38f-fastpp on the README workloads

[README](../../../README.md#38i) · [Benchmark index](../../README.md) · [Per-run comparison](comparison.csv)

Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS and the mixed IQ2_S DFlash2 draft ran on one RTX 3060 12 GB at 170 W. All requests ran sequentially with a 1,048,576-token window. The 38f-fastpp reference uses the archived full responses. Only 38i was executed in this retest.

## 38i pooled results

| Context | Prefill | Python | C++ | Prose | Java | Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 535.54 | 118.06 | 139.64 | 48.73 | 168.77 | 3/3 (inline excerpts) |
| 262K | 339.91 | 101.05 | 90.88 | 37.97 | 134.45 | 3/3 |
| 512K | 311.04 | 90.04 | 80.42 | 36.01 | 123.08 | 3/3 |
| 1M | 263.82 | 76.14 | 76.86 | 36.26 | 102.28 | 2/3 |

Rates are in tokens per second. Each rate pools the timed tokens and elapsed server time of two runs. The retrieval score is the number of exact paths per run. Both runs scored the same at every depth. All 32 decode answers and eight lookup responses ended naturally. The eight prefill requests had a one-token output cap. The two runs produced identical token IDs on 16 of the 16 decode prompt pairs. Of the 16 answers from the original-order 38i run, 3 had the same text as the saved 38f-fastpp reply.

The two repetitions differed in speed by at most 1.9% across the 16 decode cells. The historical 38f-fastpp comparison has one sample per cell, so small leads are uncertain. The clearest gains included empty C++ and Python at 262K and 1M. At 512K, Python and prose trailed the reference.

At 1M, the Python rate rose from 65.16 to 76.14 tok/s, while the answer grew from 1,512 to 1,833 tokens. The mean decode duration went from 23.19 seconds to 24.06 seconds. More tokens per second need not mean a shorter wait for a full response.

## 38f-fastpp reference

| Context | Prefill | Python | C++ | Prose | Java | Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 541.30 | 117.55 | 128.78 | 48.39 | 165.09 | 3/3 (inline excerpts) |
| 262K | 333.22 | 91.86 | 87.63 | 35.09 | 130.78 | 3/3 |
| 512K | 270.12 | 98.09 | 78.99 | 36.93 | 118.18 | 3/3 |
| 1M | 226.13 | 65.16 | 76.38 | 34.92 | 98.12 | 2/3 |

The reference used one [complete answer](../../decode/38f-fastpp-full.csv) per decode task and depth. [Prefill](../../prefill/38f-fastpp.csv) and [retrieval](../../retrieval/38f-fastpp.csv) were measured separately. The [comparison file](comparison.csv) shows both 38i measurements separately. The original-order column preserves the Python, C++, prose, Java sequence at each depth. The repeat combines the targeted measurements made first with the remaining cells completed afterward. The earlier GGUF-inspector replay and an attempt interrupted by another GPU workload are excluded from these tables.

## Why earlier numbers differ

The separate GGUF-inspector test reproduced 85.49 tok/s at empty context and delivered 5.45 timed tokens per verification round. The README C++17 LRU task delivered 9.38 per round and 139.64 tok/s. Both the prompt and the reasoning configuration changed. The earlier prose task asked about the supplied repository. The README asks for a general explanation and a worked example. The [earlier Python benchmark](../README.md) pooled four tasks. The README uses only the Python LRU task. The Java task is a complete Java 8 EmployeeDTO class with 15 fields and 30 accessors.

## How to read the measurements

- **Decode** uses the [four original prompts](../../decode/38f-fastpp-prompts.json), temperature zero, seed 42, reasoning off, zero reasoning budget and an explicit assistant-to-user header. The response limit is 32,768 tokens or the remaining context minus 32 tokens, whichever is smaller. The server times all generated tokens after the first. Slot restore and prompt processing are excluded.
- **Prefill** measures 4,096 new llama.cpp source tokens. The empty slot starts at the first token. With a restored prefix the appended block starts at source offset 8,192. This is incremental prefill. Loading the entire history from scratch was outside this run.
- **Retrieval** asks for the same three file paths twice at each depth. The empty request uses inline excerpts and allows 2,048 output tokens. The three loaded contexts allow 128. Both prefill and retrieval keep the original seed 2345, temperature zero and 96-token reasoning budget. The rendered prompts were compared with the archived inputs.
- **Context** labels refer to 0, 253,952, 516,096 and 1,040,384 cached tokens. Each long request checked the bytes read, restored tokens, actual cache hits and new prompt length. The three existing KV files were read without writing to them.
- **Hardware** peaked at 11,617 MiB of sampled GPU memory. Both the target and draft used CUDA0. Another workload briefly occupied the GPU before the benchmark. No interrupted result is included.
- **Checks** cover natural stopping, repeated sequences and code structure. Generated programs were not run. The presence of tests and method names does not determine functional correctness.

## Retrieval detail

At 1M the middle identifier was `common_grammar`. The model gave `common/json-schema-to-grammar.h` where the archived source contains the identifier in `common/common.h`. The other two paths were correct. This is a repeated lookup of three identifiers, a narrow check of long-context retrieval.

## Original-order pass

| Context | Prefill | Python | C++ | Prose | Java | Retrieval |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 533.97 | 118.01 | 139.88 | 48.64 | 168.39 | 3/3 (inline excerpts) |
| 262K | 340.69 | 100.35 | 90.85 | 37.95 | 134.19 | 3/3 |
| 512K | 313.56 | 89.99 | 80.59 | 36.21 | 123.75 | 3/3 |
| 1M | 264.44 | 76.88 | 77.02 | 36.46 | 101.75 | 2/3 |

[Pooled rates](summary.csv) · [Per-request checks](measurements.csv) · [Draft acceptance and latency](rounds.csv) · [Earlier four-task Python results](../README.md)
