# IQ2 38c compared with 38b

This report covers the original 38c schedule (`--adaptive-refresh off`). For the current default, see [adaptive refresh](adaptive/README.md) and [262K Python decode](../iq2-decode/README.md#python-at-262144-tokens).

[Results by task](results/comparison.csv) · [All records](results/README.md) · [Reproduce](replay.md) · [Glimmer Turbo review](turbo-review.md)

One RTX 3060 12 GB at a 170 W limit, i5-14400F, 48 GB DDR4-3200, Windows x64, CUDA 13.2. The server used one text-only slot, IQ2_XS, a mixed IQ2_S DFlash2 draft, a batch of 128, microbatches of 64 and a **1,048,576-token allocation**. All 52 target layers, the output head and all five draft blocks ran on the RTX. Global Q4_0 KV used mapped RAM. Sliding-window and draft KV used Q8_0. One server ran at a time. No 38c input exceeded 262,144 tokens.

## Speed with identical input tokens

| Task | 38b tok/s | 38c tok/s | 38b → 38c output tokens | 38b → 38c decode seconds |
|---|---:|---:|---:|---:|
| Cold prefill, competing inventory | 444.21 | 442.41 | — | — |
| Named codes, warm prefix | 32.89 | 60.55 | 117 → 118 | 3.53 → 1.93 |
| Lighthouse story, complete | 19.98 | **35.75** | 1,540 → 2,973 | 77.01 → 83.14 |
| Python LRU, complete | 44.72 | **100.46** | 1,630 → 1,216 | 36.43 → 12.09 |
| Lighthouse story, fixed cap | 19.40 | 33.31 | 512 → 512 | 26.34 → 15.34 |
| Python LRU, fixed cap | 38.98 | 86.34 | 512 → 512 | 13.11 → 5.92 |

Each request reused 262,016 real tokens and processed 128 new tokens. Both profiles used the same inputs, seed and output limit. Decode timing excludes the first token. Only the code lookup used reasoning. Both complete generation tasks ended naturally.

Both launchers enabled n-gram reuse and DFlash2. [Per-request counters](results/drafts.json) show zero n-gram proposals for the complete story, LRU and named-code tasks on either profile. DFlash2 accepted 932 of 4,249 proposals on 38b prose and 1,679 of 7,207 on 38c. LRU acceptance was 1,344 of 1,995 on 38b and 1,058 of 1,971 on 38c. Accepting a smaller share of a wider draft can still be faster when each verification step reads fewer historical rows.

**Throughput and completion time differ.** The 38c story was longer and took 6.13 seconds more to finish. Both stories opened with narration despite a request for dialogue. A 900-word target yielded 1,197 words on 38b and 2,245 on 38c. Neither is an instruction-following success. Both Python outputs contained Markdown fences. After manual review and removing the outer fences, both passed their own unit tests (12 and 8) and [10,000 independent operations each](results/lru-check.json) at capacities 1, 2, 5, 13 and 32. The checker compared values, deletion and eviction to a reference map and recency list with seed 731302.

**Same-build control.** The main comparison uses the installed 38b and 38c builds. Running 38b with the [same server and DLLs as 38c](results/same-build.json) gave 19.96 tok/s for prose and 45.07 for LRU. 27 of 27 output token sequences matched the earlier 38b run. Both fixed-cap rows used this shared build. The [earlier development runs](results/repeats.json) include a 38c story truncated at 2,560 tokens. It is excluded from the complete-response rows. The 6,144-token cap allowed that story to end. Small rate differences can reflect clocks, thermals and normal run-to-run variation.

## Retrieval and answer quality

| Task | 38b | 38c |
|---|---:|---:|
| Named codes, competing inventory | 3/3 | 3/3 |
| Numbered codes, two three-item lists | 6/6 | 6/6 |
| Perfect three-item lists | 2/2 | 2/2 |
| Correct lines in two twelve-item lists | 19/24 | 20/24 |
| Perfect twelve-item lists | 0/2 | 0/2 |
| New inventory fields, direct answer | 3/10 | 3/10 |
| New inventory fields, reasoning allowed | 3/10 | 4/10 |
| Two-record sum, direct answer | 0/1 | 0/1 |
| Two-record sum, reasoning allowed | 0/1 | 1/1 |
| Original C++ questions over 88,181 source tokens | 8/8 | 8/8 |
| Additional C++ questions on the same files | 10/10 | 10/10 |

The [inventory questions](heldout.py) require matching [visible lines](results/visible-lines.json) in order. With reasoning, 38c gained two fields but missed an indirect lookup that 38b answered correctly. The [38a control](../iq2-38a-long/README.md) used a different KV precision and was evaluated separately.

### CUDA attention on the four missed station codes

The [kernel trace](attention/README.md) shows why full attention recovered only station 11700. A single full verification batch also recovered it, but its timing was chosen after observing the error.

### Further source questions

The [ten extra questions](audit_questions.py) cover aliases, defaults, state changes, missing error handling, sampler selection and multi-field answers. Both profiles used identical libraries. The [audit](results/code-audit.json) requires every field to match after normalizing whitespace and outer backticks.

These small trials cover two documents. They cannot establish broad accuracy, full-attention equivalence or retrieval at 512K or 1M. For exact extraction, verify returned facts against the source. 38b read all global rows on 374 of 395 committed decode positions after the first token across the three station prompts. Three wide verification batches used the 32,768-row prefill budget for the other 21 positions.

### More full attention at the start of an answer

The [20-request comparison](results/initial48.json) varied the initial full-attention span. Both schedules switch at verification boundaries. Story and LRU requests had a 512-token cap.

| Initial full attention | Long lists | Fields with reasoning | Sum | New C++ | Prose tok/s | LRU tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 8 tokens, Muse default | 20/24 | 4/10 | 1/1 | 10/10 | 33.31 | 86.34 |
| 48 tokens, comparison | 20/24 | 4/10 | 0/1 | 10/10 | 36.28 | 70.62 |

We kept the eight-token setting for Muse. The longer span still missed the indirect station lookup, lost the correct sum and reduced LRU throughput by 18%. Its prose rate was higher in this single capped run. Only the separate Qwen probe benefited on its location check.

## Cold prefill and question latency

| Operation | 38b | 38c |
|---|---:|---:|
| Cold prefill, 262,144 tokens | 590.14 s | 592.54 s |
| Uncached tail, 128 tokens, median of 19 | 2.07 s | 2.52 s |

Processing the question took about 0.45 seconds longer on 38c. The [38c cold run](results/cold.json) matched all 118 answer tokens from the warm run and decoded at 64.22 tok/s. The [38b cold reference](../iq2-38a-long/retrieval.csv) used the same input token hash. Measure prefill with a cold request because processing a prefix separately can change attention at the boundary.

## Empty cache

[Short records](results/short.json) use the [38b prompt hashes and limits](../iq2-decode/38b.md). All requests started with an empty slot. Visible text matched for 7 of seven decode tasks. The three short stories used an intentional 1,024-token cap.

| Workload | 38b tok/s | 38c tok/s |
|---|---:|---:|
| Python, pooled | 96.35 | 96.50 |
| Prose, median | 51.04 | 51.28 |
| LRU | 126.24 | 126.72 |
| Prefill 16,384 | 550.6 | 555.9 |
| Prefill 42,165 | 518.7 | 521.8 |
| Prefill 168,561 | 449.4 | 452.0 |

## How 38c works

1. **Read the question.** For long text requests the server processes the last 128 uncached prompt positions in chunks of at most eight. Those positions use full global attention. Like 38b, the earlier document uses sparse attention after 65,536 tokens, selecting 32,768 global rows per layer.
2. **Score pages.** A CUDA kernel ranks 256-token pages per layer using masked, normalized attention over the final 64 prompt positions. It retains peaks across positions and heads, reuses staged keys and recomputes scores per request.
3. **Keep evidence available.** 38c starts with full attention through the first eight committed answer tokens, switching at a verifier boundary. The usual sparse budget is 24,576 rows. It includes the first 4,096 rows, the latest 8,192 and a historical selection. The question scores reserve 75% of the remaining page slots. The current queries select the rest. Up to 16,384 older rows per layer can be cached in VRAM in addition to recent rows. A miss can use the mapped cache.
4. **Refresh.** A full-attention verification step runs every 128 committed tokens. If eight speculative rounds commit fewer than 20 tokens in total, the sparse budget widens to 32,768 rows and the refresh interval falls to 64. At 28 or more commits in a later eight-round window it narrows again. The original question ranking remains available.
5. **Tune speculation.** DFlash2 starts with seven proposals. Poor acceptance can trigger a three-proposal probe. Repeated high acceptance can promote a 15-proposal tree on eligible long greedy requests. The controller measures cost per committed token and can back off. Short prompts keep the existing verifier size. The optional draft history index stayed off after a paired trial.

The [staged-key experiment](results/staging.json) matched all 14 generated token hashes and all 26 logged page selections with reuse toggled. Each of three relevant pages appeared in all 26 checks. In the traced trial, median 128-token tail time for six inventory requests fell from 2.885 to 2.512 seconds. Direct numerical checks compared attention over the **same selected rows** for 4, 8 and 16 verifier positions. They do not test the effect of omitting pages. The native score checks covered six layouts with maximum absolute error below 0.0000003. Staged and unstaged scorers agreed bit for bit in the Q4_0 and Q8_0 planner tests.

## Portability

The server phase callback, refresh schedule, page scorer and evidence tracking are shared. The [resident launcher](../../../src/resident.py) configures other text GGUF models independently. The resident CUDA path compacts selected K/V and the original mask on the GPU and calls normal flash attention. It checks layout, single-sequence masks, device placement, head dimensions of 64, 128 or 256, one to eight queries and compatible Q4_0, Q8_0 or F16 KV tensors. Ineligible operations use their ordinary path. The mapped-host kernels and DFlash2 tree are specific to compatible layouts and drafts.

The break-even point depends on the model and hardware. In an early test, forcing selection at 16,384 tokens reduced Qwen decode from 74.98 to 69.56 tok/s. At 73,728 tokens full and sparse ran at 49.11 and 49.35 tok/s. The launcher keeps ordinary attention at short inputs. These development measurements used different initial spans from the release example.

A [separate Qwen3.5-4B Q4_K_M probe](results/portable.json) used a real 131,072-token inventory with a code in the middle, Q8_0 resident KV and no draft. Eight GQA layers were eligible. The remaining recurrent layers stayed unchanged. With the 38c release libraries, full attention ran at **35.95 tok/s** and full attention for the first 48 answer tokens followed by sparse generation ran at **41.92 tok/s**. Both returned the code and mentioned both surrounding record numbers.

In the earlier sweep, switching after eight tokens gave 52.06 tok/s but changed 4799 and 4800 to 479 and 480. Raising the selection to 65,536 rows still missed the positions. A 48-token start recovered them at 41.55 tok/s versus 35.98 for full attention. This setting is specific to the [portable example](portable_probe.py). It was selected on this fixture, so the result is a compatibility and sensitivity check. It is insufficient to choose a default for other dense models.
