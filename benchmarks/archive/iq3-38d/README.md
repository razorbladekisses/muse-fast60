# 38d on GSQ-RCO IQ3_XXS

[38d](../../../src/iq3/profiles.json) and the control both run the same GSQ-RCO IQ3_XXS weights and compact DFlash2 draft on one 12 GB RTX 3060. The control uses the 38c runtime settings. Both allocate 1,048,576 positions and use Q4_0 global KV with Q8_0 sliding-window and draft caches. The longest real input tested was 262,144 tokens. Performance and accuracy at a filled 1M window remain untested.

## Timing and checks

Each cell is one measurement on the RTX 3060 at 170 W. Rates are in tokens per second. The table uses fresh prompts for prefill and separate restored prefixes for the two 73,728-token tasks. [Timing data and response hashes](results.csv) include output lengths, prompt counts and draft acceptance. Decode excludes the first token. The chat timings include reasoning.

| Workload | 38d | GSQ control |
|---|---:|---:|
| Cold prefill · 4,096 | 551.1 | 479.6 |
| Cold prefill · 16,384 | 545.9 | 468.8 |
| Cold prefill · 73,600 | 481.9 | 413.6 |
| Direct Python LRU · 215 | 126.3 | 110.8 |
| Direct Python LRU · 73,728 | 101.1 | 99.1 |
| Chat Python LRU · 212 | 118.0 | 105.7 |
| Chat topological sort · 177 | 95.1 (5/15 tests) | 89.6 (16/16 tests) |
| Chat lighthouse story · 176 | 48.4 | 47.9 |
| Chat train story · 178 | 47.6 | 47.6 |
| Code retrieval · 73,728 | 3/3 | 3/3 |
| Same lookup after switching to a short request and restoring | 3/3 | 3/3 |

Prefill improved by 15–17% across these three inputs. The small gaps on the 73K LRU task and the stories need more trials. Both short LRU responses passed their six generated unit tests, and both long LRU responses passed seven. The chat LRU responses passed seven tests for 38d and nine for the control. Each LRU implementation also passed 10,000 randomized operations against a reference cache at five capacities. These checks followed manual code review. The benchmark itself checks Python structure and never runs generated code.

The train and topological sort prompts were run after tuning the draft policy on the other two chat tasks. The 38d sort at seed 42 raised `KeyError` on a single edge. It initialized the adjacency map before discovering nodes from edges. Both responses handled all 65,536 directed graphs on four explicitly supplied nodes. The problem appeared when the caller omitted the node list. The timing includes the failed response.

Two additional 38d runs on the same topological sort prompt handled the single edge and the exhaustive four-node check. Each still failed one generated test. Seed 43 ran at 85.6 tok/s and passed 15/16 tests. Its test incorrectly expected a node leading into a cycle to remain blocked. Seed 44 ran at 93.9 tok/s and passed 17/18 tests. Its test required a particular ordering of unrelated nodes. Keep the seed 42 comparison separate from these follow-ups. Three samples cannot establish a coding success rate.

The retrieval fixture puts three station codes at 10%, 50% and 90% among competing records. The server saves 73,600 tokens, then restores that snapshot for each 128-token question. The Python branch includes the expected answer to the previous question. The repeat lookup is a cache consistency check on the same document. It adds no independent questions.

The debug checks compared all 26 key and value tensor prefixes byte for byte while moving from GPU to RAM, back to GPU and again to RAM. The attention outputs matched the mapped reference for a 64-token batch at 66,560 positions and an eight-token batch at 73,728. These checks cover cache consistency at those positions. Sparse selection can still omit evidence.

## Real inventory at 262,144 tokens

This comparison uses the published [IQ2 38c results](../iq2-38c/adaptive/README.md) as the reference. It changes both target weights and runtime. All 54 prompt hashes and generation limits match. The [per-request measurements](inventory.csv) use a fresh GSQ snapshot. Cold prefill took 653.10 seconds for 262,016 tokens at **401.19 tok/s**. On the 41 reasoning lookups, the median restore took 2.46 seconds and the remaining 128 tokens took 2.51 seconds.

| Reasoning lookups | 38d fields | 38c fields | 38d exact | 38c exact |
|---|---:|---:|---:|---:|
| Original five | 9/10 | 8/10 | 4/5 | 3/5 |
| 20 inventory questions | 23/28 | 28/28 | 15/20 | 20/20 |
| 16 two-part questions | 30/32 | 26/32 | 14/16 | 10/16 |
| **Total** | **62/70** | **62/70** | **33/41** | **33/41** |

Each profile solved all eight questions the other missed. These are related questions on a single synthetic document. The results cannot establish a general quality advantage. Scoring uses visible answers and preserves line order. The following checks are separate from the 41-question total.

| Other checks | GSQ 38d | IQ2 38c |
|---|---:|---:|
| Named codes, 192-token limit | 0/3 | 3/3 |
| Numbered codes | 6/6 | 6/6 |
| Correct lines across two 12-item lists | 18/24 | 21/24 |
| Original five, direct answers | 1/10 | 3/10 |
| Sum, direct / reasoning | 0/1 · 0/1 | 0/1 · 1/1 |
| Python LRU decode (tok/s) | 93.06 | 99.37 |
| Python LRU output tokens / decode seconds | 953 / 10.23 | 1,216 / 12.23 |
| 41 reasoning lookups, pooled decode (tok/s) | 57.62 | 65.03 |
| 41 reasoning lookups, output tokens / decode seconds | 4,708 / 80.99 | 5,450 / 83.18 |

The named lookup used up its 192 tokens before returning a final answer. With the same input and a 2,048-token allowance, 38d finished after 316 tokens and gave all three codes in order. The table keeps the original score to match the IQ2 limit.

The LRU answer passed all seven included tests and 10,000 independent operations. Its shorter output finished sooner despite the lower token rate. The 41 lookup rates include generated reasoning and answers. Timings exclude restore and prompt processing.

### Replaying the misses

The [full-attention recheck](recheck.csv) restored the identical GSQ prefix and raised the full-history span for generation to 2,048 tokens. Of the eight missed reasoning lookups, only one became exact. Three partial answers lost a correct field. Accuracy across this subset fell from 5/13 to 3/13 fields, and pooled decode fell from 58.86 to 35.07 tok/s with diagnostics enabled. The separate sum remained incorrect. Only misses were replayed. Both passes used the same sparse document prefill, so this test cannot distinguish errors introduced during prefill from errors in the model's answer.

## How it fits

The target's 2,565 MiB BF16 input embedding stays in mapped system memory. The server looks up the rows it needs for each batch. The output projection, all target transformer blocks and the draft blocks run on the GPU. The draft's selector tables stay on the CPU.

| Allocation reported by the server | GPU MiB | Mapped RAM MiB |
|---|---:|---:|
| Target | 9,465 | 2,565 |
| Draft | 917 | 197 |
| Global KV | 234 | 3,744 |
| Sliding-window and draft KV | 71 | — |

The table excludes the CUDA context, workspaces, recent rows and other runtime allocations. The 38d runs used only device 0.

## What changed

- The 13 global layers can keep the first 65,536 KV rows on the GPU in about 234 MiB. The long-context path reuses that allocation alongside the 8,192-row recent cache. The 1M backing store remains in system RAM.
- Whole 128-token prompt batches after the first 256 tokens use larger kernels while the history fits in that prefix. Short prompts, partial batches and long attention keep the 64-row limit. The question tail still uses batches of up to eight.
- Compatible IQ3_S, IQ2_S and IQ3_XXS projection pairs share activation quantization. The CUDA fixture checks their output against separate projections at widths 2, 7 and 8. Fused SwiGLU activation checks also cover widths 9, 15 and 16.
- Sampled requests at up to 65,536 positions start with seven DFlash2 proposals. They try 15 after eight rounds averaging at least six committed tokens. Three-proposal checks took about as long as seven here. Eligible greedy requests and longer sampled requests can still try three, seven or 15. The target verifies the draft at every width. The control and 38d can produce different tokens because their batch shapes and sampling paths differ.

The launcher's normal chat mode keeps low reasoning effort. For each story, the control and 38d returned identical text. Both stories opened with dialogue but exceeded the requested 900 words. The lighthouse story ran to 1,310 words and the train story to 1,394. Forced direct greedy writing repeated phrases on the lighthouse prompt, including in a separate run with the draft disabled. Those generations were excluded from speed claims. The LRU rate applies to that coding task alone.

## Reproduce

Use the [installation instructions](../../../INSTALL.md) to build the shared runtime. Stop any existing server on the test GPU and run each command separately from the repository root. Supply a new output directory each time. Use `--control` with a separate output directory to run the same workload with the older settings.

```powershell
python benchmarks/archive/iq3-38d/compare.py short --models $models --out "$env:TEMP\gsq-short"
python benchmarks/archive/iq3-38d/compare.py short --control --models $models --out "$env:TEMP\gsq-control-short"
python benchmarks/archive/iq3-38d/compare.py chat --models $models --out "$env:TEMP\gsq-chat"
python benchmarks/archive/iq3-38d/compare.py chat-extra --models $models --out "$env:TEMP\gsq-extra"
python benchmarks/archive/iq3-38d/compare.py long --models $models --out "$env:TEMP\gsq-long"
python benchmarks/archive/iq3-38d/compare.py inventory --models $models --out "$env:TEMP\gsq-inventory" --cache "$HOME\gsq-38d-cache"
python benchmarks/archive/iq3-38d/inventory.py --report "$env:TEMP\gsq-inventory\report.json"
python benchmarks/archive/iq3-38d/compare.py named --models $models --out "$env:TEMP\gsq-named" --cache "$HOME\gsq-38d-cache"
python benchmarks/archive/iq3-38d/compare.py recheck --models $models --out "$env:TEMP\gsq-recheck" --cache "$HOME\gsq-38d-cache" --misses "$env:TEMP\gsq-inventory\report.json"
```

The short suite uses the same direct response format and fixed-date prompt IDs as the [IQ2 LRU fixture](../iq2-decode/prompts.json). Both chat suites use the server's ordinary chat template, low reasoning effort, temperature 1.0, top-p 0.95, top-k 64, min-p 0 and seed 42 by default. They save the visible answers locally. Use `--seed 43` or `--seed 44` with `chat-extra` to sample again. The long suite uses seed 1701 for the document, greedy generation and a fresh temporary GSQ snapshot.

The inventory suite creates a separate 262,016-token snapshot or verifies and reuses a matching one. The remaining 128 tokens contain the question and padding. Keep the cache directory local, separate from IQ2 snapshots and outside the repository. Omit `--cache` for a single-use temporary snapshot.

Run `python benchmarks/archive/iq3-38d/inventory.py` without arguments to check the committed inventory results offline. Add `--out` with a new CSV path when validating a fresh report. The `named` and `recheck` commands reuse the saved inventory. They do not change its scores.
