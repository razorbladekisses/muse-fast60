# 38c adaptive refresh at 262,144 tokens

**Adaptive refresh recovered 18 additional fields across 41 reasoning questions.** It retained every field the original schedule got right. See the [trace of four earlier misses](../attention/README.md).

[Per-question results](results/paired.csv) · [Summary](results/summary.json) · [Reproduce](#reproduce) · [Original 38c](../README.md)

The default combines page priority and targeted full reads. Use `--adaptive-refresh off` for the original schedule. Both used the same IQ2_XS target and compact DFlash2 draft in a 1,048,576-token window.

## All reasoning lookups

| 41 questions | Fields | Exact answers | Extra full reads | Decode (tok/s) | Generation time |
|:--|--:|--:|--:|--:|--:|
| Original 38c | 44/70 | 18/41 | 0 | 68.94 | 102.61 s |
| Page priority alone | 62/70 | 33/41 | 0 | 65.99 | 82.27 s |
| Page priority and targeted reads | 62/70 | 33/41 | 7 | 65.03 | 83.18 s |

Each lookup counts once. Totals exclude the separate sum, direct answers, long lists and replays. Adaptive 38c generated 5,450 tokens versus 7,115 originally, which explains the shorter generation time despite lower throughput.

## Retrieval

| Two-part questions | Original 38c | Adaptive 38c |
|:--|--:|--:|
| Correct fields | 21/32 | 26/32 |
| Completely correct answers | 6/16 | 10/16 |
| Access codes in reverse visit order | 5/8 | 6/8 |
| Stock quantities from two records | 9/12 | 11/12 |
| Code and quantity in the requested order | 7/12 | 9/12 |

These 16 questions used [32 separate records](questions.py) drawn with seed 318166 after the timing rule was chosen. Adaptive 38c recovered five more fields while keeping all 21 originally correct fields. The other 25 questions informed development. All three sets use **one synthetic inventory**, so the results cannot establish accuracy on arbitrary documents, paraphrased evidence or complex reasoning.

| Earlier inventory tasks | Original 38c | Adaptive 38c |
|:--|--:|--:|
| Original hard questions with reasoning | 4/10 | 8/10 |
| Completely correct hard answers | 0/5 | 3/5 |
| Same hard fields, direct answers | 3/10 | 3/10 |
| 20 inventory questions with reasoning | 19/28 | 28/28 |
| Completely correct answers on those 20 | 12/20 | 20/20 |
| Choose one of two stations | 9/12 | 12/12 |
| Codes in route order | 6/8 | 8/8 |
| Stock quantities | 4/8 | 8/8 |
| Two-record sum, direct / reasoning | 0/1 · 1/1 | 0/1 · 1/1 |
| Named / numbered codes | 3/3 · 6/6 | 3/3 · 6/6 |
| Correct lines in two 12-item lists | 20/24 | 21/24 |
| Perfect 12-item lists | 0/2 | 0/2 |

The three station and stock rows break down the 28 fields from seed 914753. Those 20 questions helped choose the final timing policy. On the original tasks, 38c recovered stations 1875, 7310 and 11700 and the red count for bin 16611. It still missed station 15805 and the red count for bin 2772. Verify important extracted values against the source, especially with direct answers or long lists.

## Decode speed

| Workload | Original 38c (tok/s) | Adaptive 38c (tok/s) | Output or total decode time |
|:--|--:|--:|:--|
| Python LRU, complete | 99.71 | 99.37 | Same 1,216 output tokens |
| Prose, complete | 35.34 | 35.47 | Same 2,973 output tokens |
| Python LRU, first 512 | 84.89 | 84.82 | Median of three runs per mode |
| Prose, first 512 | 33.00 | 32.89 | Median of three runs per mode |
| 16 two-part questions | 66.64 | 64.11 | 37.80 s → 39.17 s |
| 20 earlier questions | 70.13 | 66.47 | 45.66 s → 33.57 s |
| Five original hard questions | 70.65 | 63.86 | 19.15 s → 10.45 s |
| Named codes | 61.14 | 62.26 | 1.91 s → 1.88 s |

For each workload, all six fixed-length runs produced a single token digest. The complete programs parsed as Python and declared the requested methods and eight tests. The harness did not execute generated code. The complete story and Python runs used no extra checks or prioritized pages. A 512-token excerpt measures a different mix of tokens from a complete answer.

| Retrieval workload | Generated tokens | Median decode per question | Total time including input preparation |
|:--|--:|--:|--:|
| 16 two-part questions | 2,535 → 2,527 | 1.77 → 1.61 s | 116.10 → 117.14 s |
| 20 earlier questions | 3,222 → 2,251 | 1.62 → 1.61 s | 142.59 → 130.71 s |
| Five original hard questions | 1,358 → 672 | 2.87 → 1.92 s | 43.22 → 35.11 s |

Arrows show original → adaptive. Ten of the 20 earlier questions finished decoding sooner. A few shorter answers account for most of the time saved. Totals exclude server startup, benchmark setup and unrelated HTTP overhead.

## Which change helped?

The original schedule already rereads the full global history periodically. The table reports **fields correct · pooled decode tok/s**. Each control changes the indicated feature while keeping the model, inputs and answer allowance fixed.

| Schedule | Five original hard questions | 20 earlier questions |
|:--|--:|--:|
| Original 38c | 4/10 · 70.65 | 19/28 · 70.13 |
| Twice as frequent periodic reads | 5/10 · 68.62 | 20/28 · 66.88 |
| Targeted full reads alone | 4/10 · 70.01 | 19/28 · 69.52 |
| Page priority alone | 7/10 · 67.93 | 28/28 · 66.93 |
| Page priority and targeted reads | 8/10 · 63.86 | 28/28 · 66.47 |

| 16 two-part questions | Fields | Exact answers | Extra full reads | Decode (tok/s) |
|:--|--:|--:|--:|--:|
| Original 38c | 21/32 | 6/16 | 0 | 66.64 |
| Page priority alone | 27/32 | 11/16 | 0 | 64.65 |
| Priority and early reads | 26/32 | 10/16 | 15 | 62.09 |
| Priority and reads at the value boundary | 26/32 | 10/16 | 2 | 64.11 |

**Page priority accounts for most of the gain.** The extra read recovered the red count in `credential_and_count`. It also cost one correct code in `challenge_reverse_02`. Across the 10, 28 and 32 fields above, page priority alone and the combined policy each got 62 of 70. The two policies missed different details. Choose `--adaptive-refresh pages` to skip the targeted full reads while retaining priority and periodic reads.

The early-read control can look up to two tokens ahead. On the 16 two-part questions, waiting for the complete label reduced extra reads from 15 to 2 while preserving the same correct fields. The combined policy keeps this stricter timing by default. The runner exposes `--adaptive-refresh early` for this comparison.

Index construction on the 37 main requests took a median 3.33 ms and a maximum 4.24 ms. The CUDA trace observed the question on all 13 global layers. Priority counts are pages submitted to selection. An extra full read counts one successfully evaluated verification batch that would otherwise have been sparse. Each batch can process multiple candidate tokens.

## Installed build checks

The [cross-check](results/crosscheck.json) compared both policies on the same 88,181-token C++ document.

| Code retrieval | Original 38c | Adaptive 38c |
|:--|--:|--:|
| Original source questions | 8/8 | 8/8 |
| Additional source questions | 10/10 | 10/10 |

All 16 replies to the repeated inventory lists and direct prompts matched the first pass token for token. The original and adaptive policies decoded the lists at 31.39 and 31.89 tok/s, respectively. The five direct prompts ran at 15.42 and 15.38 tok/s. These short answers spend a large share of their time on the initial full-attention steps.

## How it works

1. **Find potentially ambiguous records once.** On the first eligible decode step, the server compares the final 64 prompt tokens to the document before the last 128 tokens. It keeps rare matches (at most eight occurrences). A repeated label is a warning sign if it occurs at least eight times with at least four different next tokens. Two linear passes build a small index. Its working tables are bounded by the query length and the occurrence cap.
2. **Keep the right pages available.** A unique key followed by a repeated two-token context can identify both the key and the first varying value. Start with three-token keys and allow longer keys, up to eight tokens, when a tokenizer splits an identifier more finely. CUDA increases the page-selection priority of up to 12 distinct 256-token pages, once per eligible layer. These pages compete inside the normal sparse budget. The attention logits and saved K/V rows stay unchanged.
3. **Read all history when copying a risky value.** If the committed output matches a source passage leading into an ambiguous value, the next otherwise sparse verification batch can use full global attention. The default waits for the complete label immediately before the value. The experimental early-read control can trigger up to two tokens sooner if the batch is wide enough. Draft guesses never enter the index or the match.
4. **Return to sparse attention.** The controller permits up to two extra checks per rolling 128 generated tokens, at least 24 tokens apart. It charges successful overrides only and remembers the source boundary. A new request or rollback resets per-request state. Early full attention and the existing periodic checks stay in place.

The [IQ2 patch](../../../../src/iq2/muse.patch) contains `tools/server/dense-refresh.h`, the server callback and the CUDA implementation in `fattn.cu` and `dense-evidence.cuh`. No model, tokenizer, weight or saved KV conversion is required. The controller has no vocabulary strings, question templates, target answers, station numbers or layer numbers. Vocabulary splitting and phrasing still affect exact matches.

The recorded 38c profile activates above 65,536 prompt tokens on eligible, single-slot text requests with context shifting disabled. It preserves full reads over the question, full batches through the first eight generated tokens and the [existing 24,576 or 32,768-row policy](../README.md). The normal interval is 128 committed tokens, falling to 64 when speculation makes little progress. Targeted checks leave the periodic schedule intact. A full global read still uses the existing cached rows, including any information lost during sparse prefill or Q4_0 quantization. Sparse inference can change model outputs.

## Portability

The same code runs on Muse's mapped global KV and on compatible GPU-resident grouped-query attention. [The resident launcher](../../../../src/resident.py) leaves adaptive refresh opt-in. The controller can work without speculative decoding. The CUDA path still needs compatible layouts and an eligible attention kernel. It does not convert unrelated architectures or make a Muse draft usable with another model. See [resident requirements](../README.md#portability).

The scores here are for Muse only. Validate each additional model and tokenizer on its own prompts. The saved KV prefix is model- and layout-specific.

## Measurement details

- Hardware and runtime were held fixed. One RTX 3060 12 GB at its existing 170 W limit ran both target and draft. Each server exited before the next started. See [session times](results/sessions.json) and [request records with library and model hashes](results/runs.json).
- Each inventory request reused 262,016 tokens and added 128. Median prompt processing time for the 37 main questions was 2.51 seconds.
- Greedy decoding used temperature zero, seed 2345 for retrieval and 42 for [generation](../../iq2-38a-long/followup.py). On the reasoning inventory questions the launcher used low effort with a configured reasoning budget of 96 and a total generation limit of 2,048 tokens. [Scoring](../heldout.py) counts only visible lines in order. Missing lines fail their fields. Extra lines fail exact-answer scoring. A separate sum is reported independently. Earlier named and numbered tests retain their code-presence rule.
- Rates exclude input preparation and the first generated token. Complete runs allowed 4,096 tokens for Python and 6,144 for prose. The three 512-token pairs ran without tracing in off/on, on/off, off/on order.
- All 26 reasoning answers reproduced their output hashes and field scores with tracing disabled.

## Reproduce

Follow the [replay guide](../replay.md) to set `$models`, `$key`, `$device` and `$cache` and prepare the inventory. Use a fresh output directory.

```powershell
$adaptive = 'benchmarks/archive/iq2-38c/adaptive'
$out = Join-Path $HOME 'muse-38c-adaptive'
$common = @('--models', $models, '--key-file', $key, '--device', $device, '--cache', $cache)
python -B "$adaptive/run.py" @common --out $out
python -B "$adaptive/report.py" --data "$out/results"
```

The full runner collects 21 sequential trials. For the two retrieval runs alone, use `--only quality-off quality-on` with another fresh `--out` directory. To repeat only the 16 two-part questions, use `--only challenge-off challenge-on`. Partial runs store individual request files. The combined report requires all trials.

For the optional cross-check, prepare the source questions as well. Set `$clean` to the unmodified llama.cpp `88405c1af` source.

```powershell
python -B "$adaptive/crosscheck.py" --run @common --source $clean --collect $out --data "$out/results"
```

Check the published reports and Python tests offline. These commands require no model, GPU or cached prefix.

```powershell
python -B "$adaptive/report.py"
python -B "$adaptive/crosscheck.py"
python -B -m unittest discover -s benchmarks/archive/iq2-38c/tests
```

[Native tests](../tests/check_native.py) also cover the controller, page selection and CUDA attention. [Trigger tests](../tests/test_refresh.cpp) include altered token IDs, split identifiers, draft contamination, repeated records, retries, budget limits and rollback.
