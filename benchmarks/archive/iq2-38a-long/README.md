# Muse IQ2 1M · 38b long-context results

**38b-sparse recovered all nine codes across three real inventories.** The 1M run left as little as 126 MiB free on the RTX 3060. The GPU briefly reported thermal throttling during the 512K test. Power was limited to 170 W.

The default 38b profile uses question mode. Its [262K trace](../iq2-38c/attention/README.md) shows that wider verification batches can still select pages. Only the earlier 38b-sparse profile ran the 512K and 1M inventory tests. [Short benchmarks](../iq2-decode/38b.md) cover inputs up to 168,561 tokens.

## Real prompts

| Mode | Input tokens | Prefill tok/s | Prefill time | Answer tok/s | Output tokens | Codes | Exact lines |
|---|---:|---:|---:|---:|---:|---:|---|
| **38b** | 262,144 | 442.8 | 9m 52s | 30.4 | 127 | 3/3 | Yes |
| 38b-sparse | 262,144 | 414.3 | 10m 33s | 76.6 | 85 | 3/3 | Yes |
| 38b-sparse | 524,288 | 402.9 | 21m 41s | 88.7 | 82 | 3/3 | Yes |
| 38b-sparse | 1,048,320 | 389.0 | 44m 55s | 74.8 | 84 | 3/3 | Yes |

Answer speed includes reasoning. At 262K, 512K and 1M, 38b-sparse accepted 68 of 112, 91 and 105 proposals respectively. These short replies are poor predictors of writing speed. Page tracing added synchronization to the first two answer steps.

### 38b at 262,144 tokens

The [38b run](38b/standard-262144.json) used the same input tokens as 38b-sparse. Its answer took 4.15 seconds including reasoning.

#### Why the last 128 tokens run more slowly

The server processes most of the document in batches of up to 64. Above 65,536 rows, the global layers select 32,768 rows during that phase. For the last 128 positions the server switches to batches of eight and reads the full global history. This tail accounts for 0.049% of the input.

| 262K inventory | First 262,016 tokens | Last 128 tokens | Tail tok/s | Overall tok/s |
|---|---:|---:|---:|---:|
| Standard | 590.15 s | 1.89 s | 67.7 | 442.8 |
| Competing codes | 588.27 s | 1.87 s | 68.5 | 444.2 |

The [segment timings](38b/segments.csv) subtract the rounded 262,016-token progress time from the final prompt time. The tail estimate includes the switch and checkpoint overhead. The 71.3 tok/s simulated prefill measures a 128-token append to an already populated cache.

#### Fixed-length follow-ups

For each writing and code follow-up, the server branched from the same retrieval answer. It removed a small amount of filler before the final 128 inventory tokens so the input stayed at 262,144 tokens. The prose output did not enter the LRU prompt. The earlier 38b-sparse follow-ups were chained on the competing-code inventory. Their context lengths and inputs differ, so the two sets do not give a controlled speed ratio.

| Follow-up | Input tokens | Reused | Generated | Decode tok/s | Stop |
|---|---:|---:|---:|---:|---|
| Lighthouse story | 262,144 | 261,375 | 2,560 | 21.51 | limit |
| Python LRU | 262,144 | 261,502 | 1,894 | 51.30 | eos |

The follow-ups started directly in the answer channel with reasoning off. The LRU code passed the Python syntax check after removal of outer Markdown fences. The benchmark did not execute it. The 38b tests on this page stop at 262,144 input tokens. The server retains its 1M window.

### Competing codes and continuous writing

For the harder prompt, every fifth inventory record became an unrelated station with its own code. Both inputs contained 262,144 tokens. [Request records](retrieval.csv) show 414.3 tok/s for the standard inventory (seed 611, v3) and 421.1 and 422.1 tok/s for the competing inventory (seed 1701, v3 and v4). The comparison below uses the v4 retry. These are individual runs. The initial 38b-sparse run selected the three relevant pages in just 7, 7 and 8 of 26 layer checks. It used all 192 tokens before giving a visible answer. We repeated the same tokenized prompt with four modes to separate answer length from page selection.

| Mode | Cold prefill tok/s | 192 total | Up to 2,048 total | Direct | Station codes present | Exact station lists | Page hits per depot |
|---|---:|---|---|---|---:|---:|---|
| 38a control | 174.7 | 3/3 exact (108, end) | 3/3 exact (108, end) | 3/3 exact (17, end) | 6/6 | 2/2 | All in decode |
| 38b-sparse | 422.1 | No answer (192, limit) | 0/3 (1000, end) | 0/3 (18, end) | 0/6 | 0/2 | 7, 7, 8 of 26 |
| Recall | 410.3 | No answer (192, limit) | 3/3 exact (443, end) | 3/3 (37, end) | 4/6 | 0/2 | 26, 26, 26 of 26 |
| 38b (question) | 444.2 | 3/3 exact (117, end) | 3/3 exact (117, end) | 3/3 (37, end) | 6/6 | 2/2 | All in decode |

Parentheses give total generated tokens and the stopping condition. “Exact” requires all three codes, in order, one per line. The direct column starts in the final answer channel. The station column counts individual codes recovered over two other direct questions about ordinary numbered records. Page hits count the first two generation steps across all 13 global layers. The method and the prompt hashes are below.

The original 38b-sparse selector produced the same first 192 tokens as it did in the earlier failure. When allowed to continue, it stopped at 1,000 tokens with three wrong codes. With the optional `recall` matcher, the model finished at 443 tokens with the exact three-line answer. The matcher also recovered all three codes directly, in order, with extra text. This isolates a benefit from page selection on this prompt. Both sparse modes ran out of space under the initial 192-token cap.

In the numbered questions, `recall` produced one correct code in the first list. The second reply contained all three requested codes but repeated one and reached its limit. Overall, three of the six codes appeared in the requested position. A correct code appearing anywhere in a reply is a weaker check than an exact list.

Use [38a](../../../INSTALL.md) as the reference for exact lookups. Both modes that selected pages throughout generation missed some codes.

On this document, 38b matched the 38a lookup scores while reducing cold prefill from 1,500.60 to 590.14 seconds. Named-answer decode rose from 23.95 to 31.79 tok/s. The direct retry included extra text.

### Questions about real code

The server read the same 88,181-token source prefix in each configuration. Q4_0 only reads every global row throughout. Full decode selects pages during prefill and reads every active row on verification batches of up to eight rows. 38b-sparse and Recall select pages during both phases. Question also reads every global row for the last 128 uncached prompt positions. Wider answer batches can use the sparse prefill budget in both Full decode and Question.

| Task | Correct result | 38a control | Q4_0 only | Full decode | Recall | 38b (question) |
|---|---|---|---|---|---|---|
| Environment variable for a legacy option | `LLAMA_ARG_CTX_CHECKPOINTS` | Pass | Pass | Pass | Pass | Pass |
| Request field alias | `repetition_penalty` | Pass | Pass | Miss | Miss | Pass |
| Flag for the gap between snapshots | `--checkpoint-min-step` | Pass | Pass | Pass | Miss | Pass |
| Flag for the draft physical batch size | `--spec-draft-n-ubatch` | Pass | Pass | Pass | Pass | Pass |
| Two checkpoint defaults | `32 8192` | Pass | Pass | Miss | Miss | Pass |
| Recognizing an absent option | `NOT_FOUND` | Pass | Pass | Pass | Pass | Pass |
| Effect of an out-of-range value | `1.75` | Pass | Pass | Pass | Pass | Pass |
| History size after two changes | `13 137` | Pass | Pass | Pass | Pass | Pass |
| **Correct answers** | | **8/8** | **8/8** | **6/8** | **5/8** | **8/8** |

The `question` mode scored **8/8** on this source test, compared with **6/8** when the switch to full attention occurred during generation. Median prompt processing for the seven warm questions was **0.85 s** versus **0.29 s**. This measures only the added prompt rows. The cache was populated once per mode.

The input contains four complete, unmodified files from llama.cpp `88405c1af`. All six configurations receive identical token IDs for each question. The first six questions start directly in the final answer channel. The two behavior questions allow reasoning and up to 2,048 total tokens. Each request replaces the question after the same source prefix, so a previous response cannot supply the next answer. A pass requires the requested result after trimming outer backticks and normalizing whitespace. This tests short answers about one codebase. It does not establish reliability on unrelated documents or general programming ability.

The [questions and reference answers](source_questions.py), [answer records](source-questions.csv) and [input file hashes](source-files.csv) make the checks reproducible. The references were checked against the supplied files and were kept out of the questions. Numerical checks ran during the `recall` source test, so its timings are excluded.

The [text matcher replay](source-evidence.csv) uses the actual prompt token IDs at the start of generation. It scores the page containing the middle of each reference line. It reserved the page with the checkpoint defaults in slot 16, yet the answer gave 10 instead of 32. The alias and snapshot flag pages had no text reservation. A second pass excluded the tail of the last file from the query. That raised the defaults to slot 4 but still missed the other two pages. Rank zero means no text reservation. The attention scores or the fixed prefix and tail can bring in more pages. These are CPU ranking diagnostics, separate from a trace of what the GPU actually read.

### Sustained writing and Python with 38b-sparse

| Task | Real history | Reused tokens | Generated | Words | Decode tok/s | Stop |
|---|---:|---:|---:|---:|---:|---|
| Prose | 262,370 | 262,272 | 2,560 | 2,123 | 36.5 | limit |
| Python | 265,000 | 264,896 | 1,109 | 401 | 85.9 | eos |

Both [follow-ups](followup.py) used the initial 38b-sparse conversation with reasoning off. Timing excludes prefill.

The lighthouse story contained a lighthouse and a staircase, missed the dialogue opening, exceeded the requested 900 words and hit the generation limit. The Python LRU implementation stopped normally. It included Markdown fences despite the code-only instruction. After removing those fences, the program passed its seven tests and 10,000 additional randomized operations against a reference implementation. Draft acceptance was 20.9% for the story and 67.7% for Python. These two continuations show how much speed can vary within a single conversation.

See the [draft round counts](rounds.csv) and [review of 16 inference projects and a Windows port](research.md) for the effect of draft length on these workloads.

## Simulated cache width

Rates in tok/s measure the time to append 128 prompt tokens to a simulated cache. These single runs use repeated K/V data and short logical positions.

| Mode | 262K prefill | 512K prefill | 1M prefill |
|---|---:|---:|---:|
| 38a control | 83.8 | 28.5 | 13.4 |
| Q4_0 only | 109.2 | 37.9 | 15.5 |
| Recent only | 83.5 | 28.3 | 13.4 |
| CPU split only | 80.9 | 28.2 | 13.3 |
| Async only | 94.4 | 33.2 | 16.2 |
| Sparse only | 366.4 | 265.8 | 260.8 |
| Dense Q4_0 | 107.2 | 35.8 | 16.6 |
| Full decode | 385.5 | 284.1 | 279.1 |
| **38b** | 71.3 | — | — |
| 38b-sparse | 346.8 | 340.8 | 338.1 |
| Fast | 393.1 | 381.7 | 373.7 |

The [38b prefill measurement](38b/simulated-262144.json) covers the final 128 tokens, where question mode reads the full history.

### Choosing a mode

See [mode names and launch options](../../../INSTALL.md#long-cache-experiments). The control is `iq2 1m`. Use `iq2 1m-38b` for question mode or `iq2 1m-38b-sparse` for the earlier selector. The `fast` variant disables the CPU split. `dense` reads the full global cache throughout, while `full` switches to full reads at generation.

## What changed during testing

The previous selector lost the important passages in later layers. On the same 262K prompt it kept the three code pages in only 12, 11 and 12 of 26 layer observations, then reached the 192-token limit without a final answer. Sharing the first global layer’s reserved pages raised that coverage to 26/26 for each code in each primary prompt. The trace covers two generation steps across 13 layers. The selection change and CUDA reduction fix were tested together in the final build.

| Earlier 262K check | Codes | Cold prefill | Answer decode |
|---|---:|---:|---:|
| Original query-only page ranking | 0/3 | 443.9 | 55.9 |
| Same prefill with full attention for the answer | 3/3 | 443.3 | 29.0 |
| Independent distinct pages in each layer with CPU split | 0/3 | 410.0 | 52.2 |

Two diagnostic attempts were excluded. In the first, a reference pass occupied the once-only log slot, preventing confirmation of the real async path. The logger now separates those passes. In the second, a dense CPU split changed the GPU reduction geometry, producing 20.4% relative L2 error on one 262K prefill sample. The fix exports softmax statistics from the original nonuniform reduction. That check then measured 3.57% at 262K and 2.67% at 1M against a 5% limit. With 38b-sparse active, the final sample maxima were 1.26% in prefill and 0.14% in decode. With the CPU split off the sampled sparse attention values matched the GPU reference exactly.

### Reading the data

The final server reproduced all eight source responses from the preliminary question experiment byte for byte. See the [replay checks](release-replay.csv).

The timing sweep and the primary prompts used `v3`. The first three modes of the harder comparison used `v4`, which adds the optional text matcher. The `v5` server adds the opt-in question split. It has the same model and CUDA DLLs as `v4`. The `question` results use `v5`. The saved source and replay records use the earlier name `all` for 38b-sparse. The raw record names are `sharecpu` for 38b-sparse, `share` for fast, `terms` for recall, `cpu` for hybrid, `stream` for async and `base` for the 38a control. Other mode names match the launcher. Earlier `v1` runs used the query-only ranking, with `all` assigning 1,024 CPU rows and `hot` using only the GPU for attention. The `v1` run named `fullanswer` reads every row in decode. In `v2`, `mix` and `retain` select distinctive pages independently in each layer, with and without the CPU split. [profiles.csv](profiles.csv) records the settings and exact DLL hashes for each trial. The control uses the patched server with the optional features disabled.

## What runs

The patched llama.cpp `88405c1af` server runs 52 target blocks, the output layer and five compact DFlash2 blocks on one RTX 3060. Only the 13 global attention layers change. The other 39 layers and draft retain Q8_0 KV.

| Feature | Behavior in the inference graph |
|---|---|
| Q4_0 global cache | The global keys and values occupy 3,744 MiB of mapped host RAM at 1M, down from 7,072 MiB with Q8_0. Requantization can change attention scores. |
| Recent GPU cache | A ring mirrors the most recent 8,192 physical rows. That takes 29.25 MiB for Q4_0 or 55.25 MiB for Q8_0 across all 26 tensors. The backing copy stays in RAM. Updates invalidate affected rows, including branch copies and cache resets. |
| Asynchronous transfer | Dense attention stages strips with a second CUDA stream and events. Sparse attention copies the fixed prefix and tail while the main stream scores historical pages. |
| Hybrid attention | Six AVX2 workers compute the beginning of attention from mapped RAM. The GPU handles the rest. Their values are combined after rescaling the two softmax sums to the same maximum. The CPU work adds synchronization and can reduce speed. |
| Sparse attention | Above 65,536 global rows, each layer ranks 256-row pages from cached key bounds. The first query selects one set for the batch. Each query keeps its own causal or branch mask. The default 32,768-row budget reserves 4,096 initial rows and 8,192 recent rows. Selection can miss relevant passages. |

In `question`, long single-slot text prompts are split at 128 tokens from the end. The remaining uncached tail runs in groups of at most eight, which use full global attention in this profile. The final prompt logits select the first answer token. The window is measured from the end of the prompt including template tokens. It does not locate the semantic start of a question. The server leaves previously cached tokens intact and never splits a verification group.

The selector uses just the first query to avoid allowing later tokens to choose pages for earlier tokens. In `38b-sparse` and `fast`, the first global layer compares each historical page’s key ranges with adjacent historical pages. It reserves 24 distinctive pages and shares their indices with later global layers on that input batch. Each layer independently selects 56 more pages using the query. The first 16 and last 32 pages are fixed. Together these use 128 pages or 32,768 rows. The selector never receives code locations, labels or expected outputs.

`recall` adds a text-based signal to `38b-sparse` for decode batches of up to eight tokens. It searches earlier pages for individual tokens from the last 256 tokens and for two- to eight-token phrases from the last 64. Longer, rarer and more recent matches score higher. A match spanning a page boundary contributes to both pages. Frequent terms are discarded. Up to 16 of the 24 shared slots go to the best matches. The other slots keep their key-based ranking. All 128 selected pages still use the same causal masks. The CPU reads token IDs already stored in the cache and sends only page indices to CUDA. It skips the current speculative batch and can reuse its ranking for up to 256 tokens of continuous generation. The approach can miss synonyms, paraphrases and facts unrelated to the latest text. It can also displace a passage the original ranking would have kept.

Current writes outside the retained prefix and tail force a dense fallback. The local cache and metadata use host-side state, so affected long-context subgraphs run without CUDA Graph replay. All modes still use the live llama.cpp inference graph. The `38b-sparse`, `fast` and `recall` modes use 64-row prefill tiles. The original 38a schedule uses 32 rows above 262K.

## Porting to another model

The size of the model alone does not establish compatibility. This patch checks for Muse with 52 layers, an embedding width of 6,656, one sequence and a 1,048,576-row global cache. The direct attention kernels require 32 query heads, two KV heads and 128 values per head. The draft and IQ2 matrix kernels also depend on the model. These checks prevent using a kernel with the wrong tensor layout.

To evaluate a port, first measure ordinary attention on a populated cache. Estimate the K/V traffic from the number of global layers, KV heads, head width, history length and the exact quantized row size. Page ranking, recent-page caching and transfer overlap are most useful where reading that history limits throughput. The token and phrase ranking in `src/muse-term-pages.h` can operate on other token streams. The adapter must map positions to live rows and respect the model’s mask, layer layout and cache updates. A new path needs numerical checks on the selected rows and a full-attention control on matching retrieval prompts.

## How the measurements work

**Simulated width** answers how quickly the model can process a small addition to a large active cache. A separate test build warms 2,112 real tokens. It repeats 1,536 initialized rows from that history from row 4,096 onward in all 26 global tensors, exposes those rows to the mask, and checks the last copy. The real short history, sliding-window cache and draft continue normally. This creates repeated K/V patterns and short logical positions. It cannot measure recall or the cost of reading a whole document.

Pooled prefill divides 256 new prompt tokens by the time for two 128-token appends.

**Real retrieval** uses the production server with a fresh slot for each width. Each prompt contains numbered inventory records and three depot codes, inserted at 10%, 50% and 90% by token count. The codes depend on both seed and prompt length. The final question names the depots and requests only their codes in order. The 1M test uses 1,048,320 input tokens to leave 256 slots for generation. The server has a 1,048,576-token context in every test. Sampling is greedy with a 192-token limit. Only codes in the final answer count. The exact-format check also requires the right order and one code per line. One three-code trial is a narrow recall probe. It cannot establish reliability for arbitrary documents, long reasoning or general model quality.

**Answer budget** covers reasoning and the visible reply together. The test calls `/completion` with raw token IDs. It does not supply the reasoning tags used by the launcher’s separate chat setting. On the matched 262K challenge, a reply that hits 192 tokens gets an additional chance to finish. The second request continues from the exact generated token IDs, with up to 2,048 total tokens. A reply that already ended naturally keeps its original score. A separate direct test adds only the final-answer channel marker to the original prompt and allows 192 tokens. All tests score just the visible answer.

**Numbered stations** are a second check on the same history. Two new questions replace the final instruction and ask for codes at six sampled station numbers. The runner verifies each source record is present exactly once in the tokenized document. Each answer starts in the final channel and has a 96-token limit. No previous answers or page addresses are included in the question. This is a check on different records within one generated document.

**Validation** runs separately from timing. The CUDA check compares optimized output against GPU attention on the same rows with the extra cache, overlap and CPU split disabled. On the sparse path it also checks selected row order, key and value bytes, and the FP16 mask against the original physical rows. It samples the first invocation in each query-size class. It bounds execution error for a fixed selection. Retrieval tests separately measure the effect of dropping rows. Diagnostics include activation records, and the harness rejects silent truncation, failed allocations and missing feature markers.

## Testing quality for a workload

The three-code task checks explicit fact retrieval. The answer and location are known, the cache is really populated, and sparse attention can lose a target page. The harder version makes the same kind of data common. Neither test estimates the overall change in accuracy from stock 38a. The simulated timings contain repeated cache rows and are unsuitable for these quality tests.

For a paired comparison, keep the model, draft, tokenized document, question, sampling settings and available answer space fixed. Run `measure.py retrieve` in `base`, `q4` and `38b-sparse` modes. Check the prompt hashes before comparing. The first pair isolates global cache precision. The second adds selection and the other execution changes. The `dense` mode is useful for checking execution changes with Q4_0 and no selection. Compare `full` and `question` to test when the switch takes effect. Repeat prompts at different positions, vary the document, and count incorrect answers on examples where the control was correct. Also record cases where the new mode corrects a baseline error.

| Practical case | What to score |
|---|---|
| A policy with amendments, exceptions and similar clauses | Whether the correct version was applied and whether the cited clause supports it |
| A question requiring two facts from distant sections | Accuracy of both facts, the final inference and the source passages |
| A repository change with the API contract far from its implementation | Independent tests that depend on the buried contract and check regressions |
| A long conversation with corrections | Whether the answer uses the current instruction, ignores superseded values and preserves earlier constraints |
| No relevant fact present | Whether the model correctly declines to invent an answer |

A short general-knowledge test can miss this failure mode because the selector only activates above 65,536 global rows. A full 1M window with a short prompt also leaves it inactive. Controlled generated documents are useful for isolating a failure. For deployment decisions, use documents and questions representative of the intended workload, with multiple independent cases per width. A visible passage may still be misunderstood by the model. Compare answers and supporting evidence separately from page coverage.

## Repeat the tests

Follow [Windows setup](../../../INSTALL.md) to build the patched production server and prepare the compact draft. Run the following from the repository root in the same developer shell with `$tree`, `$models` and `$key` set. Use a fresh directory for every run. The runner starts one local server at a time, checks the selected DLL and context size, saves the record and stops that server. Each real 1M run can take over an hour.

```powershell
$bench = (Resolve-Path .\benchmarks\archive\iq2-38a-long).Path
python "$bench\tests\check_results.py"
& "$bench\tests\check.cmd" $tree
python "$bench\measure.py" retrieve --mode 38b --models $models --key-file $key --server .\build-iq2\bin\llama-server.exe --seed 611 --width 262144 --fixed-followup --out .\build-38b-standard
python "$bench\measure.py" retrieve --mode 38b-sparse --models $models --key-file $key --server .\build-iq2\bin\llama-server.exe --inspect --out .\build-recall
python "$bench\measure.py" retrieve --mode 38b-sparse --models $models --key-file $key --server .\build-iq2\bin\llama-server.exe --inspect --width 262144 --seed 1701 --similar --followup --out .\build-turns
```

The default widths run in order at 262,144, 524,288 and 1,048,576. Use `--width 262144` for one point, `--seed 611` for the primary codes, or `--mode base` for ordinary 38a. The chat template can include the current date. A later run can therefore change the token hash. The `--direct` option preselects the final-answer channel for a separate extraction test.

The following comparison runs the harder 262K case once per mode. It reuses the loaded document for the budget checks and numbered-station questions. Each mode starts a fresh server. Compare hashes across modes before interpreting a different answer.

```powershell
foreach ($mode in 'recall', '38b-sparse', 'base', 'question') {
    $extra = @()
    if ($mode -in '38b-sparse', 'recall') { $extra = @('--inspect') }
    python "$bench\measure.py" retrieve --mode $mode --models $models --key-file $key --server .\build-iq2\bin\llama-server.exe --width 262144 --seed 1701 --similar --budgets --stations --out .\build-competing @extra
    if ($LASTEXITCODE) { throw "Test failed for $mode" }
}
```

### Source questions

Use an unmodified copy of the pinned source in `$clean`. The benchmark checks the source references before loading. Each configuration reuses its loaded collection of files across eight questions. Diagnostic timings stay out of the speed comparison.

~~~powershell
$clean = (Resolve-Path -LiteralPath (Read-Host 'Clean llama.cpp 88405c1af extraction')).Path
foreach ($mode in 'recall', 'base', 'q4', 'full', '38b-sparse', 'question') {
    $extra = @()
    if ($mode -eq 'recall') { $extra = @('--check') }
    python "$bench\measure.py" source --tree $clean --mode $mode --models $models --key-file $key --server .\build-iq2\bin\llama-server.exe --out .\build-source-questions @extra
    if ($LASTEXITCODE) { throw "Source check failed for $mode" }
}
~~~

### Cache-width simulation

Use a separate checkout or extraction of the pinned upstream source for simulation. The three-file [simulation patch](simulation.patch) changes cache width and masks and must stay out of the regular server. The extra server hunk enables the question tail for the fixture’s 2,112-token prefix plus 128-token query. The normal threshold is 65,536. This example builds for the RTX 3060. The test runner refuses to use the test DLL for real prompts or the regular DLL for simulation.

```powershell
$sim = (Resolve-Path -LiteralPath (Read-Host 'Path to another clean 88405c1af extraction')).Path
python src\apply.py iq2 $sim
if ($LASTEXITCODE) { throw 'IQ2 patch failed' }
git -C $sim -c core.autocrlf=false apply --check "$bench\simulation.patch"
if ($LASTEXITCODE) { throw 'Simulation patch check failed' }
git -C $sim -c core.autocrlf=false apply "$bench\simulation.patch"
if ($LASTEXITCODE) { throw 'Simulation patch failed' }
cmake -G Ninja -S $sim -B build-iq2-simulation -DCMAKE_BUILD_TYPE=Release -DCMAKE_OBJECT_PATH_MAX=220 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF -DGGML_OPENMP=ON -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=86-real" -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_GRAPHS=ON "-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0;q4_0-q4_0" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_NUMBER=13171 -DLLAMA_BUILD_COMMIT=88405c1af-Muse-IQ2-simulation -DGGML_RPC=OFF -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build-iq2-simulation --target llama-server -j 5
$server = (Resolve-Path .\build-iq2-simulation\bin\llama-server.exe).Path
python "$bench\measure.py" simulate --mode 38b-sparse --server $server --models $models --key-file $key --check --out .\build-check
python "$bench\measure.py" simulate --mode 38b-sparse --server $server --models $models --key-file $key --out .\build-timing
python "$bench\measure.py" simulate --mode 38b --width 262144 --server $server --models $models --key-file $key --out .\build-question-timing
```

### Records

| File | Contents |
|---|---|
| [38b/snapshot-test.json](38b/snapshot-test.json) | Restart consistency on 8,192 tokens |
| [speed.csv](speed.csv) | Pooled prefill rates by simulated cache width |
| [requests.csv](requests.csv) | Prompt counts, prefill timings and input hashes |
| [retrieval.csv](retrieval.csv) | Real prompt lengths, positions, expected and returned codes, final answers scored, speed and hashes |
| [budgets.csv](budgets.csv) | Direct and extended responses to the harder case. Rates cover the new tokens only. Zero additional tokens means the original response already ended naturally. |
| [stations.csv](stations.csv) | Six sampled numbered records, grouped into two questions, with source positions, cache reuse and scores |
| [page-coverage.csv](page-coverage.csv) | Presence of each target’s starting page during the first two inspected decode steps, by global layer |
| [followup.csv](followup.csv) | Visible prose and code timings from the same real conversation, with cache reuse and draft acceptance counts |
| [prefill-progress.csv](prefill-progress.csv) | Interval and cumulative prefill from the server’s progress messages |
| [profiles.csv](profiles.csv) | Settings over ordinary 38a, DLL hashes and sampled GPU headroom, temperature and power |
| [activation.csv](activation.csv) | Server records confirming which attention paths executed |
| [validation.csv](validation.csv) | Numerical and selected-row validation from the untimed checks |
| [source-files.csv](source-files.csv) | Source file hashes and token positions in the shared input |
| [source-questions.csv](source-questions.csv) | Paired questions, visible replies, scoring, prompt hashes and cache reuse |
| [source-validation.csv](source-validation.csv) | Source benchmark DLL identities, activation and numerical checks |
| [source-evidence.csv](source-evidence.csv) | Initial text ranking of reference pages before and after isolating the question |
| [rounds.csv](rounds.csv) | DFlash2 calls and time per call for sustained responses |
| [release-replay.csv](release-replay.csv) | Response hashes, replay timings and server identities for eight real source questions |

The width sweeps and server logs join on run, mode, width and binary. Match the source tests by case and prompt hash. Each test used one RTX 3060 12 GB with the 170 W limit, an i5-14400F and 48 GB of DDR4. The 1650 SUPER was outside the CUDA device list. Peak values in the tables come from periodic samples. The local build targets SM 86. The original tuned install remains separate.
