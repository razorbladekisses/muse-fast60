# 38e and 38d on GSQ-RCO IQ3_XXS

Both profiles use the same 30B target on a single RTX 3060 12 GB. Both allocate 1,048,576 positions. The 1M setting describes capacity. The longest real prompt in this comparison contains 262,144 tokens. The 1650 SUPER runs no inference work.

[Development trials](development.md) record the individual changes, earlier complete answers and the choice of shortlist. Capped trials are separate from full responses.

The [runtime manifest](runtime.csv) lists the executable library hashes and profile settings digests. The short chats and coding sample used one rebuilt runtime for both profiles. The main long runs used the builds that created their respective saved states. The [proposal counts](proposals.csv) separate the existing n-gram matcher from DFlash2 and reconcile each request with the server totals.

## Complete short answers

Each profile generated [12 complete replies](chat.csv) from four prompts at three seeds. All finished within their output allowance. Rates include reasoning and exclude prefill. Each row pools tokens over decode time.

| Workload | 38e tok/s | 38d tok/s | 38e tokens/step | 38d tokens/step | 38e slots accepted | 38d slots accepted |
|---|---:|---:|---:|---:|---:|---:|
| LRU cache | 101.36 | 108.61 | 6.91 | 7.72 | 56.37% | 57.39% |
| Topological sort | 90.93 | 89.72 | 6.18 | 5.98 | 50.81% | 49.78% |
| **Both coding tasks** | **94.11** | **95.82** | **6.40** | **6.52** | **52.54%** | **52.39%** |
| **Both stories** | **45.45** | **45.31** | **2.66** | **2.62** | **23.71%** | **23.21%** |

The change in code acceptance was small. A step took about the same time for code on both profiles, 68.01 ms on 38e and 68.05 ms on 38d. Fewer tokens per step left 38e 1.8% slower. The two story rates were within 0.4%. The 12 visible 38d answers matched their [earlier hashes](initial-chat.csv) after rebuilding the server.

The [38e tree counters](diagnostics.csv) show why each verification stopped. The [breakdown by depth](depth.csv) counts each verification once. N-gram steps run separately.

| Reason for stopping | Code | Prose |
|---|---:|---:|
| Shortlisted token had no matching branch | 921 | 2,561 |
| Token was outside the shortlist | 270 | 1,810 |
| Reached the block limit | 459 | 29 |
| End of response | 6 | 6 |
| **Verifications** | **1,656** | **4,406** |

Of 2,982 accepted proposals supported by a suffix match, only one was outside the draft shortlist. Overlap with the shortlist makes it difficult to attribute a speedup to suffix matching.

### Quality checks

| Check | 38e | 38d |
|---|---:|---:|
| LRU implementations passing 10,000 independent operations | 3/3 | 3/3 |
| Topological sorts passing all independent checks | 2/3 | 2/3 |
| [Model-written test suites passing](suites.csv) | 4/6 | 2/6 |
| [Records copied exactly and in order](copy.csv) | 44/44 | 44/44 |
| Stories opening with dialogue | 6/6 | 6/6 |
| Stories within 10% of 900 words | 0/6 | 0/6 |

Both seed-42 sorts passed all 65,536 four-vertex graphs with explicit nodes and failed on a single edge when required to infer the nodes. A model-written test can fail even when the implementation passes the independent checks. All stories exceeded the requested length.

The [six short greedy outputs and one direct LRU answer](consistency.csv) matched token for token across profiles. That LRU answer took 937 tokens at 125.00 tok/s on 38e and 124.88 tok/s on 38d. It starts directly at the answer. The chat rows above include the model's reasoning and use sampling.

### Additional Python tests

The [20 paired HumanEval+ problems](coding.csv) used high reasoning effort and a budget of 1,024 reasoning tokens. The server logged the intended budget on all 40 requests. The reference solutions passed in the same test environment. The figures below exclude a preliminary run where the server used its 96-token default.

| Measure | 38e | 38d |
|---|---:|---:|
| Problems passed | 20/20 | 20/20 |
| Decode including reasoning (tok/s) | 85.47 | 84.16 |
| Tokens per step | 5.45 | 5.25 |
| Slots accepted | 48.74% | 47.57% |
| Accepted DFlash2 tokens | 13,661 | 13,382 |
| Accepted n-gram tokens | 4,491 | 4,428 |

The visible answers were identical on 3/20 problems. About a quarter of accepted tokens came from text matching, largely because these problems include a function signature and docstring that the model can repeat. In the complete short chats the matcher supplied only 16 of 16,272 accepted tokens on 38e and 15 of 15,692 on 38d. These workloads measure different combinations of reasoning, original code and copying.

## Retrieval with 262,144 real input tokens

For each of the [55 paired requests](inventory.csv), the server restored a saved inventory and read 128 fresh tokens. Both profiles saw the same token IDs. The inventory contains generated records and distractors. The 41 reasoning questions cover several related lookups on this one document.

| Reasoning lookups | 38e exact | 38d exact | 38e fields | 38d fields |
|---|---:|---:|---:|---:|
| Original five | 4/5 | 4/5 | 9/10 | 9/10 |
| Inventory | 17/20 | 15/20 | 25/28 | 23/28 |
| Two-part | 14/16 | 14/16 | 30/32 | 30/32 |
| **Total** | **35/41** | **33/41** | **64/70** | **62/70** |

38e recovered two additional items, `new_choice_09` and `new_choice_12`. Both profiles missed the same other six questions. We [replayed both disagreements](repeats.csv) after restarting each server. All four responses matched their original token hashes. Repeats do not count toward the totals. The two extra correct answers on one inventory provide limited evidence about other documents.

Output token hashes matched across the two profiles on 39 of 55 requests, including the separate tasks below. Even at temperature zero, differences in verification batches and sparse attention can change model outputs.

| Other measurements | 38e | 38d |
|---|---:|---:|
| Named codes with 192 tokens allowed | 0/3 | 0/3 |
| Same codes with 2,048 tokens allowed | 3/3 | 3/3 |
| Numbered codes | 6/6 | 6/6 |
| Correct lines in two 12-item lists | 18/24 | 18/24 |
| Original five, direct answers | 1/10 fields | 1/10 fields |
| Sum, direct and reasoning | 0/2 | 0/2 |
| Median restore across 41 lookups | 2.54 s | 2.54 s |
| Median processing time for the last 128 tokens | 2.57 s | 2.57 s |
| Pooled decode for the 41 lookups | 57.02 tok/s | 57.00 tok/s |
| Greedy LRU, one direct answer | 98.46 tok/s | 92.49 tok/s |
| Direct LRU generated tokens | 937 | 953 |

Both named-code responses exhausted the smaller allowance before giving the final answer. They finished in 258 and 316 tokens respectively with the larger allowance. Each direct LRU passed 10,000 independent operations.

The [two snapshots](snapshots.csv) came from independent cold fills with different draft weights. **All 1,182,563,088 bytes matched**, including the draft state. The manifests differ because they record the draft and the build. The server restored the saved state in about 2.54 seconds, then processed the new question.

The DFlash2 graph projects features from the target into the draft's keys and values when it reads the prompt. We compared the tensor payloads in both drafts. The feature projection, normalization and key/value weights match. The 21 tensors with different precision are used when generating proposals. Changes to the target or to draft weights used during prompt processing could invalidate this result.

In [four more replays](shared-cache.csv), 38d read the 38e snapshot and 38e read the 38d snapshot. Each restored 262,016 tokens and processed a fresh 128-token question. Both profiles reproduced their own original answers exactly on both disagreements. This pair can share its verified snapshot without another cold fill.

38d reused its previous snapshot and the build that wrote it. 38e filled its own 262,016-token prefix in 656.72 seconds at **398.98 tok/s**. The older [38d cold prefill](../iq3-38d/README.md#real-inventory-at-262144-tokens) reached 401.19 tok/s. These prefill rates include reading the document and are separate from the 128-token question timings.

The [38e retrieval counters](inventory-diagnostics.csv) cover 1,135 grouped verifications. The target accepted 2,001 proposals supported by a suffix match. Only 34 of them were absent from the draft shortlist. Counts cover the tree path only. Greedy requests bypass the joint sampler.

## Sampled follow-ups at 262,144 tokens

The [open assistant turn](open-long.csv) lets Muse reason before it addresses the user. All 12 replies reached end of generation. The rates include reasoning and exclude restore and prefill. Each prompt used three seeds.

| Task | 38e tok/s | 38d tok/s | 38e quality | 38d quality |
|---|---:|---:|---|---|
| LRU | 85.82 | 85.91 | 3/3 passed | 3/3 passed |
| Lighthouse story | 33.27 | 35.64 | 3/3 opened with dialogue | 3/3 opened with dialogue |

The stories stayed over the 900-word target. 38e produced 1,133 to 1,231 words, and 38d produced 1,623 to 2,050. No eight-word phrase appeared more than twice in any of these six stories. The [open-turn counters](open-diagnostics.csv) and [depth counts](open-depth.csv) use the same definitions as the short-chat counters.

### Forcing the final answer channel

The [direct follow-ups](sampled-long.csv) supply the previous lookup answer and start the model in its final answer channel. The table includes all attempts in the first speed column for each profile. Completed answers reached end of generation and supplied a visible reply. All rates are pooled tok/s.

| Task | 38e all | 38e completed | 38e count | 38d all | 38d completed | 38d count |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 89.67 | 89.67 | 3/3 | 88.76 | 88.76 | 3/3 |
| Lighthouse story | 72.16 | 35.93 | 1/3 | 53.75 | 39.52 | 2/3 |

**The all-attempt story speeds include repetition.** Three stories ran to the 6,144-token limit. On 38e the most frequent eight-word sequence appeared 100 times at seed 42 and 40 times at seed 43. On 38d it appeared 30 times at seed 43. All six stories exceeded the requested 900 words. The only seed where both stories finished was 44, at 35.93 tok/s on 38e and 36.56 on 38d. Both seed-44 stories restarted the final answer channel. We scored the last visible answer and timed the whole generation.

All six LRU answers passed 10,000 independent operations each. The [38e counters](long-diagnostics.csv) and [verification depth](long-depth.csv) cover both the finished and the interrupted outputs.

## What changes in 38e

The [shared patch](../../../src/iq2/muse.patch) implements both profiles. No weights were trained. These changes run when the server receives a compatible request.

| Change | Execution path |
|---|---|
| Sampling-aware shortlist | The DFlash2 graph takes the 64 largest draft logits for each position. A CPU operation retains high-scoring tokens and fills the other places using the same per-position exponential draws used by the target. It returns 16 unmodified logits with their token IDs. |
| Adaptive tree | The planner uses the two strongest probability estimates to choose between deeper continuations and siblings. It can reopen sibling slots if a likely continuation becomes ambiguous. The grouped GPU attention kernel supports at most four paths for eight rows and eight paths for sixteen rows. One row holds the last verified token. |
| Multi-draft block verification | The target evaluates the entire proposed tree in one pass. The CPU computes conditional probabilities for every reachable path and samples a complete continuation and exit token. Only that path is committed to the KV cache. |
| Suffix proposals | A request-local index of the prompt and committed output looks up matching suffixes of 3 to 55 tokens. It can add an alternative outside DFlash2's shortlist. A copy branch must rejoin a real candidate before it can reuse DFlash2's transition scores. |
| Selective draft precision | The [converter](../../../src/iq3/prepare_38e.py) restores 10 convolution projections to Q8_0, 10 attention query/output projections to Q4_K, and the last feed-forward down projection to Q4_K. This adds 130.23 MiB to the compact GGUF. |
| Rejection diagnostics | The server emits counts by depth. An absent token fell outside the shortlist. A pruned token was on that shortlist but had no matching child. An exhausted block and an end token are counted separately. |

### Sampling and verification

38e keeps the ten highest draft logits and reserves six places for the shared draws. It uses a depth multiplier of 1.10 and a shared race fraction of 0.999. These parameters affect the proposal ranking and path selection. The target still applies its own temperature and sampling filters. The greedy path skips the sampling-aware shortlist and joint sampler.

For each supported sampled request, the server gives each token ID at each output position a shared exponential draw. The drafter and target can see the same draw. The target uses its own probabilities after the normal sampling filters and reasoning budget. A proposed token cannot bypass those checks.

The verifier splits each exponential race into a shared fraction $\rho$ and an independent fraction $1-\rho$. At a given prefix, let $p_i$ be the normalized target probabilities and $E_i$ the shared unit-rate draws. Define $m=\min_i E_i/p_i$ over positive probabilities, and let $w$ be the winning token. The first shared event occurs at $m/\rho$. The independent race has total rate $1-\rho$ and winner distribution $p$. Conditional on the shared draws, the next-token law is

$$
P(i\mid E) = (1-b) \mathbf{1}_{i=w} + b p_i, \qquad
b = 1 - \exp(-m(1-\rho)/\rho).
$$

The implementation uses the independent limit at $\rho=0$. At $\rho=1$ the shared race alone determines the winner. With intermediate values, probability mass can reach several children. A cloned sampler at each reachable node advances the reasoning budget along its own branch. The verifier multiplies conditional probabilities down each branch, collects all exits, and draws once from their combined mass. It uses a separate random counter outside the vocabulary. The first token, non-tree steps and short tails use the same conditional law. For fixed target logits and independent ideal draws, integrating over the shared race recovers the target distribution. Floating-point variation across verification shapes can still change tokens.

This is a split exponential race for the existing correlated DFlash2 tree. It does not implement the independent proposal assumption used by [SpecTr-GBV](https://arxiv.org/abs/2604.25925). The [CPU tests](../../../tests/38e/check.py) cover exact exit masses, randomized multi-step frequencies, candidate ranking, grouped tree paths and suffix lookups. They do not establish a model quality improvement.

### What to compare

- Pooled decode divides the sum of generated tokens after each first token by total decode seconds. Prompt and slot-restore time are separate. Chat timings include reasoning.
- Tokens per verification count the target's exit token and any accepted draft tokens. Acceptance divides accepted proposals by all proposed slots, including alternatives that cannot all be accepted together. Larger trees can raise tokens per pass while reducing throughput.
- Each complete chat run uses the same [four prompts](../iq2-decode/prompts.json), temperature 1, top-p 0.95, top-k 64, min-p 0 and a 96-token reasoning budget. Runs use seeds 42, 43 and 44. We allow 4,096 generated tokens for each story or LRU and 8,192 for the sort.
- [Independent checks](quality.py) cover 10,000 LRU operations across five positive capacities, all 65,536 directed graphs on four vertices, and additional cases including omitted nodes. For a zero-capacity cache, the checker accepts a constructor error or immediate eviction on every insertion. It extracts supported algorithm code into a restricted worker. Unsupported constructs are unscored. [Model-written tests](score_suites.py) run separately in a resource-limited CPython WebAssembly guest. A script of assertions counts as one suite. Story length, opening dialogue and repetition are mechanical checks. They cannot assess literary quality.
- The [additional coding sample](coding.py) uses 20 HumanEval+ v0.1.10 tasks from the existing seed-170 sample, one answer each. Both profiles use the same seed for a given task, temperature 1, top-p 0.95, top-k 64, min-p 0, high reasoning, a 1,024-token reasoning budget and a total limit of 4,096. The [adapted test runner](score_coding.py) validates all reference solutions before scoring. It uses a numeric tolerance helper in place of NumPy inside CPython on WASI. This small sample cannot establish a benchmark-wide pass rate.
- The [six greedy completions](../speculative/prompts.json) use 96 output tokens each. A separate direct LRU completion uses the fixed 215-token template and up to 4,096 output tokens. These compare two speculative profiles. They do not measure agreement with a non-speculative reference.
- The [262K suite](inventory38e.py) checks the same prompts as [38d](../iq3-38d/README.md). A snapshot stores 262,016 real tokens, leaving a fresh 128-token question. The main runs used independent fills. Both profiles must have the same input hashes, including the restored prefix. Both use the same adaptive refresh policy.
- The retrieval suite uses temperature zero. The [sampled long follow-ups](long_report.py) use temperature 1 and supply the three recovered codes as the previous reply. The direct format preselects the final answer channel. The open format lets Muse choose whether to reason. Restoring a few filler tokens before the previous question keeps both prompts at 262,144 tokens. Both formats have the same total output limits of 6,144 tokens for prose and 4,096 for Python. Decode time includes all generated tokens. Only the [final visible answer](turn.py) is scored.

## Reproduce

Follow [Windows setup](../../../INSTALL.md) first. Run the commands in separate steps with the GPU free. Each benchmark process starts one local authenticated server and unloads it at the end. Use fresh output directories. The local logs and visible answers stay in those directories.

```powershell
$bench = 'benchmarks/archive/iq3-38e'
$out = Join-Path $env:TEMP ('muse-' + [guid]::NewGuid())
foreach ($profile in '38d','38e') {
    python "$bench/bench.py" $profile chat --models $models --seeds 42 43 44 --out "$out/$profile-chat"
    python "$bench/bench.py" $profile consistency --models $models --out "$out/$profile-consistency"
    python "$bench/bench.py" $profile copy --models $models --out "$out/$profile-copy"
    python "$bench/bench.py" $profile inventory --models $models --cache "$out/$profile-cache" --out "$out/$profile-inventory"
    python "$bench/bench.py" $profile sampled-long --models $models --cache "$out/$profile-cache" --seeds 42 43 44 --out "$out/$profile-long"
    python "$bench/bench.py" $profile sampled-long --open-turn --models $models --cache "$out/$profile-cache" --seeds 42 43 44 --out "$out/$profile-open"
}
python "$bench/summarize.py" "$out/38d-chat" "$out/38e-chat" --out "$out/tables"
python "$bench/long_report.py" "$out/38d-long" "$out/38e-long" --out "$out/tables"
python "$bench/long_report.py" "$out/38d-open" "$out/38e-open" --out "$out/tables"
foreach ($suite in 'consistency','copy','inventory') {
    python "$bench/pairs.py" "$out/38d-$suite" "$out/38e-$suite" --out "$out/tables/$suite.csv"
}
foreach ($profile in '38d','38e') {
    python "$bench/bench.py" $profile inventory --models $models --cache "$out/$profile-cache" --recheck "$out/tables/inventory.csv" --out "$out/$profile-repeat"
}
python "$bench/pairs.py" "$out/38d-repeat" "$out/38e-repeat" --recheck-of "$out/tables/inventory.csv" --out "$out/tables/repeats.csv"
```

Use `--server` to select a particular executable. The [harness](bench.py) validates the model files and DLL markers and refuses to overwrite an existing run directory. The launcher isolates settings from the caller's environment. The optional `probe` suite uses real short prompts with an output cap for development. Only complete responses are suitable for the chat comparison.

**Reusing the measured 262K state.** Pass the same existing directory as `--cache` for both profiles when its inventory and build match the published pair. The harness rehashes the binary, checks the original metadata and validates the reader. It records both identities and leaves the original sidecar intact. The [allowed manifest hashes](inventory38e.py) cover the sorted, compact JSON of the measured layouts, weights, libraries and saved state. An unknown combination fails before restoration. A matching profile can continue to reuse its own saved state normally. The separate directories in the commands above allow independent fills on a new build.

The optional coding checks require the matching formatted HumanEval+ JSONL, a trusted CPython WASI distribution with `python.wasm` and `lib/`, and the Python package `wasmtime==51.0.0`. These external files are not included. The [fixture check](coding.py) pins the JSONL by SHA-256. Set `$cases` and `$runtime` to the respective file and directory before running these commands.

```powershell
foreach ($profile in '38d','38e') {
    python "$bench/bench.py" $profile coding --models $models --cases $cases --out "$out/$profile-coding"
}
python "$bench/score_coding.py" --runtime $runtime --cases $cases "$out/38d-coding" "$out/38e-coding" --out "$out/tables/coding.csv"
python "$bench/score_suites.py" --runtime $runtime "$out/38d-chat" "$out/38e-chat" --out "$out/tables/suites.csv"
python "$bench/proposals.py" "$out/38d-chat" "$out/38e-chat" "$out/38d-coding" "$out/38e-coding" "$out/38d-long" "$out/38e-long" "$out/38d-open" "$out/38e-open" --out "$out/tables/proposals.csv" --manifest "$out/tables/runtime.csv"
```

To verify the checked-in tables without loading a model, run `python benchmarks/archive/iq3-38e/audit.py`. The [audit](audit.py) checks prompt pairs, state and answer hashes, token rates, draft totals and the rejection counts. [Reporting tests](../../../tests/38e/test_reporting.py) cover the prompt formats, visible answer extraction, zero-capacity behavior and the coding budget. The [live switch test](../../../tests/38e/switch.py) uses one server to alternate sampled, greedy and grammar-constrained requests.
