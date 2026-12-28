# IQ3 38i vs 38f-fastpp on four Python tasks

For the main README, see the [full-response comparison](readme-matched/results.md) covering Python LRU, C++ LRU, prose and Java. This earlier benchmark pools four Python tasks and measures prefill and retrieval in separate runs.

The largest gain was prefill after a 512K restore. At 1M, 38i generated more Python per second and also wrote longer responses. It took about four seconds longer to finish the four answers.

## Two passes with real code

Rates are tokens per second. Prefill measures a 4,096-token continuation of the saved prefix. The empty row uses 4,096 source tokens with an empty slot. The Python columns pool complete responses across [four prompts](suite.py). Retrieval counts exact paths in the requested order for three identifiers. Both passes returned the same paths.

| Context | Cached tokens | Prefill 38f-fastpp | Prefill 38i | Python 38f-fastpp | Python 38i | Retrieval, both |
|---|---:|---:|---:|---:|---:|---:|
| Empty | 0 | 543.07 | 545.05 | 119.07 | 119.53 | 3/3 inline |
| 262K | 253,952 | 329.13 | 333.21 | 97.64 | 97.91 | 3/3 |
| 512K | 516,096 | 270.03 | 302.28 | 90.26 | 89.47 | 3/3 |
| 1M | 1,040,384 | 219.86 | 241.07 | 70.23 | 73.64 | 2/3 |

### Complete Python responses

Each row covers four tasks, repeated twice. Output tokens and decode seconds are averages per set of four answers. Acceptance is the fraction of proposed tokens accepted by the target. The server recorded zero n-gram proposals.

| Context | Profile | LRU | Merge intervals | Topological sort | JSONL summary | Acceptance | Output tokens | Decode seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Empty | 38i | 114.51 | 120.91 | 100.34 | 149.89 | 55.82% | 4,751 | 39.72 |
| Empty | 38f-fastpp | 114.19 | 120.55 | 99.93 | 148.97 | 55.82% | 4,751 | 39.87 |
| 262K | 38i | 98.91 | 92.70 | 87.81 | 109.15 | 57.78% | 3,737 | 38.13 |
| 262K | 38f-fastpp | 95.02 | 95.21 | 84.81 | 112.79 | 55.63% | 3,709 | 37.95 |
| 512K | 38i | 88.27 | 87.07 | 77.83 | 101.14 | 57.52% | 4,109 | 45.88 |
| 512K | 38f-fastpp | 100.17 | 79.75 | 77.51 | 100.33 | 57.78% | 4,185 | 46.32 |
| 1M | 38i | 73.53 | 71.41 | 63.24 | 85.33 | 55.85% | 5,227 | 70.93 |
| 1M | 38f-fastpp | 64.88 | 75.38 | 58.46 | 88.04 | 51.53% | 4,696 | 66.81 |

## Checks

All 64 Python replies reached end of sequence under the 7,808-token allowance. Each profile repeated the same token sequences on its second pass. The two profiles agreed on the four empty-context responses. Each of the 12 long-context responses diverged between profiles.

After review, the code blocks passed the [independent behavior checks](../../tests/38i/behavior.py) in all 16 task/context combinations per profile. The generated tests passed in 16/16 for 38i and 14/16 for 38f-fastpp, counting each deterministic result once. The baseline LRU test at 262K expected eviction of the just-accessed item. Its 512K JSONL test expected 14 invalid records where there were 15. Four tasks give limited evidence about coding quality.

At 1M both profiles placed `common_grammar` in `common/json-schema-to-grammar.h`. The reference is `common/common.h`.

### Retrieval after appending code

A [separate run](after-prefill.json) appended 4,718 tokens from five C++ files, then asked for three original paths or three fresh paths. Both questions started from the same restored slot and used identical additional source. The compact 256-row path ran at both lengths.

| Context | Original paths 38f-fastpp | Original paths 38i | Fresh paths 38f-fastpp | Fresh paths 38i |
|---|---:|---:|---:|---:|
| 512K | 3/3 | 3/3 | 3/3 | 3/3 |
| 1M | 2/3 | 2/3 | 2/3 | 3/3 |

The one extra hit at 1M was `question_start_for_cache` in `tests/38i/draft-policy.cpp`. This is a single three-path question per context and source group.

### Isolated LRU checks

Controls used the 38i binary with all features off or just one feature enabled. Controls ran once and are excluded from the paired averages. The prefill-only run used the binaries installed on E:. All other timed runs used the staging copy on D:. The [control data](lru-controls.csv) includes token counts, draft counts and the first output differences.

| Enabled switch | LRU at 512K | LRU at 1M | Matched both 38f-fastpp answers |
|---|---:|---:|---|
| None | 99.88 | 64.20 | Yes |
| Prefill | 100.01 | 65.76 | Yes |
| Draft alignment | 96.27 | 70.35 | No |
| Page selection reuse | 95.22 | 62.13 | No |
| GPU page cache | 98.51 | 64.37 | Yes |
| All four, two passes | 88.27 | 73.53 | No |

The prefill-only control processed the separate 4,096-token continuations at 291.06 tok/s at 512K and 249.87 tok/s at 1M. Its LRU questions used independent slot restores. These matches do not establish identical outputs after a new long prefill.

At 512K the full profile accepted 54.68% of proposed LRU tokens, down from 59.90%. At 1M it accepted 54.65%, up from 46.86%. Different generated text changes the number of accepted tokens. Single-task gains do not add up across switches.

For the same-build control, use `--profiles 38i --only none --context 262k 512k 1m --tasks lru` with the replay script. For a single path, use `--only prefill`, `--only draft`, `--only reuse` or `--only transfer`. Each configuration needs its own output directory.

## Method

A single RTX 3060 12 GB at its existing 170 W limit ran Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS with the mixed IQ2_S DFlash2 draft and a 1,048,576-token window. Peak sampled VRAM was 11,621 MiB for both profiles. Each run used one server, one slot, direct answers, temperature zero and seed 2345. The first pass ran 38f-fastpp then 38i. The second reversed this order.

Each long-context request independently restored the matching llama.cpp source snapshot and draft state. All 72 primary restores matched the expected token counts and file lengths. Each prefix leaves 8,192 tokens for the task and reply at its labeled context size. The empty retrieval question included source excerpts directly.

The server counts the first predicted token with prompt processing. Python speed divides the sum of predicted tokens after the first in each response by total decode seconds. Restore and prompt times are separate. The [per-pass data](passes.csv) reports all three durations. The 4,096-token prefill experiment measures incremental throughput. It cannot establish the time to fill a 1M window from scratch.

[Live graph checks](live-checks.json) used a separate diagnostic run. They confirmed 256-row mask values at 512K and 1M, both full page selection and reuse, bytes returned from GPU page hits, and DFlash2 question bias with acceptance feedback. Those timings and short validation answers are excluded.

- [Pooled results](summary.csv) and [individual timings](measurements.json)
- [Response checks and first token differences](response-checks.json)
- [Profile build, switches and validation](../../src/38i/VALIDATION.md)

## Reproduce

Use an existing FastPP directory with the matching `38f` corpus metadata, token IDs, `kv` slot files and empty retrieval reference. Use a new output directory for a new build. From the repository root run the commands below in order.

```bat
python -B benchmarks\iq3-38i\bench.py --models "%MODELS%" --cache-root "%FASTPP%" --out "%RESULTS%\pair" --repeat 2
python -B benchmarks\iq3-38i\report.py "%RESULTS%\pair"
python -B tests\38i\after_prefill.py --models "%MODELS%" --cache-root "%FASTPP%" --out "%RESULTS%\after"
python -B benchmarks\iq3-38i\bench.py --models "%MODELS%" --cache-root "%FASTPP%" --out "%RESULTS%\audit" --profiles 38i --context 262k 512k 1m --tasks prefill lru lookup --validate --probe 256
python -B tests\38i\live.py "%RESULTS%\audit" --control "%RESULTS%\pair"
```

The replay script parses code and checks for the requested API and tests. It leaves execution of generated Python to a separate review step.
