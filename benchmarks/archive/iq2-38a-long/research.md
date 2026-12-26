# Which inference techniques transfer to Muse IQ2 on a 12 GB RTX 3060?

Reviewed 21 December 2026 against the IQ2 1M 38a and 38b-sparse text profiles. The [local results](README.md) are single-request measurements on one RTX 3060. The figures attributed to other projects come from their source, published data or documentation. No external engines, installers or model weights were run for this comparison. The [source index](research-files.csv) pins the 16 suggested projects and one additional Windows port by commit and file hash.

## Decisions for this machine

| Goal | First thing to test | Reason |
|---|---|---|
| Reduce long-document errors | Continue testing full attention for the question itself. Rerank candidates against real keys before committing to a smaller history. | The first answer token can already be wrong before the first speculative round. |
| Preserve full attention at lower cost | Borrow Oceanus’s staged reading and reuse buffers between phases. | Full-cache decode still spends a large part of the step reading older rows. |
| Faster Python | Test an 8- or 16-row verifier, widening only on a high-confidence continuation. | The measured Python answer accepted seven drafts in 91 of 193 calls. |
| Faster prose | Use extra candidates near the first uncertain token and measure time per committed token. | Only two of 1,039 calls accepted seven drafts. A longer identical path rarely helps. |
| Fit more useful work in VRAM | Try compact causal masks before increasing the ring or adding weights. | The populated 1M run had only 126 MiB free at its lowest sample. |

For exact names, flags and changing instructions I would start with the regular 38a profile. The Q4_0-only option is a promising way to preserve access to all pages. It changes their numerical precision. The fastest modes trade some coverage for throughput.

### How much quality did we actually lose?

The [source comparison](README.md#questions-about-real-code) puts the same eight questions after 88,181 tokens of real C++ source. The names of the files, token hashes and visible answers are available in the [primary records](source-questions.csv). The first six answers were direct and the last two allowed reasoning.

| 38a control | Q4_0 only | Sparse prefill, full decode | Recall | 38b (question) |
|---:|---:|---:|---:|---:|
| 8/8 | 8/8 | 6/8 | 5/8 | 8/8 |

Q4_0 alone kept every answer on this set. Both fully sparse modes missed the same three lookups. One example was `repeat_penalty`, whose alias was explicitly defined. The matcher helped on a fourth question about an invalid input that should leave a default unchanged. Neither the eight answers nor the earlier nine easy code lookups establish a general accuracy percentage.

The 262K competing-record test also showed a gap. Restoring rare phrases recovered all three named records within the extended limit. On ordinary numbered records the matcher recovered four of six anywhere in the reply, three in position, and neither full list exactly. Ordinary 38a returned both lists correctly. The [reference-line replay](source-evidence.csv) found that term matching alone did not reserve the alias page even with the question isolated. It did reserve the page with both defaults, one of which was still wrong.

**Why the final prompt tokens matter.** In this server, the last prompt forward pass supplies the logits for the first generated token. The `full` configuration uses a sparse budget above eight query rows, which includes many question batches. History already encoded sparsely is also retained when later queries read every row. The number of rows, rounding and the timing of the switch all matter. Merely switching during generation cannot reconstruct missing dependencies in earlier states.

**A control we could test directly.** I added an opt-in `question` path to the live server. It starts full attention up to 128 tokens before the prompt ends. Earlier prompt rows use the same sparse prefill as `full`. This does not depend on where the evidence is stored. It uses only the remaining prompt length. Already cached rows are preserved.

On the original hard 262K prompt this path recovered **3/3 named codes** within the 192-token limit and **6/6 numbered codes** with both lists exact. It processed 262,144 tokens in 590.14 s (444.21 tok/s), then generated the 117-token answer at 31.79 tok/s. Ordinary 38a took about 1,501 s (174.69 tok/s) and generated 108 tokens at 23.95 tok/s. In direct-answer mode the new path returned the correct three codes with extra text. See the [four-way comparison](README.md#competing-codes-and-continuous-writing).

This is a narrow positive result. The new mode still uses approximate prefill and the full scan costs more during generation than a sparse scan. It has been evaluated on real documents at 88K and 262K. The real 512K and 1M results in the main table belong to `38b-sparse`. The question switch alone cannot guarantee correct long-context reasoning.

## History selection and movement

### 1. ACO is the best lead for finding relevant pages

The [Qwen4 benchmark](https://github.com/vanwho/aco-buun-llama-cpp/blob/dd3f10cf0cc3a2d3756b8a26f8eb9d9921ab3380/benchmarks/qwen4-35b-a3b/README.md#L10-L76) is a useful timing design. At 1,048,576 occupied tokens it reports 55.51 tok/s as the median of seven cached replies. The 352.16 tok/s prefill figure describes the last 262,148-token append. Qwen4 supplies its own sparse index. The CPU comparison also uses another cache format. The 11.8× ratio cannot predict a gain on Muse.

The more transferable part is the [dense Qwen3.8 path](https://github.com/vanwho/aco-buun-llama-cpp/blob/dd3f10cf0cc3a2d3756b8a26f8eb9d9921ab3380/docs/aco.md#L55-L126). It shortlists pages from compact summaries, scores actual keys for the candidates and fixes the resulting historical view for a turn. It can replay the question against a changed selection. The [router](https://github.com/vanwho/aco-buun-llama-cpp/blob/dd3f10cf0cc3a2d3756b8a26f8eb9d9921ab3380/src/llama-kv-router-job.cpp#L146-L235) checks content versions, the [scoring state](https://github.com/vanwho/aco-buun-llama-cpp/blob/dd3f10cf0cc3a2d3756b8a26f8eb9d9921ab3380/src/llama-kv-router-ranking.h#L10-L48) accumulates stable attention mass and the [pager tests](https://github.com/vanwho/aco-buun-llama-cpp/blob/dd3f10cf0cc3a2d3756b8a26f8eb9d9921ab3380/tests/test-kv-pager.cpp#L293-L388) distinguish physical relocation from logical content changes. The documented four-probe shortcut uses a Qwen-specific prefix. Muse would need to run its own leading local-attention blocks.

**First Muse experiment.** Use several probes from the *committed question*, including the last meaningful tokens. Shortlist candidate pages with the current bounds and lexical hints. Rerank that shortlist using the actual Q4_0 keys from one or two representative global layers. Reading K alone for 128 pages of 256 rows in one layer would move 4.5 MiB before overhead. Give evidence pages a minimum lifetime through the answer while keeping some per-layer adaptive slots. Compare that with freezing the entire set. Recompute the question after a selection change and invalidate reservations after edits or rollback. A speculative sibling, rejected token or later query must never choose history for an earlier token.

### 2. Oceanus is the best lead for a full-history path

[Oceanus](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/41731d90d64188f27a7295d7e6638c8543be654b/README.md#L518-L595) overlaps transfers of upcoming layers with current compute, keeps the encoded history in RAM, and uses resident pages, a reusable ring and shared workspace. Its [prefetch plans](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/41731d90d64188f27a7295d7e6638c8543be654b/src/llama-kv-stream-prefetch.h) and [handoff to the next consumer](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/41731d90d64188f27a7295d7e6638c8543be654b/src/llama-kv-stream-model.cpp#L229-L263) are more useful here than its Qwen and Gemma speed numbers. Its [runtime sizing probes](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/41731d90d64188f27a7295d7e6638c8543be654b/benchmarks/find-max-arena.py#L1-L54) account for memory needed when a graph actually runs.

The 38a extension already transfers dense strips asynchronously within a layer. Its sparse path can fetch known fixed pages while ranking the rest. Next, stage **one strip** of the next global layer during intervening sliding-window work. Reuse that allocation between prefill and decode. Dense history is predictable. For sparse history, prefetch only stable pages or use a separate, discardable prediction. Measure useful bytes, discarded bytes and event waits. There is no transfer benefit if a buffer is staged and then read again over PCIe.

Oceanus also [qualifies mixed Q8 keys and Q4 values](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/blob/41731d90d64188f27a7295d7e6638c8543be654b/README.md#L68-L80). That would occupy 5,408 MiB here, 44% more than Q4/Q4. The local build currently pairs matching types in its verifier and compiled attention kernels. Mixed types require kernel and branch support. The perfect Q4-only score on this small source test lowers the priority of that extra traffic.

### 3. BasinKV and Quest refine the selector we already have

[Quest](https://github.com/mit-han-lab/Quest/blob/01c1623bf9395009520874e989e29f683203b357/evaluation/quest_attention.py) uses per-coordinate key minima and maxima to estimate the best dot product a page might contain. [The paper](https://arxiv.org/abs/2406.10774) motivates query-dependent selection. The local `muse-select.cuh` already uses the equivalent center-plus-radius calculation with alpha 1. Half-precision storage, normalization and page sharing matter in the actual ranking. A box bound can be loose because its best dimensions may come from different tokens.

[BasinKV’s selector](https://github.com/zellige-ai/basinkv/blob/f5262a7d978e392f50db947af8769dd1ac7e10c1/src/oasiskv/selector.py#L31-L97) can shrink the radius contribution and pass a page score to its immediate successor. Its [CUDA implementation](https://github.com/zellige-ai/basinkv/blob/f5262a7d978e392f50db947af8769dd1ac7e10c1/integrations/llamacpp/oasiskv_ggml_cuda.cu#L607-L627) implements that one-hop rule. The [tuning guide](https://github.com/zellige-ai/basinkv/blob/f5262a7d978e392f50db947af8769dd1ac7e10c1/docs/TINKERING_AND_TUNING.md#L39-L46) keeps alpha 1 for heads below 256 dimensions, which includes Muse’s 128. Copying a 0.25 recommendation from a wider head is a poor first test.

Keep the 32,768-row budget fixed. Reserve a few neighboring subpages when an identifier sits near a boundary, then measure how often that displaces useful evidence elsewhere. Test finer ranking inside a coarse shortlist before shrinking every page. A global change from 256 to 64 rows would increase the current FP16 index from 52 to 208 MiB and exceed the 4,096-page sorting limit. An INT8 index is worth testing separately from INT8 cache transfers. The current Q4_0 cache already moves fewer bytes than INT8.

### 4. TierKV, ReVolta, ShadowKV and MagicPIG

| Project | Useful detail | Fit here |
|---|---|---|
| [TierKV](https://github.com/arczhi/llama-tierkv/blob/741f80cac90bcb1e66f41c230c0995f7513ce71f/src/llama-kv-pager.cpp#L454-L482) | A query token’s frequency reduces its influence. It moves 64-row blocks and supports attention-based retrieval. Its [22.70 tok/s at 262K](https://github.com/arczhi/llama-tierkv/blob/741f80cac90bcb1e66f41c230c0995f7513ce71f/README.md#L121-L142) excludes speculation. | The current matcher already handles rare tokens and phrases. The useful next step is an explicit question boundary and independent attention evidence. |
| [ReVolta](https://github.com/Leonccaa/ReVolta/blob/c34f1366c75839306122313f539a5607c3155127/docs/kv-offload.md#L225-L236) | The hybrid model keeps the sparse index on the GPU and history in RAM. Its [staged writes](https://github.com/Leonccaa/ReVolta/blob/c34f1366c75839306122313f539a5607c3155127/vllm/models/qwen4_exp/nvidia/host_kv/staged_write.py#L397-L417) sequence host copies after producers. | Apply the ownership and rollback tests to accepted draft rows. The native QSA dependency and [concurrency schedule](https://github.com/Leonccaa/ReVolta/blob/c34f1366c75839306122313f539a5607c3155127/docs/dynamic-speculative-decoding.md#L3-L16) do not apply directly to a single Muse request. |
| [ShadowKV](https://github.com/ByteDance-Seed/ShadowKV/blob/e51904cdeab7d4d34013370f09f2cf5fcd655e15/models/kv_cache.py#L195-L215) | [Low-rank pre-rotation keys](https://arxiv.org/abs/2410.21465) plus selected value fetches. | An FP16 factor of shape `1,048,576 × rank` for 13 layers alone costs 26 MiB per rank. Even rank 8 costs 208 MiB. Measure reconstruction error offline before considering this. |
| [MagicPIG](https://github.com/Infini-AI-Lab/MagicPIG/blob/ac9aa36c866330ca6ad2ce342a7848d7df6f49bb/models/attnserver.py#L287-L315) | [Hash-based sampling](https://arxiv.org/abs/2410.16179) on CPU plus local GPU attention can cover mass outside the top pages. | Its [CPU implementation](https://github.com/Infini-AI-Lab/MagicPIG/blob/ac9aa36c866330ca6ad2ce342a7848d7df6f49bb/README.md#L57-L63) expects AVX-512. This i5-14400F exposed AVX2 and no AVX-512F. An AVX2 implementation, sampling correction and a memory budget for the index would all be needed. |

### What fits in 12 GB?

For this model, each global row has 2 KV heads × 128 dimensions × K and V. Q4_0 stores 18 bytes per group of 32 numbers. Q8_0 stores 34. Across 13 global layers, one million binary rows occupy **3,744 MiB** or **7,072 MiB**, including block scales. The 39 sliding layers stay on the RTX with 2,304 allocated Q8_0 rows, about 46.6 MiB. The five draft layers use another 23.9 MiB for their local caches. The actual model window and padded allocation differ.

| Allocation or read | Q4_0 global K and V | Implication |
|---|---:|---|
| A complete 1M layer | 288 MiB | Two new whole-layer staging buffers would require 576 MiB. |
| Recent mirror at 8K, 16K or 32K | 29.25, 58.5 or 117 MiB | Doubling adds 29.25 MiB. Quadrupling adds 87.75 MiB. This helps only when a read hits the mirror. |
| 32K selected per layer across all 13 layers | 117 MiB per verification pass | One selection serves the group of eight query rows with different branch masks. |
| Selected history outside the recent 8K | 87.75 MiB per pass | Logical payload before CPU work, metadata, cache hits, transaction overhead and alignment. |

## DFlash2 and CUDA execution

### What holds back this exact build?

[Two continuations](followup.csv) followed the same real 262K conversation. The server confirmed grouped greedy verification and asynchronous branch compaction. Its n-gram drafter proposed nothing in either answer. Subtracting consecutive DFlash2 counters gives these [per-answer numbers](rounds.csv).

| Task | Generated | DFlash2 calls | Timed tokens per call | End-to-end ms per call | Calls accepting all seven | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Story | 2,560 | 1,039 | 2.46 | 67.40 | 2 | 36.54 |
| Python LRU | 1,109 | 193 | 5.74 | 66.84 | 91 | 85.90 |

Time per call divides total decode time by the recorded DFlash2 calls. It includes verifier, copies, CPU and sampling work. Timed tokens exclude the first token from prefill. The per-position rates in the log were rounded to three decimals. For each cumulative snapshot I enumerated integer counts consistent with the rounding, the first-position count and total accepted drafts. All valid combinations gave the same seventh-position count after differencing.

At the current 66.84 ms for Python, 125 tok/s would require **8.36 timed tokens per call**. A 25% cost increase raises that to **10.44**. If every one of the 91 calls that reached seven accepted eight more drafts for free, the *same recorded calls* would average 9.51 tokens each. For prose that calculation gives 2.48. These are arithmetic sensitivity checks on the observed calls. Actual additional tokens change later contexts and the number of rounds. A 16-row tree can also rescue failed early branches.

**Local wiring matters.** The [IQ2 patch](../../../src/iq2/muse.patch) already has cumulative-path ranking, prefix sharing, branch masks and accepted-row compaction. Search it for the following anchors.

| Code location | Consequence |
|---|---|
| `tools/server/muse-branch-pick.h`, `muse_branch_plan` | The builder accepts 8 or 16 rows. It ranks prefix-closed paths from a 16-way lattice. |
| `tools/server/server-context.cpp`, `batch.view.size() == 8` | The active grouped server path requires eight rows. Just changing `--spec-draft-n-max` to 15 can bypass it. |
| `ggml/src/ggml-cuda/muse-lc.cuh`, `budget` and `src/muse-term-pages.h`, `select` | More than eight rows take the prefill budget and bypass lexical hints. A wider verifier needs a real distinction between prefill and verification. |
| `tools/server/muse-adaptive.h` and `muse-next-state.h` | There is already policy code. Its presence does not establish that wider verification runs. Instrument the actual branch and measured per-shape cost. |

### 5. Glimmer Turbo is the first code reference

Its [launcher](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/run.sh#L9-L14) sets a 15-token draft maximum and a **32-row ceiling**, with growth thresholds 0.01, 0.5 and 0.8. The [builder](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/patches/glimmer-turbo.patch#L1341-L1378) evaluates whether to grow at 8, 16 and 24 positions. Its fitted probabilities, history continuation and recent entropy inform expansion. Those probabilities should be checked against the compact IQ2_S draft. A simple depth histogram and observed time per shape are a good training-free baseline.

I recalculated the [stock](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/bench/results/stock.json) and [optimized](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/bench/results/turbo.json) public results with the authors’ [pooling method](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/bench/bench.py#L59-L81). The [full recalculation](turbo-check.csv) includes a column using the local convention of excluding the first token per answer. The original runs use an RTX 3090, official INT4, Q8_0 KV, temperature 1, top-p 0.95 and top-k 64.

| Workload | Stock tok/s | Optimized tok/s | Stock tokens/step | Optimized tokens/step |
|---|---:|---:|---:|---:|
| Write code | 102.6 | 175.6 | 3.07 | 3.92 |
| Edit code | 133.5 | 252.6 | 3.95 | 5.69 |
| Prose | 79.0 | 133.4 | 2.32 | 3.00 |
| All nine prompts | 113.1 | 191.6 | 3.37 | 4.32 |

The 54 stock and 81 optimized generations were 700 tokens each. Pooled step time fell from 29.78 to 22.52 ms. Roughly 1.28× more tokens per step combined with 1.32× more steps per second. Assigning the entire speedup to tree width would double count. The largest reported prompt-processing count in those data is 25,241, with a 262K allocation. The [README](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/README.md#L10-L40) documents the GPU tuning and run-to-run variation.

The [pinned inputs](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/versions.env) use a different llama.cpp revision and two official Q4_K files. The [special INT4 packing](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/README.md#L114-L121) relies on a common scale and offset in each block. IQ2_XS uses a different representation. The portable parts are the tree policy, [candidate shortlist](https://github.com/NevermindNilas/glimmer-turbo/blob/ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c/patches/glimmer-turbo.patch#L3221-L3243), GPU top-k and tests. Preserve exact target verification and compare the cost of the existing reduced vocabulary before adding another shortlist.


### 6. One Windows port is especially relevant to masks

[Glimmer Turbo for Windows](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/c6a4635c55c3b981f1419ac73d422016af918a19/README.md#L30-L46) separates the type for global KV from the sliding window. Its [attention patch](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/c6a4635c55c3b981f1419ac73d422016af918a19/patches/glimmer-v030-longctx.patch#L467-L607) reconstructs visibility from positions. That is a promising way to reduce full-width mask movement. Its [1M-window record](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/c6a4635c55c3b981f1419ac73d422016af918a19/results/glimmer_v030_512k_1m.json#L1281-L1329) has **856,289 real prompt tokens**, 468.47 prefill and 57.96 decode tok/s on a 24 GB 3090. The 256-token cap ended before the visible answer, so it cannot count as a successful final-answer retrieval under our scoring.

On the [505K comparison](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/c6a4635c55c3b981f1419ac73d422016af918a19/results/glimmer_v030_512k_1m.json#L928-L960), the same text was generated with different draft acceptance. The 60.94 to 54.40 ms step change is more informative than the headline decode difference. Several changes ran together. Local 38a already has a much smaller microbatch and quantized mask path. A single 1M × 64 FP16 mask is 128 MiB, or 16 MiB at eight queries. Those are logical sizes. The port’s reported 1,598 MiB VRAM saving at 1M cannot simply be subtracted from this build.

First prototype the ordinary causal path. For sparse gather, build only the selected mask using original physical positions. For speculation, additionally test ancestor membership. A position comparison alone would let some equal-depth siblings see each other. Compare every allowed position at holes, sliding-window wrap, partial pages, rollback, reused prefixes and the final 1M edge before timing. Keep the existing path for unsupported layouts. Test the port’s approximate query quantization separately.

### 7. B-Line has a draft we could test without training

The [B-Line table](https://github.com/nxtlvlyt/b-line/blob/af5574aa276e9568d281b43ff2250ca7399ab395/README.md#L37-L49) uses Intel Arc Pro B70s, different draft checkpoints and tree widths. The 318 figure is a four-card sampled median and 399 is a greedy median. Its [prefix caching notes](https://github.com/nxtlvlyt/b-line/blob/af5574aa276e9568d281b43ff2250ca7399ab395/docs/muse-gpu-preview.md#L12-L18) are interesting for repeated documents. A reusable checkpoint needs the target global pages, local rings and draft state at one consistent token boundary.

The stronger lead here is [DBlaze-P8](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8/blob/6ed92ca8d5dd4648dba220f1b8ea808e9677c9b0/README.md), a trained 2.77B Muse DFlash2 draft. The authors’ single-card, sampled, 23-position comparison reports a change from 158.5 to 165.4 pooled tok/s. The five-domain mix has a smaller gain. Their tests were on B-Line with Meta INT4. The model card flags that the GGUF file had not been benchmarked in llama.cpp by its authors.

I read the [Q8_0 file](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8/tree/6ed92ca8d5dd4648dba220f1b8ea808e9677c9b0) by byte range through its tensor directory. No weight tensors were loaded. The first 13,084,992 bytes have SHA-256 `e0c76ebd853e042ffc8bfd58b8be024c5587b2e0ff5aedc3b27277aa8241685f`.

* [All 81 tensor names and dimensions matched](draft-tensors.csv). So did the five tapped target layers, 16-position draft block, rank 256, top 16, 2,048-row window, token strings, types and merge table. P8 explicitly specifies a rotary dimension of 128 and a logit scale of 1.
* The pre-tokenizer names differ, `llama4` versus local `inkling2`. At the pinned llama.cpp revision both select the same base splitting rule. The local variant also enables whole-token handling. With a vocabulary-only file and no automatic special tokens, the local tokenizer produced [identical IDs on 24 inputs](draft-tokenization.csv), including all four source files and the eight questions. This is a sample of compatibility.
* The P8 file is 2,959,525,184 bytes versus 1,192,961,312 for the installed draft. Substituting the published weights directly would add about 1,685 MiB in file payload. Matching every existing tensor type would calculate to **1,192,961,344 bytes** with P8’s header. Disk size and peak VRAM differ.
* The [current converter](../../../src/convert.py) verifies one exact source. Its 35 matrix rules alone would leave 14 other tensors in different formats, including the three selector matrices. The Q8 version also cannot recover the original precision when widened back to BF16. A separate verified conversion from BF16 preserving the selector would be preferable. Check tensor orientation and logits against that reference. Leave the working draft and its hashes untouched.

A draft can help by proposing better words. It cannot restore facts that the target’s selected attention has missed. Compare P8 and the existing draft with the same target and the same active history, then check output agreement, accepted positions, step cost and VRAM. The 24 tokenizer cases provide no draft-acceptance or speed evidence.

### 8. Other inference engines

| Project | What the published result measures | Transferable detail |
|---|---|---|
| [Silex](https://github.com/rafaelkupper/silex/blob/a6824c83bb2f660ad3d0d0f08fd1b70b275fd658/README.md#L119-L126) | The 325 tok/s headline is a two-3090 coding median. The [279-token cache task](https://github.com/rafaelkupper/silex/blob/a6824c83bb2f660ad3d0d0f08fd1b70b275fd658/benchmarks/glimmer/single_stream_2026-12-20.json) on a single 3090 gives 234.5 greedy and 189.4 sampled with U4×S8. The lossless-weight mode on that task gives 199.7 and 129.7. | [24 tree positions include the root](https://github.com/rafaelkupper/silex/blob/a6824c83bb2f660ad3d0d0f08fd1b70b275fd658/src/glimmer/glimmer_dflash2.hpp#L63-L76), with at most 15 drafted tokens on a path. Compare [greedy and sampled expansion](https://github.com/rafaelkupper/silex/blob/a6824c83bb2f660ad3d0d0f08fd1b70b275fd658/src/glimmer/glimmer_dflash2.cu#L1850-L1992) and [phase timing](https://github.com/rafaelkupper/silex/blob/a6824c83bb2f660ad3d0d0f08fd1b70b275fd658/tests/test_glimmer_dflash2.cu#L102-L126). Its [U4×S8 weights](https://github.com/rafaelkupper/silex/blob/a6824c83bb2f660ad3d0d0f08fd1b70b275fd658/src/glimmer/glimmer_u4s8.cuh#L20-L57) are requantized in groups of 64. Replacing IQ2 with them would change the target. |
| [Muse Glimmer CUDA](https://github.com/filliptm/muse-glimmer-cuda/blob/c1fe35b4400c7e755b3a3f6ee2cafb07292b5b04/README.md#L18-L30) | 428.2 tok/s is a Blackwell peak. The [saved HTTP run](https://github.com/filliptm/muse-glimmer-cuda/blob/c1fe35b4400c7e755b3a3f6ee2cafb07292b5b04/results/bench_http_dflash_w4a4_bf16kv.json) records 173.1 for Python, 128.3 for prose and 166.5 for stochastic sampling. Its 680.9 to 51.6 ms result reuses 4,621 prompt tokens. | Reuse target and draft state together, verify invalidation on edits and separate warm TTFT from steady decode. The SM120 FP4 instructions cannot be used on SM86. |
| [NInfer 4090](https://github.com/tensorninja/ninfer-4090/blob/00caff07fa7a62af0b854c7da7073ccaa3bd4d88/README.md#L418-L440) | 7,880 prefill tok/s is at 4,096 code tokens. The 175.6 tok/s single-stream DFlash figure uses K=15 on sampled chat replies. K=7 wins at eight streams. | Reuse the [acceptance and RNG invariants](https://github.com/tensorninja/ninfer-4090/blob/00caff07fa7a62af0b854c7da7073ccaa3bd4d88/include/ninfer/ops/speculative_round.h#L54-L74). Its [asymmetric 32-value KV groups](https://github.com/tensorninja/ninfer-4090/blob/00caff07fa7a62af0b854c7da7073ccaa3bd4d88/docs/maintainer/muse-glimmer-1.5-30b-model.md#L155-L170) use 20 bytes, whereas local Q4_0 uses 18. The codecs are distinct. |
| [Meta Muse Inference](https://github.com/meta-models/muse-inference/blob/3b5f4d2c176cfd2a0e26d38f4eef993bda743196/README.md#L5-L67) | CUDA INT4 is documented for SM80+, NVFP4 for SM120. The listed NVIDIA environment uses Linux and packaged ExecuTorch models. | Use the [assistant loading rules](https://github.com/meta-models/muse-inference/blob/3b5f4d2c176cfd2a0e26d38f4eef993bda743196/python/src/muse_inference/glimmer.py#L338-L363) and [official GGUF model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) for reference behavior. This package does not supply the IQ2 Windows graph. |
| [Hyperflare](https://github.com/aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare/blob/d8e1f563161561f2ee7c2805342bd72b0bee675e/README.md#L135-L140) | Its 5090 row gives 259.65 for code, 164.11 for prose and 211.88 across four prompts. | The [two-stage head](https://github.com/aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare/blob/d8e1f563161561f2ee7c2805342bd72b0bee675e/README.md#L42-L49) screens with signs and refines 1,024 rows. It saves about 0.94 ms per round in that test and costs 2,726 MiB. Here the smaller existing selector is the place to optimize. |
| [Pulsar](https://github.com/loopai-hq/pulsar/blob/1d8b9608e6b4b6e0652244d5f8984cbfcc57a3ff/README.md#L30-L33) | 145–156 tok/s is editing on an M5 Max. Chat is 72–121. | Its [GPU-side candidate and edge selection](https://github.com/loopai-hq/pulsar/blob/1d8b9608e6b4b6e0652244d5f8984cbfcc57a3ff/runtime/ops/DraftSelector.cpp#L126-L160) is worth comparing with the local CPU branch builder. Measure transfer and synchronization first. Metal kernels do not execute under CUDA. |

## How I would decide what to keep

1. **Retrieval first.** Preserve the same question IDs and reserve space for the visible answer. Compare page coverage, exact values in order, wrong answers relative to dense 38a, unsupported answers and total time including prefill. Include unseen files, aliases, amendments, paraphrases, conflicting values, and absence. Rerank and freeze are separate experiments.
2. **Decode second.** Alternate 8 and 16 rows on identical occupied contexts. Record draft, verifier, copies, compaction, accepted depth and wall time. Compare original writing, new code, edits and JSON separately. A branch is worthwhile only when it improves accepted tokens per millisecond. Test greedy correctness against the same attention setting, then test the sampled distribution across seeds. Sparse attention changes the target used for that check.
3. **Memory and traffic.** Benchmark compact masks with the old query precision. Then test one next-layer strip on dense requests. Record peak allocated memory, memory actually free, time blocked on copies and total bytes read. Use GPU counters only where available. A cold read, an appended chunk, a cached follow-up and a synthetic width are four different measurements.

Keep the optimized modes optional until larger held-out comparisons justify changing the default. The source citations and measurements here support these experiments. They do not establish an upper bound for this GPU.
