# IQ3 38k

38k is an optional overlay for **38i**. It leaves the target, mixed IQ2_S DFlash2 draft, one-device placement, 1,048,576-token window, sampling defaults, verification logic and slot format unchanged. The usual profile remains 38f-fastpp.

## Build

Start with an isolated copy of the pinned llama.cpp tree with the IQ2, 38g and 38i overlays applied in that order. Set `SOURCE_TREE` to this copy and `PARENT` to a separate clean 38i tree. From the repository root, use a Visual Studio x64 prompt with CMake, Ninja and CUDA available.

```bat
python -B src\38k\apply.py "%SOURCE_TREE%"
call build\build-38k.cmd "%SOURCE_TREE%"
python -B tests\38k\check.py --source "%SOURCE_TREE%" --parent "%PARENT%" --cuda --runtime
python -B tests\38k\check.py --source "%SOURCE_TREE%" --checked --only host
python -B src\run.py iq3 38k --models "%MODELS%" --dry-run --verify-runtime
```

The installer checks the file sizes after normalizing line endings and checks the source lines of every changed region before writing. Its `--verify` and `--reverse` modes check the installed files and restore the parent respectively. Use the dry run to check the installed runtime without opening weights.

## Controls

Use `--38k-only none` as the 38i control on this binary. For individual switches, use `--38k-only dual,groups` or `--38k-disable rerank,span`. The six switches below are enabled by default.

| Switch | Behavior |
|---|---|
| `dual` | Rank pages independently by their key bounds and by the midpoint of those bounds. Both use the existing per-page metadata. |
| `groups` | Give each KV group a separate candidate list. Query-dependent score contrast can grant extra nominations to one group. Attention still uses a shared final page list. |
| `rerank` | Read actual Q4 keys from at most 32 shortlisted pages during eligible sparse decode. Score the anchor against each 16-row tile and rank by the strongest visible match. |
| `span` | When a peak lies on the first or last four-row boundary, consider the adjacent page. This can request key scoring even when reranking is off. |
| `fused` | Share one Q4 tile across 8 or 16 queries and 16 attention heads per KV group. Populate 38i's GPU bank while reading the selected pages and reduce FP32 partial softmax states. Unsupported layouts retain the packed path. |
| `stream` | Read and write eligible contiguous Q4 slot runs directly through the CUDA backend's mapped host allocation. Other tensors continue through llama.cpp's ordinary file path. |

`--38k-full-prefill` is separate and off by default. It processes every visible mapped KV row for new prompt tiles. Compatible tiles use bounded transfer strips and FP32 softmax accumulation. The full question observer, speculative decode controller and model's sliding windows keep their 38i behavior. Restoring a slot preserves how the saved prefix was originally computed. Full prefill cannot retroactively change that prefix.

`--38k-greedy` sets the default temperature to zero. `--38k-validate` enables 38i diagnostics, checks page ordering and protected ranges, and compares initial fused outputs at each width to packed attention on the same selected pages. Diagnostics add synchronization and extra copies.

## Limits and coverage

The page selector adapts [HorizonKV's box and midpoint idea](https://github.com/ashhart/HKV) to the 256-row pages of the existing Q4 cache. It works from the first query in the tile. The two-channel ranking does not inspect later speculative branches. New nominations use at most half the unreserved selection budget. Sinks, recent rows, and question evidence keep priority. This remains approximate attention. A reranked page has been checked against its actual keys, but an omitted page may still contain relevant text.

The SSD path removes the additional host staging copy for eligible runs during slot save and restore. Live KV still occupies mapped RAM. There is no disk paging in the decode loop and no change to the cache file format.

The checks use generated tensors. They cover the launcher, overlay reversal, routing through 4,096 pages, masked keys, Q4 decoding, cache fills and hits, prompt strip boundaries, and the linked CUDA graph. The graph checks use small temporary files and do not load a model or use existing snapshots. They establish software correctness on the fixtures only. They do not measure speed or long-document answer quality.
