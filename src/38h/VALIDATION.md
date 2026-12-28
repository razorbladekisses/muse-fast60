# IQ3 38h

This opt-in profile adds four training-free changes to 38f-fastpp. It uses the same GSQ-RCO IQ3_XXS target, mixed DFlash2 draft, single GPU and 1,048,576-token window. The default launcher still selects 38f-fastpp.

| Switch | Live behavior |
| --- | --- |
| `salience` | During fresh long-prompt prefill, sample about one position per 64 tokens. CUDA reduces the target logits to the actual next token's log probability and the two highest log probabilities. The detector scores changes in predictability, close alternatives and confident mistakes. |
| `surprise` | Feed page scores into sparse attention. At most 16 pages and one eighth of the historical budget go to unexpected passages. Keep the protected question pages, prefix, recent window and room for the current query. |
| `retain` | Replace the frozen evidence copy with a four-way GPU cache of up to 64 pages of 256 tokens per global layer. Prioritize question evidence and surprising pages on admission. Invalidate overwritten rows and read misses from the existing KV store. |
| `edit` | For cached text prompts from 16,384 tokens, add spaced sliding-window and draft checkpoints at existing batch boundaries. Compare token IDs, restore a valid checkpoint inside the unchanged prefix and recompute from its last token. Never copy an old suffix past an edit. |

Scoring starts on single-slot text requests longer than 65,536 tokens. The last 128 prompt tokens keep the question pass. The probes add prefill work and never go to the sampler. The complete backing KV store still grows with context. The 512 MiB checkpoint admission limit applies to extra edit snapshots and leaves normal server checkpoints enabled.

**Saved slots** keep the existing format. A cold restore has no saved model scores. Until new prefill produces them, page ranking uses uncommon token transitions in the restored text. Same-process reuse keeps model scores only for matching complete pages. A restored slot therefore cannot test fresh scoring of its stored prefix.

## Validate without inference

From the repo root in the build environment described in [INSTALL.md](../../INSTALL.md), use a separate fresh tree at the pinned upstream revision `88405c1af`. Keep the tree for 38f-fastpp intact.

```powershell
python src/apply.py iq2 $tree
python src/38g/apply.py $tree
python src/38h/apply.py $tree
.\build\build-38h.cmd $tree
python -B tests/38h/check.py $tree --runtime
python -B tests/38h/check.py $tree --checked
python -B src/run.py iq3 38h --models $models --dry-run --verify-runtime
```

The checks cover the CPU policies, the real server prompt splitter, a delayed probe queue, reduction math, edits, rewrite invalidation and compiled runtime markers. The second pass enables compiler and standard library runtime checks. To also check patch application, rollback and profile isolation, run `python -B validate.py $cleanTree` on a separate unmodified upstream tree.

## Optional live checks

When ready to load a model, run `python src/run.py iq3 38h --models $models --key-file $key --38h-validate`. This mode checks a sampled row against an FP64 reference, confirms reserved pages survived selection and compares gathered KV and masks with the backing store, including the first GPU bank hit. It also logs edit checkpoint creation and reuse. These checks synchronize the GPU, so omit the flag for timing.

Use `--38h-only none` to run the 38f-fastpp settings in the 38h binary. Select individual features with `--38h-only salience,surprise` or remove them with `--38h-disable retain,edit`. Salience alone collects observations. Surprise alone uses the token-based ranking. The two together use model scores. No training or weight conversion is added.
