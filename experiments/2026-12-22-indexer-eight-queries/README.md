# Eight query rows a block in the prefill indexer

**Status: not compiled at this setting, not measured on a GPU.** Base commit: `31c4a3e2690`, on candidate-88's r4 image.

**One variable:** `row_group` of the prefill index scorer, 6 to 8.

## Why

In prefill, the indexer scores 256 query rows a launch against every cached key. Rows of one request share the same keys, so the scorer reads each key block once for a group of rows. Today a group is six rows, which makes 43 groups a launch, the last one part-filled. Eight rows make exactly 32 full groups: a quarter fewer blocks and a quarter fewer key reads.

## Change

None in the code. `indexer_score_blockmax_v41` already takes `row_group`, so the bundle compiles the serving kernel at 6 and at 8. If 8 wins, the change is the constant `_BLOCKMAX_PREFILL_ROW_GROUP`.

## Risks

- **Small ceiling.** Scoring is about 1.6% of prefill kernel time, so a perfect quarter saved is under half a percent of prefill.
- Eight rows need more registers a thread, and four blocks share an SM. Decode found that this can cost more than the shared reads save ([record](../2026-11-21-decode-indexer-multirow-kpool/README.md)). The script counts spill instructions if the image has `cuobjdump`.
- The slow path runs for a chunk of keys that ends past the shortest row of a group. A wider group takes it slightly more often.

## To run

`kernel.json` runs the bundle on dgx1 and dgx4. It needs no build. It times the scorer alone and the whole selection at 16K, 64K, 128K and 256K tokens of context.

**Pass:** the same bytes everywhere, no new spills, and the whole selection at least 5% faster at 64K tokens and above on both nodes. Otherwise keep six.

## Results (`r5`, `dgx1` & `dgx4`)

- **Byte parity:** `0` launches with different bytes across `16K..256K` context (`dgx1` and `dgx4` agree).
- **Speed (`row_group = 6` vs `8`):** `8` is slower at every context length (higher per-thread register footprint across 4 blocks/SM):
  - `16,384` tokens: `score` `132.1 -> 153.5 us` (`-13.97%`), `select` `177.0 -> 191.7 us` (**`-7.69%`**)
  - `65,536` tokens: `score` `348.0 -> 364.6 us` (`-4.57%`), `select` `405.8 -> 422.9 us` (**`-4.05%`**)
  - `131,072` tokens: `score` `653.8 -> 680.9 us` (`-3.99%`), `select` `725.8 -> 752.0 us` (**`-3.49%`**)
  - `262,144` tokens: `score` `1,238.8 -> 1,248.5 us` (`-0.78%`), `select` `1,325.5 -> 1,334.3 us` (**`-0.66%`**)
- **Conclusion: drop (keep `row_group = 6`).**
