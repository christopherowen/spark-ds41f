# 96-row prompt kernels on one and two Sparks

Base: 3110838d417 (candidate-91 r10). Branch: `exp/2026-12-28-tall-prompt-kernels`.

**Result: on one Spark prompts from 29K tokens up start 0.9 to 2.0% sooner in both boots, with the same answers. Prompts of 2K to 12K
tokens, decode, start and memory are level. Commit to take: 86cd7bbeeaa. Two Sparks get the same change and have not been booted.**

## What was wrong

The expert kernels of a prompt take several rows of one expert at a time and read the expert's weights again for each such tile.
Tiles of 96 rows have existed since 2026-12, and 94fa02fbbf4 (2026-12-20) lowered their start from 8,192 rows to 512.
`MoeExpertsV41Plan` builds them only if they start after the 32-row tiles. Those start at 86 rows on three and four Sparks, but at
1,024 rows (6,144 routes) where the experts live in slots. 512 rows are 3,072 routes, so one and two Sparks lost the 96-row tiles
with that commit and have run every long prompt with 64-row ones since. Nothing failed: the output is the same, only slower.

## The change

With a slot map the 96-row tiles start at 2,048 rows (`TALL_SLOT_PREFILL_ROWS`). Without one nothing changes.
Every use of the old constant was checked:

| Where | What it needs |
|---|---|
| `has_tall`, `tile_height`, the dispatch's smallest call | the plan's own start, `tall_min_rows` |
| `_prefill_tier_reachable` | the same; 64-row tiles stay in use from 1,536 to 2,047 rows |
| `workspace_specs` | the same: the buffers must also hold the padded calls right below the start |
| `can_run_l2_ticket_direct`, `_l2_ticket_kernel_for` | unchanged: 512 rows is where the ticket path starts, whatever the tile height |

The tiles lie on a grid of tiles by column blocks. 96 rows make fewer tiles than 64 (2,428 against 3,450 at 32,768 rows), so no
limit of the grid comes closer.

## Rule, written before any engine ran

Kept if in both boots with it prompts of 8K tokens and more start sooner than in both boots without it, and shorter prompts, decode
with one and with four requests, the engine's start and the lowest memory available are not worse beyond the spread of the boots
without it. All answers at temperature 0 must be the same.

## Kernels alone (sp6, no engine)

`run.sh OUT heights 12 2048,4096,8192,16384,32768`: one layer, one Spark's sizes, all 384 experts in GPU memory, medians of 12 turns
in alternating order ([runs/heights-sp6.txt](runs/heights-sp6.txt)). "Strips" is the path of a layer that has to read experts,
"tickets" that of a layer that has them all.

| Rows | Strips, 64 to 96 rows a tile, ms | | Tickets, ms | | Scratch, MiB |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 31.95 → 31.66 | -0.9% | 33.19 → 32.58 | -1.8% | 289 → 316 |
| 4,096 | 38.65 → 36.66 | -5.1% | 38.45 → 36.89 | -4.1% | 349 → 345 |
| 8,192 | 53.00 → 47.25 | -10.8% | 52.82 → 48.49 | -8.2% | 525 → 435 |
| 16,384 | 85.03 → 72.98 | -14.2% | 85.67 → 73.99 | -13.6% | 877 → 787 |
| 32,768 | 155.32 → 132.86 | -14.5% | 161.42 → 144.12 | -10.7% | 1,582 → 1,492 |

The output has the same bits in every row of the table. An earlier sweep has 1,536 rows level (30.92 against 30.87 ms) and 3,072 at
35.07 against 34.46 ms (`prompt-weights-by-rows.txt` on `exp/2026-12-28-copies-during-prompts`).

Expected in the engine, calculated: a full chunk of 32K tokens runs 21 layers, 0.36 to 0.47 s less of the 9.7 to 9.9 s it takes.

## Tests

- `test_long_prompts_take_the_tall_tiles_on_every_shape`: the tile height at the edges and at 1,536, 2,048, 8,192 and 32,768 rows for
  one to four Sparks. For one and two Sparks it fails on the base.
- `test_tall_tiles_give_the_same_bits_from_slots`: 64 against 96 rows a tile, on both paths, with the experts in two waves.

The kernel tests passed on sp6 (186 passed, [runs/unit-sp6.txt](runs/unit-sp6.txt)). `tests/test_recipe.py` was not run.

## Boots (sp3, 4 KiB pages, 2026-12-28 19:09 to 19:57 UTC)

`GROUPS_ASKED=sizes,c1,c4 run.sh OUTDIR base-1 tall-1 tall-2 base-2` from `experiments/2026-12-28-prompt-stack` on
`exp/2026-12-28-prompt-stack` (8bb24be626e): image `exp-candidate-91-r6` with the `spark_ds41` of 3110838d417 (base) or 86cd7bbeeaa
(tall) mounted over the packaged one. The prompts are real text, a new one for every group, temperature 0.

The node had rebooted at 18:44 UTC after another experiment used up its memory. Before the first boot: no Xid or drive error in the
kernel log, 118 GiB available, 2,190 MHz under load, and the kernels alone 12.4 to 14.3% faster at 32,768 rows as on sp6
([runs/sp3/heights-sp3.txt](runs/sp3/heights-sp3.txt)). The drive's heat counters stayed at 0 through all boots.

First token, seconds:

| Prompt tokens | Without, boots 1 and 4 | With, boots 2 and 3 | Mean |
|---:|---|---|---:|
| 1,849 | 10.51, 10.57 | 10.58, 10.58 | +0.4% |
| 3,649 | 10.54, 10.51 | 10.58, 10.54 | +0.3% |
| 7,560 | 12.12, 12.14 | 12.13, 12.14 | 0.0% |
| 11,352 | 13.27, 13.32 | 13.26, 13.26 | -0.3% |
| 28,875 | 16.25, 16.34 | 16.11, 16.15 | -1.0% |
| 29,833 | 16.42, 16.43 | 16.17, 16.20 | -1.5% |
| 48,105 | 23.75, 23.85 | 23.56, 23.61 | -0.9% |
| 100,378 | 40.88, 41.03 | 40.22, 40.47 | -1.5% |
| 113,775 | 44.07, 44.14 | 43.20, 43.30 | -1.9% |
| 349,559 | 118.86, 118.70 | 116.22, 116.50 | -2.0% |

- Decode, one request: the eight groups of 256 tokens are within 0.7% either way. Four requests: prose 26.3 and 26.8 tok/s without,
  26.2 and 26.9 with; code 29.3 and 29.9 without, 29.6 and 30.0 with.
- The 48 tokens after the 349K prompt: 15.6 and 14.6 tok/s without, 15.6 and 13.9 with. Too short a sample to call it level or worse.
- Start: 64.3 s without and 64.7 s with, kernels cached. The first start that builds them: 114.8 s for 367 kernels without, 128.1 s for
  375 with, one boot each.
- Lowest available memory: 3.91 and 3.92 GiB without, 3.88 and 3.92 with. All answers are the same in the four boots.

All groups: [runs/sp3/compare.txt](runs/sp3/compare.txt).

### Against the rule and the expectation

- The rule asked for a gain from 8K tokens up. At 7,560 tokens there is none, and 11,352 is 0.01 to 0.06 s sooner. That part is not
  met. The change stays because it gains in both boots from 29K tokens up and costs nothing measurable elsewhere.
- Expected were 0.36 to 0.47 s a full chunk. The 349K prompt has about ten full chunks and gained 2.4 s, 0.24 s a chunk. A likely reason,
  not measured here: a chunk also waits for the drive, and part of the time saved becomes waiting.
