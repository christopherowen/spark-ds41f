# Why a kernel setting wins only at certain row counts

- **Date:** 2026-12-28
- **Status:** kernels timed on one GB10 (sp2, 4 KiB pages, driver 580.196.07). In an engine on one Spark: answers equal, speed level, see "For candidate-91". No engine run on two, three or four.
- **Base commit:** `3110838d417` (candidate-91 r10). Image `spark-ds41f:exp-candidate-91-r7` with this checkout's `spark_ds41` mounted.
- **One variable a timing:** one change to one kernel, or to the choice between two kernels that write the same bytes.

## For candidate-91

Branch `exp/2026-12-29-kernel-limits-for-candidate-91`: this work merged into `3d00bb63515` (candidate-91 r16 with the proven changes). It has none of the commits that let kernels read file pages or
unlocked host memory. What the merge decided:

- `indexer.py`, the scorer of all positions: the candidate reads all inputs before the first store, this branch skips rows without text. Both are kept.
- `moe.py`: the 32-row and 64-row tiles start as below, the 96-row ones at 2,048 rows as in the candidate. This is the same combination as in `3474b662da9`.
- The index scorer is in with its three faults repaired and five blocks an SM. Four blocks were tried and dropped. The index
  part also exists on its own, with the rule that decode steps score all positions: `exp/2026-12-29-index-all-positions-alone-for-candidate-91`. Merged after it, this branch adds nothing to `indexer.py`.

Every kernel writes the same bytes as before.

| Shape | Acts | Measured | Engine run that is missing |
|---|---|---|---|
| One Spark | expert tiles at 256 to 1,535 rows; attention at 5 and 6 launched rows; index scorer, norm, `mhc_finalize`, look-ahead, route copy in every step | kernels, a pair of boots: level | none |
| Two | expert tiles at 512 to 1,535 rows; attention at 9 to 12; the other kernels as above | kernels | the same on the pair |
| Three | attention at 10 to 24 rows; the other kernels | kernels | two and four requests |
| Four | attention at 13 to 24 rows; drafter's head at 80 to 200 rows; the other kernels | kernels | the ring with three, four and 16 requests, four boots |
| Six and more | the other kernels; attention limits of eight heads as with sixteen | nothing | kernels with eight heads first |

**In an engine:** `exp/2026-12-29-kernel-limits-boots`, one Spark (dgx2), 29 December, together with the attention limits and the one-Spark expert tiles: all 67 answers the same as without, one and four requests and the first token at
130 to 4,000 tokens level. So the savings of the single kernels do not show in an engine on one Spark. Before the first token most of the time goes to the drive; for decode the reason is not known.

**Tests:** on this merge, `de15338cd45`, on dgx2 on 29 December in image `spark-ds41f:exp-candidate-91-r15-locked`, 12 files with 850 tests: column strips, `mhc`, drafter context, launch order, constant reads,
router, front, scale words, expert scale codes, linear, vocabulary, output projection. All pass, but for the one case below. They ran in two parts: 673 until the node was needed (672 passed, 1 failed), then the
last three files from their start, 260 passed. The files of the index and of the expert kernels ran on the two branches that contain this one: 88 passed, 1 skipped on
`exp/2026-12-29-attention-limits-for-candidate-91` and 239 passed on `exp/2026-12-29-expert-tiles-two-sparks-for-candidate-91`.

The first run had one failure, `test_deepseek_v41_tilelang_pdl.py::test_reader_waits_for_its_producer[True-eager]`, while other programs used the GPU. Alone on a quiet GPU it passed three times of three here and three of three on the
base `3d00bb63515`. It starts a reader too early on purpose and asserts that it overlaps its producer at least once. Other work on the GPU can prevent that, so this test needs a quiet GPU.
The newer commit `2e2010fee5d` adds only `test_block_scorer_on_decode_steps`. It passed on `3611e51ad76`, where the scorer is the same and only the rule when to use it differs.
The tests of 28 December ran on `8be3fd5a803`, before the merge: 801 passed, 2 skipped.

## Answer

A setting wins only at some row counts because the kernel, or the kernel chosen there, has a fault of its own at those counts. Where the fault could be fixed the setting is not needed.
All outputs below are the same bytes as the base commit's.

| What stays on this branch | Why only there | Gain (base > new) |
|---|---|---|
| **Expert tiles on one and two Sparks:** 32 rows from 256 (one Spark) or 512 (two), 64 rows from 1,024 | A 16-row tile reads an expert again for every 16 routes to it, and with a slot table those tiles ran up to 1,023 rows | One layer, uneven routes, one Spark: 384 rows 27.2 > 25.2 ms, 512 31.2 > 27.0, 768 37.8 > 29.2, 1,023 43.8 > 29.7, 1,280 31.3 > 29.4. Two Sparks: 512 14.7 > 14.1, 768 16.8 > 15.1, 1,023 18.5 > 15.5 |
| **Attention:** the decode kernel up to 6, 12, 24 and 24 launched rows on one, two, three and four Sparks | The other kernels give a row one or two blocks, so 6 to 24 rows leave most SMs idle; the limit counted rows and not blocks with work | One layer of 38, 1 to 3 live rows a request, after the kernel before it: one Spark 6 rows 36.7 > 17.5 to 20.9 us; two Sparks 12 rows 37 > 17 to 21; three Sparks 12 to 24 rows 46 > 17 to 37; four Sparks 18 to 24 rows 39 > 24 to 27 |
| **Index scorer with block maxima** | Three faults, see causes 1 | One selection at 4K text, two requests: 136 > 23 us; 64K 160 > 111; copied text of 16 rows 137 > 22. Prompt chunk of 256 rows at 4K 218 > 85 |
| **Drafter's head, 80 to 200 rows** (four Sparks, 16 and more requests) | Padding rows were loaded as copies of the last row: every SM asks for the same L2 lines | 80 rows 579 > 514 us, 130 1,533 > 893, 160 1,393 > 910, 200 1,168 > 953; 240 and 256 level |
| **Norm with its cast** (86 launches a step), **drafter's context front**, **`mhc_finalize`** (48 a step), **`router_lookahead_topk`** (39), **`copy_valid_routes`** (45), **router's packed projection** (40) | Reads one after another with stores between them; a few rows have nothing else to wait for, many rows wait for memory | At 6 rows, cold: 3.5 > 1.8, 3.7 > 2.7, 5.7 > 3.8, 5.9 > 4.9, 3.2 > 2.3 us; the packed projection 2 to 4% of 18 us |

By share, as estimates from kernel times and launch counts, not measured in an engine:

- **Decode, one Spark, one request:** attention 0.6 ms and the small kernels 0.2 to 0.3 ms of a step of about 114 ms, together under 1%.
- **Decode, three and four Sparks, three or four requests:** attention 0.4 to 1 ms a step.
- **Prompts on one Spark:** 40 expert layers save about 0.08 s at 384 rows, 0.17 s at 512, 0.34 s at 768 and 0.56 s at 1,023, if the layers' experts are in memory. Where they come from
  the drive, part of that is hidden behind the reads. This is the change to try in an engine first. It acts on short prompts, new turns and last chunks of 256 to 1,535 tokens.

## A wrong result, and how it was found

Most expert timings made before 19:47 UTC are **void**: `runs/last/expert-reads-1`, `expert-routes-1`, `-1b`, `-2`, `-3`, `-4`, `expert-tiers-1`, `-1b`. They show other expert kernels 40 to 97% faster than the served ones
at every row count, and a served read rate of 105 GB/s. That is not so. Their weights had scales drawn evenly from four values. A one-bit code holds two, so about half of all scales were exceptions. In the checkpoint
it is 0.12% and 0.07% (`runs/last/expert-routes-real-1.txt`). The kernels spent their time on the exceptions, and any arm with more blocks on an SM won.

What gave it away: the 40 to 97% did not depend on the row count, `e61188a9191` had measured the opposite for the pipeline depth, and `2026-12-28-layer-experts-in-one-half` has the same kernels at 243 GB/s. With the
checkpoint's experts (`MODEL_DIR=... run.sh`) the served kernels read at 240 to 265 GB/s, and:

- the fused kernel with 72 to 144 blocks, packed weights, and two pipeline stages in both kernels are **level to 4.4% slower** at 6 to 256 rows on one Spark, and level to 2% slower on four;
- one exception: four Sparks, 6 launched rows of which 1 is live: two stages 148.6 > 136.1 us a layer (+9 to +10%), the fused kernel +5%. With 3 or 6 live rows they are level or slower, so nothing was changed;
- at 768 rows on one Spark all of them are 1 to 4% faster than the served kernels, which the taller tiles beat by far.

Expert kernels must be timed with the checkpoint's scales, or with drawn ones that have as few exceptions.

## Tried and taken out again

| Change | Result |
|---|---|
| 8-bit projections: padding rows as zeros instead of copies of the last row, as in the drafter's head | **Slower:** one Spark 2 to 4% on `32768 x 1280` and `5120 x 8192`, 9% cold on `5120 x 2304`, 3 to 8% cold on the grouped cast; four Sparks 8 to 10% cold on `8192 x 1280`. These kernels are 28% of the GPU time of a one-Spark step. The L2 serves the shared lines well here, and the test costs time |
| Query projection with rotation: positions and sines read before the wait; blocks of 256 columns with 2, 3, 4 stages | 1 to 3% slower (32.4 > 33.4 us at 6 rows); wide blocks level to 17% slower. The base's reads were already hidden behind the product |
| `mhc_finalize_prefill`: all reads first, then products in place to free registers | Cold and served -6 to +4%, warm 4 to 13% slower from 128 rows, as more registers leave room for fewer blocks. In place did not cure it |
| `engram_post_gate_blocked`: reads first | No difference at any row count |
| Drafter's 256-row head: also skip the products of empty quarters | 6 to 8% slower at 240 and 256 rows (`runs/last/head-tall-arms.txt`: the reads alone gain, the tests around the products cost) |
| Split steps of 410 to 768 rows on three and four Sparks get the one-bit experts | -1.3 to +1.8% at 412 and 512 rows, level to 11% **slower** at 640 and 768 (arm `split_before` against the base in `tile-starts-4.txt`). The first version of this record called the missing one-bit kernels a fault, from a comment in the code. It is not one |
| Index scorer: longer chunks with many rows | Timed with one and two requests only, so left out (commit `40fe06c6219`) |

A fix that is no gain is in commit `4d7918870` and not on the branch's tip: where a Spark holds only its own rows of the shared expert, the column strips read past them. Nothing in the repository turns that mode on.

## Tests

On sp2, `runs/last/test-*.txt`. At `c8d9b82ad2d`: `test_deepseek_v41_tilelang_moe.py` 155 passed, `attention/test_deepseek_v41_tilelang.py` with `test_deepseek_v41_candidate_blocks.py` 88 passed, 1 skipped.
After that only the fix for a Spark's own shared rows and its test were taken out. At the tip's code
(`d5fbdad4bdb`; later commits touch this folder only): the tile heights and slot tests of the expert file 3 passed; `test_deepseek_v41_expert_slots.py`, `test_expert_pool_prefill_plan.py`,
`test_tilelang_moe_column_strips.py` 76 passed, 1 skipped; `test_deepseek_v41_tilelang_pdl.py` 15 passed; the drafter's tests of `test_deepseek_v41_tilelang_vocab.py` 2 passed.
The drafter's test runs 20 rows. Its 128-row and 256-row heads are covered only by the timing tool's comparison of all output bytes, at 80 to 256 rows.
The other files passed at `3479150dc` (`runs/tests-session.log`); the kernels they cover are as they were there, or as on the base commit.

## Merging

- `2026-12-28-two-chunks-a-layer` (96-row expert tiles from 2,048 rows): merges cleanly, and the two belong together, this one below 2,048 rows and that one above. Its test table then has to say 1,023 rows: 32,
  1,024 and 1,535 rows: 64 for one and two Sparks. The two have not been timed together.
- `2026-12-28-start-kernels-before-reads` and `2026-12-28-missing-experts-sooner`: one conflict in `moe.py`. They moved the condition for the one-bit kernels into a function; there `DECODE_1BIT_MAX_ROWS` has to become `self.decode_1bit_max_rows`.
- `2026-12-28-mma-throughput`: merges cleanly. The two were not timed together.
- No new captured graph. Decode compiles the same number of kernels or fewer; the expert tiles compile the same ones with other row limits in their dispatch kernels.

## Not done, worth trying

1. **Index route by rows.** With the 1M plan, two and more requests get block maxima. The scorer of all positions is faster for them at every text length up to 48 rows: 12 rows at 128K 185 > 102 us against the new
   block maxima, 48 rows 433 > 302. Copied text (16 and 31 rows) from 16K, and 128 and more rows, need block maxima. `_should_use_blockmax` would choose by rows; `peak_scratch_specs` then has to look for the largest
   row count of either route. Two to three layers a step, so 0.05 to 0.3 ms.
2. **One-bit experts at 640 to 768 rows on three and four Sparks:** 32-row tiles are 8% faster with uneven routes (8.4 > 7.7 ms at 640) and 2 to 4% with even ones. `DECODE_1BIT_MAX_ROWS` was set by an engine run, so an engine should decide.
   Few steps are concerned: from about 410 rows most are split and do not use them.
3. **Attention at 12 rows on one Spark:** the decode kernel wins with 1 to 3 live rows a request (37 > 19 to 34 us) and loses with 6 (40 > 60). The limit is 6 rows because the choice is made by launched rows.
4. **Attention at 48 rows with one or two live rows a request** has the same shape on every number of Sparks.
5. **How uneven real routes are.** The gain of the taller expert tiles from 256 to 512 rows depends on it. With even routes they are 0.4 to 1.3% slower at 256 to 384 rows on one Spark and 1% at 512 on two; the rest gains either way. Counted afterwards in 26 recorded answers (`2026-12-28-kernel-limits-next`): text is much more uneven than the spread used here. 256 rows go to 166 experts, not 318, and 16-row tiles read 29% more often than there are experts, not 4%. So the gains above are probably too small, and taller tiles may win from fewer rows; not timed yet.

## How to repeat it, and on the dgx machines

`tools/run.sh OUT.jsonl TOOL.py ARGS` on a node held for it. All timings here were made on 4 KiB pages; a dgx node has 64 KiB pages and its numbers do not compare with these.

    export MODEL_DIR=<the checkpoint's snapshot folder in the Hub cache>
    run.sh OUT/tile-starts-1.jsonl expert_tiers.py 1 128 192 256 320 384 512 768 1023 1024 1280 1535    # 2 min; the same with 2
    run.sh OUT/tile-starts-4.jsonl expert_tiers.py 4 205 412 512 640 768                              # 1 min
    run.sh OUT/expert-routes-1.jsonl expert_routes.py 1 fused72 fused96 packed144 both2 both2packed    # 2 min
    unset MODEL_DIR
    run.sh OUT/attention.jsonl mla_rows.py 64 32 24 16                                                 # 8 min
    run.sh OUT/plan.jsonl scorer_rows.py plan 524288                                                   # 5 min
    run.sh OUT/head.jsonl head_rows.py                                                                 # 3 min

Engine check, one Spark, profile `tp1`: two boots with the branch and two without, at most 30 minutes an arm. New prompts of 300, 500, 750, 1,000 and 1,400 tokens (time to first token), then decode with one and four
requests, reported apart; answers at temperature 0 equal. The first five sizes decide on the expert tiles.

`expert_routes.py`'s arms `fused*` and `packed*` set `mega_max_rows`, which only commits `61a3d9bec5e` to `81a411315` know; later the arms run the served kernels from 3 rows on.

## Runs

`runs/first/`: all kernels but the experts, commit `3479150dc`. `runs/tests/`: its unit tests. `runs/sessions/`: the scripts that ran them. `runs/last/`: the last session, 19:30 to 20:20 UTC, with every run, also those that were stopped or failed (`session.log`). Times of a line with
`control` are the base against itself. Not complete: `gemm-four` (stopped after two shapes, as its source file was replaced under it), `plan-1m-b` (time limit, 6 and 12 rows only), `plan-1m`, `tiers-1`,
`dense` (arms with the same source), `attention-16.txt`'s first try. The GPU was checked during the session: 2,190 MHz, 94 TFLOPS of bfloat16 products, no slowdown but the power limit under full load (`clock.txt`).

## The question

`2026-12-28-compiler-pragmas` found settings that make a kernel 5 to 17% faster at some row counts and slower at others, and dropped them.
Why only there? If the kernel is unbalanced at those row counts, the setting only hides or uncovers that, and the balance is what to fix.

For each kernel, by row count: blocks launched, blocks that fit an SM, waves; how much is left for the last wave; how many blocks have live work;
what padding rows cost; which limit is reached.

## What counts as a gain, written before the first run

- Kernel timing in alternating pairs, ten blocks of eight pairs, with the L2 cache cold and warm, as in `2026-12-28-compiler-pragmas`.
- A change stays at a shape if it is faster with the whole spread of the ten blocks above zero, and the bytes written are the same.
- The GPU timer moves in steps of 1.024 us (`2026-12-28-mma-throughput`). Warm launches are timed in trains of 500 us, short cold launches four times as often,
  samples are averaged without the lowest and highest eighth, and the base is timed against itself in every case (`control`). A difference counts only outside
  what the control shows.
- There is no minimum gain. A shape that gets slower is a question: the cause is looked for, and the change then acts only where it wins, decided by
  the code from what it knows (row count, context, width). No switches.
- A change that adds a compiled kernel or a captured graph has to say what that costs at the start.

## Which of the earlier results stand

The first timings of `2026-12-28-compiler-pragmas` averaged trains of up to 150 us (cold) and 60 us (warm), so one timer step is:

| Kernel | A step is | What stands |
|---|---|---|
| index scorer with block maxima | 0.1 to 0.9% | the gains of up to 11.6% and the 24% loss without a limit. The 0.5% loss at 24 rows and 4K, the reason the setting was dropped, is below one step |
| drafter head, 129 to 256 rows | 0.1% | everything |
| `mhc_finalize_prefill`, `mhc_post_collapse_norm`, `engram_post_gate_blocked`, warm | 2 to 4% (up to 7%) | only differences of two steps or more; timed again here |
| drafter's context front, warm | 3 to 12% | the direction; timed again here |

## Together with the `mma_throughput` directive

The fixes are timed alone first, then with `exp/2026-12-28-mma-throughput` at `49228d18a18` merged in a separate checkout: the last commit there whose kernels are compiled and have the
machine code that was timed. This branch contains none of it. Later commits there also change the projection tiles in `gemm.py`, as the padding fix here does, so those two have to be
timed together before both go in. Kernels are told apart by their source text, not by TileLang's cache key: two sparse attention kernels have more than one text under one key, also at the base commit.

## Causes, from the code (written before any run; the tables above say which of them held)

What reading the code suggested. Numbers 4 (its prefill form), 6 and the last sentence of 2 did not hold when timed.

1. **Index scorer with block maxima: three faults.** (a) A block takes 32 tiles of 64 positions whatever the text's length, so with 4K tokens one block of 48 does all
   the work of its rows. (b) Whether rows share one read of their keys is decided for the whole 32-tile piece, and the piece with the text's end never may: up to 4K tokens that
   is all of it, one read a row and no reading ahead. (c) A decode launch pads each request to 6 rows with rows of length 0, and one such row counts as the shortest: the group
   then never shares. The recorded times fit: 118 us at 4K and 119 us at 32K, whether 12 or 24 rows.
   The dense scorer beside it has (c) too.
2. **Drafter head:** rows past the last one are loaded as copies of the last row, so every SM asks for the same L2 lines. Recorded: 1,254 us for 130 rows, 896 us for 240.
   The decode tiles of the 8-bit projections (6 rows in tiles of 16) do the same.
3. **Drafter's context front:** its inputs are read one after another: the row, after a barrier the norm weight, then the position, then its sines, then the slot, again before
   each of four stores. No load moves over a barrier or over a store that might be to the same address. `__restrict__` lifts that by promising that nobody
   writes the inputs, which is not true of a chained kernel. Reading all of them into registers right after the wait needs no promise. The attention front already does it,
   which is why `__restrict__` gained nothing there.
4. **`mhc_finalize_prefill`** reads its row in five steps with stores between them: the same fault. **`mhc_finalize`**, its decode form, does it in seven steps,
   48 times a decode step at 10 us each.
5. **`mhc_post_collapse_norm`:** one block a row. Up to 48 rows an SM holds one block, so a register limit can only cost (up to 18%); at 64 and 96 rows it gains 5 to 12% warm; from
   300 rows memory decides. Decode launches 6 to 48 rows, so there is nothing to win from the limit where we serve.
6. **The index query's projection with its rotation** (`gemm_mxfp8_rope_mxfp4`, 8 launches a step of 27 us, the same size on every number of Sparks) reads each row's position and
   then the sines at that position after the multiply, though neither depends on it. Read right after the wait, they arrive with the first weights. Its block of 128 columns
   is also half of what the other decode tiles read at a time; a wider one is timed beside it.
7. **The guess of the next layer's experts** (`router_lookahead_topk`, 39 launches a step of 8 us, one and two Sparks) finds each of its 6 or 8 picks in eight stages with a barrier at each.
   Five of them stay inside a warp and need none.
8. **The norm with its cast** (`norm_forward_and_per_token_cast`, 86 launches a step of 2.3 to 2.6 us on every number of Sparks) reads its weight in three to five steps after a barrier, with
   stores between them; `copy_valid_routes` (45 a step, one and two Sparks) copies a row in three such steps. Both now read first and store after.

9. **The router's projection** (`gemm_packed_bf16_partials`, 40 launches a step of 19 us, on every number of Sparks) starts with two offsets and two binary searches for the weights outside
   the 12-bit window, each step a wait for L2, and only then asks for its first weight. Its early exit for "no such weight" never acts, as the caller passes one empty entry. The tables never
   change after loading, so the search now runs before the wait, while the kernel before still works. The rotations of 6 and the weight of 8 are read there too. This helps only behind
   another kernel, which is how a step launches them; a single launch shows nothing. How many weights lie outside the window is counted first (`tools/exceptions.py`).

`tools/chained.py` lists every loop of the package that reads an input tensor and stores to an output tensor in turn, the pattern of 3 and 4.

## Which kernel each row count gets, on one to four Sparks

Read from the package's own tables and choice functions (`tools/which_tile.py`, `tools/which_route.py`; `runs/which-tile.txt`, `runs/which-route.txt`). Whether the choice is the fastest
is for `tools/tiers.py` and `tools/expert_tiers.py` to say. Known before and fixed elsewhere (`2026-12-28-two-chunks-a-layer`): the 96-row expert tiles are never built on one and two Sparks.

1. **Prefill tiles of the big projections.** The tuned table (`PREFILL_FP8_CONFIGS`) has the sizes of three and more Sparks only in part and none of one Spark's: above 64 to 128 rows the
   query (one to three Sparks), the attention output (one and three), the shared gate/up (one and two) and the shared down (one and two) run on the general tile.
2. **Few rows, sizes without an entry:** the shared down projection of two Sparks at every row count; the drafter's main projection and the engram projection of one and two Sparks.
3. **Experts, short prompts on several Sparks.** Up to 768 rows the one-bit kernels run, but not in a step that is split over the Sparks (from about 410 tokens), as that asks for its result later. Such steps get 32-row
   tiles, from 512 rows 96-row tiles. Timed with real weights, that is the better choice from 640 rows on and about level below.
4. **Experts on one and two Sparks:** 16-row tiles up to 1,023 rows, as the slot table moves the start of the 32-row ones from 86 to 1,024 rows. With 384 experts and 6 routes a row
   that is up to 16 routes an expert, so many experts are read twice. This is the largest fault found; fixed.
5. **Attention** counts launched rows, and work is in the live ones. The split kernel of one Spark serves up to 4 rows, and the smallest decode launch has 6: decode never uses it. Four Sparks
   go to one block a row from 13 rows, 18 to 48 blocks for three to eight requests, about half of them without work.
6. **The index scorer** counts rows times the plan's width, and the plan is as wide as the longest context allowed: with 1M that is block maxima from two requests, however short the text.
7. **Tile heights:** the projections have a 48-row tile for six to eight requests; the attention output's first half, the head and the drafter's head go from 32 to 64. Both heads read their
   whole weight for few rows, so memory should set their time and not the tile: `head_rows.py` times a 48-row tile to check that for the drafter's.
8. **mHC:** chunk kernels from 128 rows, the side-stream Sinkhorn up to 128, L2 chunks from 512. None depends on the number of Sparks. Read only, not timed.

## Before any run: what a trace of real decode steps shows

`tools/waves.py` reads the grid, registers and shared memory of every launch from the two traces of `2026-12-28-one-spark-step-time`
(one request, 46 steps, mostly 2 of 6 rows live) and sets them against what fits on 48 SMs: `runs/waves-one-request.txt`.


- **Attention** is always launched for a request's 6 rows, mostly 2 of them live (1.9 to 2.95 on average), and picks its kernel by the 6: 24 blocks on 48 SMs, 8 to 12 of them with work.
  It takes 2.8 ms of a 114 ms step. The kernel for 1 to 4 rows cuts a live row into 20 pieces. Both write the same bytes.
- **The expert kernels** launch 27 to 30 waves and reach 84% of the memory bandwidth; the block count is not their limit.
- **The 8-bit projections on one Spark** (`32768 x 1280`, `5120 x 8192`) read 42 MB in 177 us, 237 GB/s: memory again. On four Sparks the same weights are a quarter and stay in L2.
