# Kernel routes by what a launch holds

Status: kernels timed and tested on dgx1 on 28 December; no engine has run any of it. This branch holds the tools, all runs and the changes together, for tests only.
Each change that is ready has a branch and a record of its own, see "The changes by cluster shape".

Base commit: `3474b662da9` (`exp/2026-12-28-kernel-limits-on-gains`). `2026-12-28-kernel-limits-by-shape` moved the row counts at which one kernel hands over to
the next. This record asks what is left when the choice also knows what the rows are. Three changes, each of its own and each timed on its own.

## 1. Index selection: whole requests or copied text

A decode step launches six rows a request. A group of rows shares its reads of the text, but only rows of one request have the same text. The block-maxima scorer
groups four rows, so some of its groups hold two requests; the scorer of all positions groups three. The timings of the earlier record (524,288 positions, cold):

| Rows, live | Text | Block maxima, us | All positions, us |
|---|---:|---:|---:|
| 12, all | 4K | 22.8 | 16.9 |
| 12, all | 64K | 111 | 70 |
| 12, all | 256K | 356 | 170 |
| 24, all | 64K | 151 | 104 |
| 48, all | 128K | 433 | 302 |
| 48, 16 live | 128K | 281 | 227 |
| 16, copied text | 64K | 58 | 64.6 |
| 31, copied text | 128K | 126 | 157 |

Change: up to 96 rows, a multiple of six takes all positions; other counts from 4M cells on, and everything from 97 rows, take block maxima as before.
`peak_scratch_specs` reserves for the largest launch of either route. Rows of 60 and 96 and the layer that publishes candidates at 12 to 96 rows are new cases.

## 2. Expert tiles at the unevenness of real text

The earlier timings drew the experts with an assumed spread. Counted in 26 recorded answers (`tools/text_routes.py`, `runs/text-routes.txt`), text is far less even.
Experts and tiles a layer:

| Rows | Experts | Tiles of 16 rows | 32 | 64 |
|---:|---:|---:|---:|---:|
| 256 | 166 | 214 | 183 | 171 |
| 512 | 239 | 348 | 276 | 250 |
| 768 | 272 | 456 | 337 | 292 |
| 1,023 | 293 | 558 | 391 | 323 |

At 256 rows the 16-row tiles read experts 29% more often than there are experts, against 4% in the assumed spread. So taller tiles may win earlier than the limits now say.
`tools/tile_heights.py` times the engine's own kernels at other starts with these routes and the checkpoint's experts, for one to four Sparks. For three and four
Sparks the arms `32` and `96` replace the one-bit experts, which `DECODE_1BIT_MAX_ROWS` keeps up to 768 rows. No limit is changed before the timing.

## 3. Attention: several segments a block when the rows overflow one wave

The decode kernel gives every segment of a row its own block and adds the parts afterwards. That wins while all blocks run at once (48, or 96 of the 16-head blocks) and
loses from the second wave on. The rows that are live vary inside one launch size, and the launched kernel is fixed by the launch size, so the limit had to take the worst
case. Earlier record, 64 heads, 12 rows, 512 keys: 19 to 34 us against 37 with one to three live rows a request, 60 against 40 with six.

Change: a block counts the live rows and takes as many segments, one after the other, as leaves one wave of blocks. The arithmetic of a segment and the order in which
the parts are added stay, so the bytes stay. One segment a block remains whenever one wave holds them all. No limit is changed before the timing.

## Question and rule

Written before the first run. Does each change shorten its kernel at the rows a step really launches, and does nothing get slower?

- Every arm must write the same bytes; a difference stops the change.
- A route or limit moves where the new arm wins in every block of the timing, for every number of live rows at that launch size. Where it wins for some and loses for
  others, the text says so, and the limit stays unless the kernel itself can tell them apart.
- Differences inside what the base shows against itself count as level.
- Kernel timings are no engine timings; whatever moves is then checked in an engine.

## Commands

On a node held for this work, without an engine, from a clean checkout of this branch:

    experiments/2026-12-28-kernel-limits-next/run.sh all

It runs the attention and index tests, does not time a kernel whose tests fail, and then times part 3, part 1 and part 2 into `runs/`. Part 3 is timed cold and with
the queries in the cache, part 1 cold. `node.sh` does the same after the unit tests of `exp/2026-12-28-kernel-limits-on-gains` and ends everything after 58 minutes.

## Results

dgx1, image `spark-ds41f:exp-candidate-91-r12` with this checkout's package, no engine. Every arm wrote the same bytes in every case. `[lowest, highest]` block.

### 1. Index selection (`runs/index*.txt`, `runs-2/index*.txt`): only six rows change

All positions against block maxima, per cent, texts of 4K, 16K, 64K, 128K and 256K:

| Rows | Live rows | All layers but one | Layer that publishes candidates |
|---:|---|---|---|
| 6 | 1 | same route | +34 +31 +28 +32 +25 |
| 6 | 3 | same route | +30 +42 +28 +33 +27 |
| 6 | 6 | same route | +42 +29 +18 +21 +11 |
| 12 | 6, two requests | +32 +22 +11 +9 +8 | +38 +31 +24 +21 +12 |
| 12 | 9, one request | +32 +15 +1 0 0 | +36 +23 +16 +15 +3 |
| 12 | 12, one request | +21 +1 **-9 -9 -9** | +32 +12 +6 +5 **-6** |
| 24 | 12, four requests | +18 +18 +20 +24 +30 | +34 +27 +28 +31 +28 |
| 24 | 21, one request | +6 -1 **-3** +2 -1 | +24 +12 +11 +11 +3 |
| 24 | 24, one request | **-3 -10 -18 -21 -25** | +18 +7 **-3 -7 -17** |
| 48 | 24, eight requests | +13 +11 +14 +20 +21 | +31 +19 +23 +22 +24 |
| 48 | 39, three requests | +9 **-8 -10 -13 -16** | +29 +3 0 0 **-4** |
| 48 | 48, eight requests | -1 **-18 -23 -26 -28** | +21 **-6 -11 -11 -17** |

- What decides is how many of the launched rows are live, not whether they are whole requests: all positions win with half of them live and lose with all, from 16K to 64K
  of text on. A captured graph knows only the launched rows.
- `cc29f6b46e5` sent whole requests of up to 60 rows the new way and would have slowed those steps. `f09d2057f56` keeps the new route for six rows only, where it wins in
  every case. Against the base that is one constant: `_BLOCKMAX_DECODE_MIN_ROWS` 7 instead of 6. It is one layer of a step, 5 to 7 us at 4K and 11 to 25 us at 256K.
- **Worth trying next:** let the GPU choose by the live rows, as the attention pair does. 12 to 60 rows with half of them live stand to gain 10 to 30% of the selection.
- Groups of six rows instead of four (`blocks6`) win only at 24 rows of one request from 64K on (+5 to +23) and lose up to 47% elsewhere.

### 2. Expert tiles (`runs/tiles/`)

**What the timing is good for.** `tile_heights.py` gives every step the whole output. The engine does so only while a step's output fits one sum: up to 204 rows on two and
three Sparks (2 MiB) and up to 408 on four (4 MiB), read from the profiles and `sp_prefill.resolve_min_rows`, not from a log. From there on the output is split over the
Sparks, and the one-bit kernels, the base of this timing up to 768 rows (511 on two Sparks), cannot run. So the 10 to 22% that 96-row tiles win at 512 to 768 rows on three and four Sparks is
**no gain for the engine**, which already has them there. The next part times the split steps as the engine runs them.

One Spark splits nothing. Taller tiles against the served ones, two texts:

| Rows | 32-row tiles | 64-row tiles | 96-row tiles |
|---:|---:|---:|---:|
| 96 | +2.8, +5.9 | | |
| 128 | +7.8, +8.4 | +7.0, +9.9 | |
| 192 | +17.3, +15.6 | +18.6, +17.6 | |
| 256 | served | +0.7, +3.5 | |
| 512 | served | +2.1, +2.8 | |
| 768 | served | +5.1, +6.8 | |
| 1,023 | served | +6.1, +11.8 | |
| 1,280 | | served | +0.8, +3.2 |
| 1,535 | | served | +4.9, +3.1 |
| 2,047 | | served | +3.2, +4.1 |

- At 96 rows a decode-like step of 16 requests reads -1.4 [-2.7, +2.5]. One Spark has 8 seats in candidate-91, so its decode steps have at most 48 rows. At 256 rows the first text's blocks reach from -0.9 to +2.9.
- Change `1f82e0ff74e`: 32-row tiles from 96 rows, 64-row from 192, 96-row from 1,280. All experts were in memory here; steps that read experts are not timed.

Two, three and four Sparks, below the split:

- Two: at 192 rows 64-row tiles +2.1 and +5.6 on text, -2.7 [-4.8, +1.1] on a decode-like step.
- Three: at 192 rows 96-row tiles +5.2 and +5.2 on text, +1.0 [-6.3, +8.0] on a decode-like step.
- Four: at 192 to 384 rows 96-row tiles +1.1 to +9.6 on text, but -3.3 and -2.0 on decode-like steps of 192 and 384 rows, which 64 seats reach. A limit by rows alone would
  slow decode, so nothing is changed.

### 3. Expert tiles of split steps (`tools/deferred.py`, `runs-2/deferred-*.txt`)

Run on `8ba26ef8c13`. Each arm writes the blocks that the Sparks exchange; the exchange itself is not timed. Recorded text, all experts in memory, two texts, per cent
against the served path, and what 40 layers save in ms.

**Two Sparks**, taller tiles instead of 16-row ones (32-row from 512, 64-row from 1,024):

| Rows | 32-row | 64-row | 96-row | Best, 40 layers |
|---:|---:|---:|---:|---:|
| 205 | +3.5, +4.4 | +4.4, +4.5 | | 10 of 239 ms |
| 256 | +4.9, +4.7 | +4.6, +6.9 | | 15 of 263 ms |
| 320 | +6.2, +5.3 | +3.7, +7.5 | | 18 of 322 ms |
| 384 | +6.6, +8.6 | +7.5, +9.1 | | 28 of 351 ms |
| 448 | +10.9, +10.2 | +13.0, +12.8 | | 44 of 381 ms |
| 511 | +14.6, +10.8 | +13.4, +13.0 | | 48 of 405 ms |
| 512 | served | +1.1, +2.3 | | 6 of 368 ms |
| 640 | served | +0.1, +1.3 | | 3 of 411 ms |
| 768 | served | +3.3, +5.8 | | 19 of 434 ms |
| 1,023 | served | +4.3, +5.8 | | 23 of 483 ms |
| 1,280 | | served | 0.0, +0.5 | |
| 1,535 | | served | +3.9, +5.5 | 23 of 507 ms |
| 2,047 | | served | +2.5, +2.8 | 14 of 555 ms |

Those runs are against 16-row tiles. A direct comparison of 32-row and 64-row tiles on `87fd83fc3e1` (`runs-3/two-1.txt`, `runs-3/two-2.txt`) found them level up to 511 rows
and the 64-row ones 1.0 to 6.5% faster from 568 on. So the change's own branch starts them at 568, where this branch still has 768.

**Three and four Sparks**, up to 768 rows. The served path writes whole rows and copies each block. `bands` writes the columns in bands, `direct` does so with the kernel that
projects down and sums at once:

| Rows | Three: bands | Three: direct | Four: bands | Four: direct |
|---:|---:|---:|---:|---:|
| 205 | -1.9, -1.5 | +2.5, +2.6 | whole output | |
| 256 | -0.7, -1.2 | +3.3, +3.4 | whole output | |
| 320 | -3.3, -3.5 | +4.5, +3.4 | whole output | |
| 384 | +0.9, -2.3 | +2.4, +5.3 | whole output | |
| 409 | | | -0.6, -0.1 | +3.0, +2.0 |
| 448 | -3.0, -1.2 | +5.3, +5.4 | -0.1, 0.0 | +3.4, +3.9 |
| 511 | +0.7, -0.8 | +8.6, +5.4 | 0.0, +0.2 | +5.0, +5.1 |
| 512 | -0.7, -1.4 | -1.4, +0.1 | +0.9, +1.2 | +0.8, +1.8 |
| 568 | -1.8, +1.5 | -0.1, +2.7 | +1.0, +1.9 | +1.3, +2.2 |
| 640 | +0.7, +2.1 | +0.9, +3.9 | +0.1, +0.8 | +2.7, +5.1 |
| 768 | +1.1, +3.2 | +1.8, +3.8 | +4.8, +2.7 | +1.7, +3.0 |

- Why the served path is what it is: `prefer_1bit` (`f660522e154`) keeps steps up to 768 rows off the bands because the one-bit kernels are faster there. They need the whole
  output and never run in a split step.
- Change `84322d1cd59`: the rule goes, and the direct kernel also serves split steps below 512 rows; plain bands alone would lose there. 4 to 16 ms of 160 to 290 for 40 layers.
- At 512 rows three Sparks are level, one text at -1.4 [-4.3, +0.3]. The blocks spread more there than elsewhere.
- **Not measured:** the exchange. Bands overlap ten smaller messages with the kernels, as every step above 768 rows does today. One node cannot say what that does at 205 to
  768 rows, so this change needs a timing on three or four Sparks before it is merged.
- The direct kernel leaves rows that take no expert as they were (`moe.py`, `tl_w2_l2_ticket_combine_direct`), where the served path writes the shared expert's part. Rows
  without experts in a split step are only the filling at the end of a prompt. Every row with experts has the same bytes in every case.
- With 96-row tiles from the first split row the kernels gain about the same as with the direct kernel, not more on top of it.

### 4. Attention (`runs/several-segments/`, `runs/pair/`, `runs-2/attention.txt`)

- Several segments a block: 2 to 3% slower where one segment a block fits one wave. Closed, replaced by a pair of kernels of which the live rows choose one (`fbef59fc571`).
- The pair's tests first failed, 20 of 21. Cause: launched by name, the scanning kernel was given two scratch buffers of the splitting one ("expected 12 inputs, but 14 are
  provided"). The pair itself launches it correctly. Repaired in `3764fa45d8a`; now 21 pass (`runs-2/tests-pair.txt`).
- Timed, per cent against the served kernel, cold, by live rows a request:

| Heads | Rows | 1 | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 30 | +51 | +35 | +27 | +13 | +2 | +3 |
| 16 | 36 | +43 | +30 | +24 | +2 | -2 | -10 |
| 16 | 48 | +37 | +25 | +2 | -11 | -10 | -10 |
| 24 | 30 | +98 | +35 | +25 | +3 | -9 | -8 |
| 24 | 36 | +86 | +28 | +25 | -9 | -9 | -8 |
| 24 | 48 | +66 | +21 | -11 | -11 | -10 | -10 |
| 32 | 18 | +74 | +55 | +43 | +6 | +1 | -2 |
| 32 | 24 | +64 | +44 | +6 | +1 | -11 | -10 |
| 64 | 12 | +70 | +49 | +4 | -3 | -12 | -11 |

- At 32 heads with 36 rows and 64 heads with 18 the pair gains 11 to 70% with one or two live rows and loses up to 38% with five or six. This branch does not use it there.
- These gains count: a decode step always launches a request's six rows, and on average 1.9 to 2.95 of them were live in the recorded answers
  (`2026-12-28-kernel-limits-by-shape`).
- The pair is **not ready**: with most rows live it costs 5 to 7 us, a tenth of the kernel. That is the splitting kernel ending at once. It is two launches, and its second,
  which adds up the segments, has one block a row and head: 768 blocks at 16 heads and 48 rows. The other way round, the scanning kernel ending at once costs 1 us.
- **Worth trying next:** let the scanning kernel add up the segments when few rows are live. Its 36 to 48 blocks fit one wave, and one launch goes in both directions. If the
  first launch then costs 2 us instead of 5 to 7, the pair is level at worst and 25 to 100% faster with one to three live rows. The present state is `3764fa45d8a`.
- Without any pair, the splitting kernel alone wins or is level at every number of live rows beyond today's limits: 64 heads at 8 rows, 32 heads at 16 and 18, 16 heads at 28 to 32
  (`runs-3/attention-*.txt`, six runs). That is a change of its own, `exp/2026-12-29-attention-limits`.

### 5. Small tables that the CPU writes (`tools/slot_table.py`, `runs-2/slot-*.txt`)

The expert-to-slot table, the lists of present and missing experts and the prefill masks lie in `cudaHostAlloc` memory, which the GPU's L2 does not cache. One and two
Sparks. Locked and registered memory reaches GPU memory everywhere, so it is the bound:

| Rows | Table, us a layer | Table and lists, us a layer | Masks, us a layer |
|---:|---:|---:|---:|
| 12 to 64 | -0.1 to +0.1 | +0.1 to +0.3 | |
| 96 | +0.1 | +0.4 to +0.7 | |
| 1,024 | +0.4 | | +0.2 to +0.3 |
| 2,048 | +0.7 to +0.8 | | +0.2 to +0.4 |
| 4,096 | +1.2 to +1.4 | | +0.7 to +1.7 |
| 8,192 | +0.9 to +2.1 | | +0.6 to +1.5 |

Over 40 layers: about 10 us of a decode step of more than 100 ms, and about 0.1 ms of a chunk of 4,096 rows. The gain is real and too small to see in an engine. No change.

## Tests

On dgx1 in image `spark-ds41f:exp-candidate-91-r12`.

- Expert kernels, slots, prepared kernels, split steps and padding on `836b0f52369`: 805 passed, 1 skipped, 2 failed (`runs-2/tests-split.txt`). The two failures were the new
  test's own expectation of the tile height, not the bytes; corrected in `87fd83fc3e1`.
- On `87fd83fc3e1`: the split steps' file 42 passed; index selection 38 passed, 1 skipped.
- The branches of the single changes were tested again on their own, see their records.

## The changes by cluster shape

Every change is a branch of its own. The branches build on each other only where the table says so. Do not merge this branch: it also holds the pair, which is not ready.

| Change | Branch (`exp/2026-12-29-...`) | Builds on | Acts on | Measured |
|---|---|---|---|---|
| Expert tiles from 96, 192 and 1,280 rows | `expert-tiles-one-spark` | `kernel-limits-on-gains` | one Spark | kernels |
| Expert tiles from 205, 568 and 1,280 rows | `expert-tiles-two-sparks` | the row above | two | kernels |
| Split steps up to 768 rows in bands | `split-steps-in-bands` | r14 | three, four | kernels, not the exchange |
| Index of six rows over all positions | `index-six-rows` | `kernel-limits-by-shape` | all, with 1M context | kernels |
| Attention: the splitting kernel up to 8, 18 and 32 rows | `attention-limits` | `2026-12-28-attention-route` | one, two, four | kernels |

Measured and not built: the small tables in locked memory (one and two Sparks, about 10 us a decode step). Not ready: the pair of attention kernels (all shapes).
