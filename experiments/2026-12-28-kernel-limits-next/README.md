# Kernel routes by what a launch holds

Status: kernels timed on dgx1 on 28 December; no engine has run any of it. Open: the index route loses in one case, the split steps are not timed.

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

### 1. Index selection (`runs/index*.txt`): wins for whole requests, loses for 24 rows of one request

All positions against block maxima, in per cent, over texts of 4K to 256K:

| Rows of the launch | Rows of one request, live | All layers but one | Layer that publishes candidates |
|---:|---|---:|---:|
| 12 to 60 | 6, 1 to 3 | -1.0 to +39.3 | +12.1 to +39.6 |
| 24 | 24, 24 | **-3.5 to -24.7** | **+17.8 to -17.0** |
| 96 | 6, 1 to 6 | -15.5 to +69.0 | +5.0 to +68.0 |

- `cc29f6b46e5` ends the new route at 60 rows, because it loses at 96 rows on short texts.
- **Open fault:** the rule reads "a multiple of six" as "whole requests". A step of 24 rows from one request with copied text is also one, and there block maxima win, by
  more the longer the text. Two Sparks allow 23 copied drafts, so exactly 24 rows; elsewhere a copy of 20 to 23 drafts is filled up to 24. 12 rows of one request are not
  timed. The commit must not be merged before the rule tells the two apart.
- Groups of six rows instead of four (`blocks6`) do not help below 96 rows.

### 2. Expert tiles (`runs/tiles/`)

**What the timing is good for.** `tile_heights.py` gives every step the whole output. The engine does so only while a step's output fits one sum: up to 204 rows on two and
three Sparks (2 MiB) and up to 408 on four (4 MiB), read from the profiles and `sp_prefill.resolve_min_rows`, not from a log. From there on the output is split over the
Sparks, and the one-bit kernels, the base of this timing up to 768 rows (511 on two Sparks), cannot run. So the 10 to 22% that 96-row tiles win at 512 to 768 rows on three and four Sparks is
**no gain for the engine**, which already has them there. `tools/deferred.py` times the split steps as the engine runs them; it has not run yet.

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

### 3. Attention (`runs/several-segments/`, `runs/pair/`)

- Several segments a block: 2 to 3% slower where one segment a block fits one wave. Closed, replaced by a pair of kernels of which the live rows choose one (`fbef59fc571`).
- The pair's tests first failed, 20 of 21. Cause: launched by name, the scanning kernel was given two scratch buffers of the splitting one ("expected 12 inputs, but 14 are
  provided"). The pair itself launches it correctly. Repaired in `3764fa45d8a`; the tests have not run again, and the pair is not timed.
