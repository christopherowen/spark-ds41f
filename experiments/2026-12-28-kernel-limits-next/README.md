# Kernel routes by what a launch holds

Status: written, not compiled, not timed. No number below comes from this checkout.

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

None yet.
