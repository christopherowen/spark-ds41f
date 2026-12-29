# Index scorer: a group of rows begins with each request

**Status: unit tests passed; not timed yet.**

**Base:** `exp/2026-12-29-index-scorer`, which has the scorer's three faults fixed and four blocks an SM. **One variable:** how the scorer with block maxima forms its groups of rows
and shares its blocks among them, for launches of up to 128 rows. Larger prompt chunks keep fixed groups of six rows.

## Why

The scorer reads a tile's keys once for all rows of a group that have the same pages. It took any four rows as a group. A request has six rows in a decode step, so every second group held
rows of two requests, which have no keys in common, and read the keys row by row without reading ahead. At eight full requests and 256K tokens that made it 71% slower than scoring all
positions, whose groups of three fit six rows (`exp/2026-12-29-index-six-rows`). For one request with 16 rows or more it was the other way round. Which route is faster therefore
depended on the rows a request has, and a captured graph is fixed by the launched rows of the whole step.

## What it does

- Every launch has 192 blocks, four an SM, whatever its rows.
- Each block reads all lengths and finds where a request begins. A row belongs to the request of the row above it when both read the same page at the end of the shorter text. Beginnings
  are often shared between requests, ends are not.
- A group holds up to six live rows of one request. Dead rows are in no group and cost nothing more.
- Every group gets one block. The others go to the groups by their tiles times (rows + 2): the keys of a tile cost about as much as scoring two rows.

A wrong guess costs time only. The scorer still compares the pages of the rows in a group before it shares a read.

## Question and rule, set before the run

Is one scorer enough, so that no route has to be chosen? It is if this one is at least as fast as both the scorer with groups of four and the route over all positions, for whole
requests, copied text and steps that mix them. If it is not, the simple version (`six96`: fixed groups of six rows, 96 blocks each) is compared with groups of four in the same run. A variant
that loses anywhere by more than the control's spread is looked into before it is chosen. Selected positions, candidates and written scores must be the same bytes.

## Commands

On a node held for it:

    experiments/2026-12-29-index-scorer/run.sh OUT.jsonl 2026-12-29-index-request-groups/timing.py [eight|twenty|losses|layers|rest]

## Tests

On dgx2 in image `spark-ds41f:exp-candidate-91-r15-locked`, commit `f483644369e`: `test_deepseek_v41_tilelang.py -k 'block_scorer or requests_of_any_size'`, 56 passed (01:18 UTC, 29 December).

- `test_block_scorer_on_decode_steps`: steps of 1 to 21 equal requests against the reference arithmetic, for groups of four, six and by request, at 65,536, 524,288 and 1,048,576 positions.
- `test_steps_with_requests_of_any_size`: one launch with whole requests, one live row, copies of 16 and 31 rows, an idle request, texts of 1 to 12,000 positions and two requests that differ
  only in their last page. Scores, selected positions and published candidates equal the reference by either route.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| All, with 1M context | decode steps from two requests on (layer 20: from 6 rows on), prompt chunks of 97 to 128 rows | nothing yet; the kernels do not depend on the number of Sparks | a boot on one shape: 1, 2, 4 and 8 streams at 4K and 32K, and answers that copy, compared |
| Any, with a shorter context | no, all positions are scored | - | nothing |
