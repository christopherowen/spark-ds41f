# Decode steps score the index over all positions

**Status: kernels timed on dgx1 and unit tests passed on dgx2 on 29 December 2026; an engine is missing.**

**Base:** `exp/2026-12-29-proven-next` (`df10fa6e96d`). The branch has two commits of code. The first repairs both scorers where padding rows ended the shared reads; it is the part of
`exp/2026-12-29-kernel-limits-for-candidate-91` that concerns the index, and nothing else of that branch is here. The second is the variable. The scorer and the selection over all positions are, to the byte, the ones that were timed.
**One variable:** steps of up to 96 rows no longer use block maxima. The rule that sent them there is removed; prompt chunks from 97 rows on keep block maxima.

## Why

Four layers choose the positions that the sparse attention reads: layers 2, 8 and 14 among 524,288 positions, layer 20 among 1,048,576, where it also names the candidates of the later layers. A
decode step used block maxima first in all four from two requests on, and in layer 20 from one. Two records had found cases where that is slower (`2026-12-29-index-scorer`, `2026-12-29-index-six-rows`),
always at certain row counts. The cause is not the number of rows but whose they are. That scorer takes groups of four rows, and a request has six in a step. So every second group holds
rows of two requests, which share no keys, and reads them row by row. The scorer of all positions takes groups of three for six rows and of four from twelve on. A mixed group there reads once for each run of rows
with the same page, so it loses little.

## Question and rule, set before the run

From `2026-12-29-index-request-groups`: is one scorer enough, so that no route has to be chosen? A way that loses anywhere by more than the control's spread is looked into before it is chosen. The selected positions
have to be the same.

## Result

Both runs have the same selected positions, live rows, in every case and every arm. Milliseconds a step, all four layers, cold, mean of the runs. "Old" is candidate-91 r15 as the engine runs it, "four" the
repaired block maxima with four blocks an SM, "by request" groups that begin with each request, "all" this change. Full table: `runs/step_ms.txt`.

| Requests of 6 rows, live | Text | Old | Four | By request | All |
|---|---|---:|---:|---:|---:|
| 1, all six | 4K / 32K / 128K | 0.15 / 0.21 / 0.36 | 0.08 / 0.15 / 0.29 | 0.07 / 0.15 / 0.29 | **0.05 / 0.12 / 0.27** |
| 2, all six | 4K / 32K / 128K / 256K | 0.49 / 0.54 / 0.88 / 1.67 | 0.09 / 0.29 / 0.83 / 1.60 | 0.08 / 0.22 / 0.47 / 0.82 | **0.07 / 0.18 / 0.45 / 0.77** |
| 4, all six | same | 0.49 / 0.62 / 1.43 / 2.66 | 0.11 / 0.37 / 1.19 / 2.37 | 0.10 / 0.30 / 0.83 / 1.54 | **0.09 / 0.26 / 0.75 / 1.39** |
| 8, all six | same | 0.50 / 0.80 / 2.13 / 4.27 | 0.15 / 0.56 / 2.00 / 4.29 | 0.14 / 0.48 / 1.46 / 2.98 | **0.13 / 0.43 / 1.32 / 2.50** |
| 8, two | same | 0.31 / 0.49 / 1.44 / 2.50 | 0.11 / 0.41 / 1.26 / 2.36 | 0.11 / 0.41 / 1.26 / 2.34 | **0.10 / 0.34 / 1.04 / 1.95** |

**Where it is slower.** A request that copies text has more rows in a step:

| Requests x rows, all live | Text | Old | Four | All |
|---|---|---:|---:|---:|
| 1 x 24 | 128K / 256K | 0.74 / 0.99 | 0.47 / 0.76 | 0.50 / 0.87 |
| 2 x 24 | 128K / 256K | 0.99 / 1.44 | 0.76 / 1.36 | 0.88 / **1.67** |
| 3 x 16 | 128K | 1.05 | 0.81 | 0.92 |
| 3 x 6 and 1 x 24 | 128K / 256K | 1.40 / 2.63 | 1.28 / 2.52 | 0.98 / 1.85 |

Of the decode steps timed, only two requests of 24 rows at 256K are slower than in candidate-91 (0.23 ms a step). Up to 32K tokens such steps are level within 0.02 ms. With sixteen requests at 4K,
layers 2, 8 and 14 take 5 us more than with four blocks and layer 20 takes 7 to 10 us less, so the step is level.

**Why.** Not the groups: both scorers take four rows at a time there. The runs have an arm that scores as the block-maxima route does and then selects among all positions (`scored`). It separates the two parts. For
two requests of 24 rows at 256K one of the layers 2, 8 and 14 takes 266 us with block maxima, 315 us with the same scorer and the selection over all positions, and 339 us in this change. So 49 of the 73 us are
the selection, which has to read every score of 48 rows, and 24 us are the scorer. For whole requests the same difference is 0 to 3 us with one or two requests, 17 us of 272 with eight at 128K and 48 of 518 at 256K.

**The repair, not written yet:** the scorer of all positions also writes the maximum of every 32 positions, and the selection reads those first. What it can save at most, a step: with six-row
requests nothing up to 64K tokens; 0.06 ms at eight requests and 128K, 0.17 at sixteen; at 256K 0.08 ms with four requests and 0.23 with eight; two requests of 24 rows 0.07 at 128K and 0.22 at 256K. The maxima
also have a cost of their own to write.

Prompt chunks of 97 and 128 rows are 2 to 23% slower over all positions, so they keep block maxima. Four blocks an SM instead of five would act only there now, and they are level: 2% faster to 3% slower. That change
is dropped, and so is the branch for six rows alone, which this one contains.

**Share of a decode step**, against recorded steps of release 1209 (`step_ms.py`), prose and code. Every Spark scores all rows, so the same time is worth more in a shorter step. The recorded steps had
short texts; at 128K a step takes longer and the share is smaller than shown.

| Sparks | 2 requests, 4K / 32K / 128K | 4 requests | 8 requests |
|---|---|---|---|
| One | 0.4 / 0.3 / 0.4% | 0.3 / 0.3 / 0.5% | not recorded |
| Two | 0.8 / 0.7 / 0.8% | 0.7 / 0.6 / 1.2% | not recorded |
| Three | 1.4 / 1.2 / 1.5% | 1.3 / 1.2 / 2.2% | 1.1 / 1.1 / 2.3% |
| Four | 1.7 / 1.4 / 1.7% | 1.5 / 1.3 / 2.6% | 1.2 / 1.2 / 2.6% |

These are steps with six live rows, prose. With two live rows it is about half. Part of the saving, at 4K nearly all of it, comes from the repairs.

## Runs

`runs/first.jsonl` (all stages, `AB_BLOCKS=4`, 02:45 UTC) and `runs/second.jsonl` (`copied one twenty layers losses`, `AB_BLOCKS=6`, 02:47 UTC): `timing.py` of `2026-12-29-index-request-groups` at `53983e097d8` and the
commit after it, on dgx1 with nothing else running, image `spark-ds41f:exp-candidate-91-r12`. In the first run the scorer alone at eight requests and 128K to 256K was disturbed (the control's spread is up to 25%
there); the selections, from which these tables are made, were not.

    experiments/2026-12-29-index-all-positions/step_ms.py experiments/2026-12-29-index-all-positions/runs/first.jsonl experiments/2026-12-29-index-all-positions/runs/second.jsonl

## Tests

New in `test_deepseek_v41_tilelang.py`: steps of one to sixteen requests, with dead rows, an idle request, copied text and a text of 100 positions select the same by either way, row by row, in both widths; and the
scratch reserved for the largest launch holds every smaller one. The repairs have a test of their own: decode steps of several requests against the reference arithmetic, for the scorer with block maxima.

On dgx2 on 29 December in image `spark-ds41f:exp-candidate-91-r15-locked`, commit `3611e51ad76`, all index tests of `test_deepseek_v41_tilelang.py` and `test_deepseek_v41_candidate_blocks.py`: 101 passed, 1 skipped (the check with Compute
Sanitizer, which the image does not have), none failed. Launch order, constant reads and prepared kernels (`test_deepseek_v41_tilelang_pdl.py` without its
one test that needs a quiet GPU, `test_deepseek_v41_tilelang_constant_reads.py`, `test_prepare_kernels.py`): 27 passed.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| All, with 1M context | layer 20 in every decode step, layers 2, 8 and 14 from two requests on | the kernels, which do not depend on the number of Sparks | an engine: answers with and without, decode with one, two, four and eight requests at 4K and 32K |
| All, with 512K context (262,144 positions) | from 16 rows on | no | the same |
| Any, with a shorter context | no, all positions are scored already | - | nothing |
