# Split steps up to 768 rows go in bands

**Status: kernels timed and tested on one node on 28 December 2026. The exchange between Sparks is not timed, so it needs a ring before it is merged.**

**Base commit:** `9f61dd05632` (candidate-91 r14). **One variable:** the path of the experts' output while a step is split over the Sparks and has at most 768 rows.

## What was wrong

From 205 rows on three Sparks and 409 on four, the output of the experts is split over the Sparks (`sp_prefill.resolve_min_rows`). Above 768 rows it goes out in ten column bands,
and a kernel that projects down and sums at once writes each band. Up to 768 rows it went out as whole rows, because `f660522e154` keeps the bands away from steps that the
one-bit kernels can serve (`prefer_1bit`). But those kernels need the whole output and never run in a split step.

## Change

- `moe_experts.py`: `prefer_1bit` goes.
- `moe.py`, `_l2_ticket_kernel_for`: the kernel that projects and sums at once also serves split steps below 512 rows. Plain bands alone would lose there.

Other steps are untouched: decode steps are never split, and two Sparks have no bands at all, on purpose.

## Question and rule

Written before the first run (`experiments/2026-12-28-kernel-limits-next` on its branch): does each change shorten its kernel at the rows a step really launches, and does
nothing get slower? Every arm must write the same bytes.

## Results

One layer's kernels on dgx1, image `spark-ds41f:exp-candidate-91-r12`, all experts in memory, routes of two recorded texts, cold. Per cent against the served path:

| Rows | Three: plain bands | **Three: this change** | Four: plain bands | **Four: this change** |
|---:|---:|---:|---:|---:|
| 205 | -1.9, -1.5 | **+2.5, +2.6** | not split | |
| 256 | -0.7, -1.2 | **+3.3, +3.4** | not split | |
| 320 | -3.3, -3.5 | **+4.5, +3.4** | not split | |
| 384 | +0.9, -2.3 | **+2.4, +5.3** | not split | |
| 409 | | | -0.6, -0.1 | **+3.0, +2.0** |
| 448 | -3.0, -1.2 | **+5.3, +5.4** | -0.1, 0.0 | **+3.4, +3.9** |
| 511 | +0.7, -0.8 | **+8.6, +5.4** | 0.0, +0.2 | **+5.0, +5.1** |
| 512 | -0.7, -1.4 | **-1.4, +0.1** | +0.9, +1.2 | **+0.8, +1.8** |
| 568 | -1.8, +1.5 | **-0.1, +2.7** | +1.0, +1.9 | **+1.3, +2.2** |
| 640 | +0.7, +2.1 | **+0.9, +3.9** | +0.1, +0.8 | **+2.7, +5.1** |
| 768 | +1.1, +3.2 | **+1.8, +3.8** | +4.8, +2.7 | **+1.7, +3.0** |

- For layers 0 to 19 that is 2 to 8 ms of 80 to 130 ms on three Sparks below 512 rows, and 1 to 4.5 ms of 90 to 110 ms on four. Layers 20 to 39 do not count: they see only a prompt's last 128 rows (`replay_window`). Until 29 December this line counted 40 layers.
- At 512 rows three Sparks are level: one text -1.4 [-4.3, +0.3], the other +0.1 [-3.2, +1.1].
- Every row with experts has the same bytes in every case. Rows without any expert are left as they were by the combined kernel, where the served path writes the shared
  expert's part. In a split step only the filling at the end of a prompt has such rows.
- **Not measured:** the exchange. Bands send ten smaller messages while the kernels run, as every step above 768 rows does today.

## Commands

The timing tool is on `exp/2026-12-28-kernel-limits-next` at `ebe4dc34684`, on a node held for it:

    experiments/2026-12-28-kernel-limits-next/run.sh OUT.jsonl deferred.py 3
    experiments/2026-12-28-kernel-limits-next/run.sh OUT.jsonl deferred.py 4

## Tests

On dgx1 in image `spark-ds41f:exp-candidate-91-r12`, commit `b5e41e34926`: expert kernels, split steps, padding and prepared kernels, 543 passed, none failed.

New: `test_split_steps_give_the_same_bits_in_bands` (bytes on both shapes), and the row counts 205, 409 and 768 in
`test_banded_exchange_is_off_on_every_rank_when_one_has_no_experts`.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | no, nothing is split | - | nothing |
| Two | no, bands are off there | - | nothing |
| Three | first token of prompts whose last chunk or whole length has 205 to 768 rows | kernels only | a boot against r14: first token at 256, 384, 512 and 768 tokens, answers compared |
| Four | the same from 409 rows | kernels only | the same at 448, 512, 640 and 768 tokens; **test this shape first** |
| Six and more | the same code; from which rows a step is split depends on the profile | nothing | kernels at that width first |
