# Kernel limits by row count, in the one-Spark engine

- **Date:** 2026-12-28
- **Status:** open; the unit tests passed, no engine has been started for it
- **Base commit:** `22cf6915478` (`exp/2026-12-28-one-spark-gains`: candidate-91 r13 with the gains of 2026-12-28), shape `tp1`, 64 KiB pages
- **One variable:** the `packages/spark_ds41` of `exp/2026-12-28-kernel-limits-on-gains`, which is that base with `2026-12-28-kernel-limits-by-shape` merged

## Question

Kernel by kernel, prompts of 256 to 1,535 rows and decode gain (`2026-12-28-kernel-limits-by-shape`). How much of it does a request on one Spark see?

## What is expected, written before the runs

One Spark does not hold the experts of such a prompt. In `2026-12-28-memory-for-experts` a prompt of 1,023 tokens took 7.4 to 7.7 s to its first token and read 90 to 93 GB. The kernels of a layer run while the
next experts of that layer arrive, so only those after a layer's last read are waited for. The kernel times without reads (0.17 s at 512 rows, 0.34 s at 768, 0.56 s at 1,023 for 40 layers) are therefore an upper
bound, and most likely the first token comes 0.05 to 0.2 s sooner from 768 rows on, 1 to 3%, and no measurable amount sooner below 512 rows. Decode with one request should gain 0.5 to 1%, which is about
what two boots can show.

Text routes more unevenly than the kernel timings assumed: `2026-12-28-kernel-limits-next/runs/text-routes.txt` has recorded answers at 166 experts a layer for 256 rows and 290 for 1,023, where the
assumed spread gave 318 and 375. That speaks for more gain than timed. One boot records the routes of these prompts, to check.

## Merge

The two branches merge without a textual conflict. What needed a decision:

- On this base the condition for the one-bit kernels is still in `MoeExpertsV41Plan.run`; there it asks for `decode_1bit_max_rows`. `workspace_specs` still reserves for `DECODE_1BIT_MAX_ROWS`, which is never too little.
  `moe_experts.py` asks for the constant only on the path without expert slots, where the two are equal.
- One Spark: 16-row tiles to 255 rows, 32 to 1,023, 64 to 2,047, then 96. Two Sparks: 32 from 512. The tests of both branches say so now.
- Prompt steps below `BORROW_MIN_ROWS` (1,024) take their scratch from PyTorch and not from the slots. Their largest one grows from about 0.14 to 0.21 GB on one Spark. Every boot records the lowest memory available.

## Method

`node.sh all` on one node: the unit tests in the image of candidate-91 r12, then boots without, with, with, without. Every boot has the same number of expert slots, the one that the freed memory gave on that node. `client.py` asks
at temperature 0, by width (256-511, 512-767, 768-1,023, 1,024-1,535 rows):

- `again`: a text a second time as a new conversation, 2 a width: most of its experts are still in memory;
- `turn`: the second turn of a conversation, 2 a width;
- `new`: a new text, 4 a width;
- `tail`: a chunk of 32,768 tokens and a last one of the width, 1 a width;
- `one`, `four`: 256 tokens of decode for eight prompts one by one, and in two groups of four.

The recorder of routes (`routes.patch`) is in all four boots and writes only at the end of the last one, after everything is timed; `new` and `tail` are then asked once more.

## Rule

A test that fails only with the change, or an answer that differs from the first boot's, stops everything. A group is faster or slower only if both boots with the change are on the same side of both without.
The expert tiles stay for a width if no group of that width is slower. The first start with the change compiles kernels, so only the second one's start time is compared.

## Unit tests, 28 December, 21:45 to 21:54 UTC

Commit `8be3fd5a803` in the image of candidate-91 r12, 17 files: 801 passed, 2 skipped (`runs/unit-tests.txt`).

`test_deepseek_v41_expert_slots.py` had one failure while other test files ran beside it: `cudaHostAlloc` of 327,680 bytes returned error 2, out of memory, in
`test_zero_copy_pinned_allocation_and_alignment`. Run alone, all 34 of its tests passed. The test does not touch the changed limits, but why so small a request failed was not looked into.
