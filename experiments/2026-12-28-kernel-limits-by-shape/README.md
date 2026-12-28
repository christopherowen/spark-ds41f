# Why a kernel setting wins only at certain row counts

- **Date:** 2026-12-28
- **Status:** rule written, nothing timed yet
- **Base commit:** `3110838d417` (candidate-91 r10). Image `spark-ds41f:exp-candidate-91-r7` (or r6) with this checkout's `spark_ds41` mounted.
- **One variable a timing:** one change to one kernel, or to the choice between two kernels that write the same bytes.

## The question

`2026-12-28-compiler-pragmas` found settings that make a kernel 5 to 17% faster at some row counts and slower at others, and dropped them.
Why only there? If the kernel is unbalanced at those row counts, the setting only hides or uncovers that, and the balance is what to fix.

For each kernel, by row count: blocks launched, blocks that fit an SM, waves; how much is left for the last wave; how many blocks have live work;
what padding rows cost; which limit is reached.

## What counts as a gain, written before the first run

- Kernel timing in alternating pairs, ten blocks of eight pairs, with the L2 cache cold and warm, as in `2026-12-28-compiler-pragmas`.
- A change stays at a shape if it is faster with the whole spread of the ten blocks above zero, and the bytes written are the same.
- There is no minimum gain. A shape that gets slower is a question: the cause is looked for, and the change then acts only where it wins, decided by
  the code from what it knows (row count, context, width). No switches.
- A change that adds a compiled kernel or a captured graph has to say what that costs at the start.

## Before any run: what a trace of real decode steps shows

`tools/waves.py` reads the grid, registers and shared memory of every launch from the two traces of `2026-12-28-one-spark-step-time`
(one request, 46 steps, mostly 2 of 6 rows live) and sets them against what fits on 48 SMs: `runs/waves-one-request.txt`.

