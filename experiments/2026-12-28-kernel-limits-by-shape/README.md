# Why a kernel setting wins only at certain row counts

- **Date:** 2026-12-28
- **Status:** causes read from the code, traces and earlier recorded timings; fixes written, not yet compiled or timed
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

## Causes, from the code (before any run of this record)

Every kernel below has a fault of its own at the row counts where a setting won. The setting only covered it.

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

## Before any run: what a trace of real decode steps shows

`tools/waves.py` reads the grid, registers and shared memory of every launch from the two traces of `2026-12-28-one-spark-step-time`
(one request, 46 steps, mostly 2 of 6 rows live) and sets them against what fits on 48 SMs: `runs/waves-one-request.txt`.


- **Attention** is always launched for a request's 6 rows, mostly 2 of them live (1.9 to 2.95 on average), and picks its kernel by the 6: 24 blocks on 48 SMs, 8 to 12 of them with work.
  It takes 2.8 ms of a 114 ms step. The kernel for 1 to 4 rows cuts a live row into 20 pieces. Both write the same bytes.
- **The expert kernels** launch 27 to 30 waves and reach 84% of the memory bandwidth; the block count is not their limit.
- **The 8-bit projections on one Spark** (`32768 x 1280`, `5120 x 8192`) read 42 MB in 177 us, 237 GB/s: memory again. On four Sparks the same weights are a quarter and stay in L2.
