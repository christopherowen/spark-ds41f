# What sorted free memory gives one Spark

**Status: measured. On one Spark the sort gives nothing and costs nothing while serving; it stays on.** Decode with one request
changes by 0.06% ± 0.16%, the first token of long prompts by -0.1 to +0.4%. Nothing in `packages/` or `spark_ds41f/` changes.

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages
(`experiments/2026-12-27-candidate-91/tp1-4k.json`, 5,472 expert slots in GPU memory). Node: `spark-0013`. Image: r6's, with
`spark_ds41` of this checkout mounted over it, which is all that r7 to r10 changed in it.

## Question

`cluster start` hands free memory out one 64 GiB half of the DRAM after the other since
`experiments/2026-12-27-page-kind-sort`, which is part of the base. It was timed on `tp4-ring`, `tp3-triangle` and
`tp2-switched`, not on one Spark. There the engine takes about 110 GiB, so its memory must span both halves whatever the
order is, and since 2026-12-26 the slots are GPU memory, which has the larger gain in the memory timings.

1. Does a normal `cluster start` on one Spark sort, and do the big pools still lie in order when the engine serves?
2. What does the order give, and does it cost anything?

## The one variable

Whether `spark_ds41f/free_memory.py` runs after the clean-up and before the engine starts. Both arms shuffle free memory
first, as a node in use may have it, and run the same clean-up.

## Commands

On the node, in a clean checkout of this branch:

```sh
export EXPERTS=DIRECTORY_OF_layer_NNN.bin
experiments/2026-12-28-sorted-memory-one-spark/arm.sh normal normal OUTDIR        # cluster start as it is, no timing
experiments/2026-12-28-sorted-memory-one-spark/arm.sh without-1 without OUTDIR    # then with-1, with-2, without-2
python3 experiments/2026-12-28-sorted-memory-one-spark/compare.py OUTDIR
```

- `client.py`: eight prose and eight code prompts one at a time, two groups of four of each at once, two prompts of 29K
  and 32K tokens and two of 119K and 124K (the groups `long-25k` and `long-100k`). Temperature 0, the same order in every boot. Decode speed is counted from the first token.
- `where_experts.c`, after the client: compares the first 16 bytes of every 64 KiB of RAM (`/proc/kcore`, read only) with the
  first 16 bytes of every MiB of the experts in the prepared files. So it finds the physical address of the slots without a
  change to the engine. `where_table.py` sums it up.

## Rule, written before the runs

- A gain counts if both boots with the sort beat both boots without it.
- The sort stays on by default if decode with one request is not slower (both boots with it slower than both without),
  and the first token of the long prompts comes not more than 1% later on the means.
- All answers must be the same in the four boots.

It already is the default, so the runs say what it gives and whether it costs anything here.

## Results

`spark-0013`, 2026-12-28, 13:45 to 14:36 UTC. All runs: `runs/`.

### Does a normal start sort, and where do the slots lie?

Yes. `tp1.json` and `tp1-4k.json` both have the step on, and the start plan says so: "every node: drop clean caches, compact memory
and put it in order by DRAM half". Nothing more is printed unless it fails, which is a warning. The boot `normal` ran `cluster start`
as it is, and its slots lie like those of `with-1` and `with-2`.

| Experts whole in one half | W1 and W3 tiles | W2 tiles | a layer's W1 and W3 in the same half |
|---|---:|---:|---:|
| without the sort, boots 1 and 4 | 63%, 62% | 73%, 73% | 54%, 54% |
| with the sort, boots 2 and 3 | 87%, 87% | 100%, 99% | 56%, 55% |
| `normal`, before any prompt | 88% | 100% | 65% |

- Without the sort many experts are whole in one half anyway: half of the free memory is blocks of 32 MiB, and an expert's tiles
  are 11.25 and 5.6 MiB.
- The sort does not reach free pieces below 2 MiB. There are about 9 GiB of them, from both halves, and the loader leaves them
  to the slots. The 12% of the experts that are
  still split lie in such pieces: their megabytes are scattered over both halves.
- Nothing after the start undoes the order: after nine minutes of prompts, in which the last 526 slots are given away and taken
  back, the share is the same as right after the start.

Only the experts' tiles, about 87 GiB of the engine's 110, were located. The dense weights and the buffers were not.

### Speed

Order of the boots: without, with, with, without.

| | without, boots 1 and 4 | with, boots 2 and 3 | change | |
|---|---:|---:|---:|---|
| prose, 1 request: decode, tok/s | 17.26 / 17.26 | 17.30 / 17.26 | +0.12% | both faster |
| code, 1 request: decode, tok/s | 20.95 / 20.97 | 20.98 / 20.94 | +0.00% | overlap |
| both, 1 request: decode, tok/s | 18.93 / 18.93 | 18.96 / 18.92 | +0.07% | overlap |
| prose, 4 requests: decode, tok/s | 26.32 / 26.39 | 26.35 / 26.32 | -0.06% | overlap |
| code, 4 requests: decode, tok/s | 27.00 / 27.16 | 27.06 / 26.99 | -0.19% | overlap |
| both, 4 requests: decode, tok/s | 26.66 / 26.77 | 26.70 / 26.65 | -0.12% | overlap |
| prompts of 29K and 32K tokens: first token, s | 16.467 / 16.452 | 16.492 / 16.570 | +0.43% | both slower |
| prompts of 119K and 124K tokens: first token, s | 45.546 / 45.492 | 45.416 / 45.514 | -0.12% | overlap |
| short prompts, 1 request: first token, s | 1.704 / 1.709 | 1.708 / 1.710 | +0.15% | overlap |
| short prompts, 4 requests: first token, s | 4.048 / 4.059 | 4.050 / 4.030 | -0.35% | overlap |
| 1 request: read from the drive, GB per group | 130.26 / 130.18 | 130.09 / 130.14 | -0.08% | both faster |
| 4 requests: read from the drive, GB per group | 456.01 / 454.77 | 453.65 / 453.94 | -0.35% | both faster |
| long prompts: read from the drive, GB per group | 272.88 / 274.14 | 274.40 / 273.58 | +0.18% | overlap |

- One request, each of the 16 prompts against itself: +0.06% ± 0.16% (95%).
- The 40 answers of a boot are the same in all four. No failed request, no error in a log, and no clock limit active at the end of a boot.
- Lowest memory available: 3.63 and 3.60 GiB without, 3.59 and 3.62 GiB with the sort.
- The sort takes 1.6 s of a start of about 74 s. No huge page is left behind.

By the rule: "prose, 1 request" counts as a gain, but of 0.12%, and the prompts of 29K and 32K tokens start 0.43% later (0.07 s) on
both boots, inside the 1% that the rule allows. Neither is worth anything. The rule for keeping it on is met.

## Why it gives nothing here

The memory timings gain 7 to 9% when 512 MiB that are read at once lie in one half. On one Spark a layer reads experts from all over
90 GiB of slots, and any expert may be in any slot. So with or without the sort about half of what a layer reads lies in either half
(54% and 56% in the larger one). That is an inference from where the slots lie; the engine was not timed on memory in one half only.

Sorting the pieces below 2 MiB as well would make the last 12% of the experts whole. Going from 62 to 87% changed nothing
measurable, so that was not built. Keeping each layer in one half gave 0 to 0.4% on three Sparks
(`exp/2026-12-27-layer-memory-layout`).

## Decision

Keep `cluster start` as it is. The step is shared by all shapes, helps on two and four Sparks, and costs one Spark 1.6 s per start.

Not covered: 64 KiB pages on one Spark (`tp1.json`, 5,640 slots), because no node with that kernel was free; the state in which days
of serving leave free memory, since both arms shuffled it on purpose. That makes the
difference between the arms larger, not smaller.
