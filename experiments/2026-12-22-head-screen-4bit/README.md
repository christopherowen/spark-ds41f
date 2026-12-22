# A 4-bit first pass over the output head

**Status: not compiled, not measured on a GPU.** Base commit: `31c4a3e2690`, on candidate-88's r4 image.

**One variable:** the bits a weight in the head's screening table, 8 to 4.

## Why

Picking a token does not read the whole output head at full precision. Up to 16 sampled rows, and at any greedy width below 128, a step first reads an 8-bit copy (165 MB a rank). It then reads in full only the vocabulary rows that could still win. That first read is most of the head's cost, and 4 bits would halve it.

The bound stays certified, so the chosen token cannot change. A coarser table makes the bound wider, so more rows survive to the full-precision read. **How many survive decides this test, and nothing we have saved answers it:** existing traces hold per-layer states, not the head's input.

## What runs

`run.json` has two parts and needs no build:

1. **Capture.** One test boot (`tp4.json`) saves the head's input from every eighth step of the `single-stream` and `screen` suites to `cache/head-inputs-4bit` on rank 0's node. The hook changes no computation, but it stalls the GPU, so take no timing from this boot.
2. **Bundle.** `bench.py` counts the surviving rows on those states, using each rank's real shard of the head. It then times `screen4.py` against today's screen at 1 to 96 rows.

| Design | Bytes read first | Bound |
|---|---|---|
| `8bit` | 165 MB | one residual norm a row (today) |
| `4bit` | 83 MB | one residual norm a row |
| `4bit_blocks` | 85 MB | a residual norm for each of 16 column blocks |
| `4bit_then_8bit` | 85 MB | as above, then a second 4-bit plane of the survivors only |

Greedy steps compare against their own rank's best score, sampled steps against the best of all ranks. Both are counted.

## Risks

- If a tenth of the vocabulary survives, the second read costs back part of the saving, and it is scattered instead of sequential.
- The count uses the noise-free score. Sampled steps add noise, which moves the cut.
- The captured states contain served text from the benchmark prompts. They stay on the node.

## Pass

All of these, at 1 to 16 rows:

- no design drops a true best row (the bundle's exit status);
- one 4-bit design reads at most 65% of today's MB on the slowest rank;
- the 4-bit screen is at least 1.6 times as fast as the 8-bit one.

If the rows left are too many, stop there: no kernel work can fix it. If it passes, the next step is to build the winning design into `vocab.py`.
