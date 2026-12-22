# A 4-bit first pass over the output head

**Status: measured on `r5` (`dgx1..dgx4`), dropped.** Base commit: `7d346e6faa0`, on candidate-88's `r5` image (`sha256:74bcd796a3216c4e17e0ef82430a43c4d8a659c59b8a7a110e79f1b11bcd00b8`).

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

## Results (`head-screen-4bit-r2` on `r5`, `dgx1`)

Captured `2,400` real `W_q`-screened decode steps (`21,459` query rows across the `[129280, 5120]` head, `32,320` vocabulary rows per `TP4` shard) using `--no-logprobs` `sonar_determinism.py --wide` (`6/6` scenarios `identical: true`) and `batch_invariance_gate.py` (`0/48` solo mismatches, `0/144` batch mismatches), then cleaned up `cache/head-inputs-4bit` on `dgx1`.

- **Certificate (`true_best_rows_dropped`):** `0` across all `2,400` steps and all three 4-bit designs (`largest_bound_error <= 1.21e-6`).
- **4-bit first-pass kernel speed (`dgx1`):** passes the `>= 1.6x` gate at `1..32` rows:
  - `1` row (`tile=16`): `8bit` `690.9 us` vs `4bit` `404.2 us` (**`1.710x`**)
  - `6` rows (`tile=16`): `8bit` `698.2 us` vs `4bit` `410.4 us` (**`1.701x`**)
  - `16` rows (`tile=16`): `8bit` `717.5 us` vs `4bit` `422.6 us` (**`1.698x`**)
  - `32` rows (`tile=32`): `8bit` `751.3 us` vs `4bit` `466.7 us` (**`1.610x`**)
  - `64` rows (`tile=64`): `8bit` `811.7 us` vs `4bit` `573.0 us` (`1.417x`)
  - `96` rows (`tile=128`): `8bit` `947.9 us` vs `4bit` `837.2 us` (`1.132x`)
- **Surviving vocabulary rows & total bytes read per rank (`mb_mean`):**
  - **Greedy (`cut="rank"`, against each rank's own best score):**
    - `[1, 4]` rows (`30` steps): `8bit` `p50=9 / p90=14` (`165.6 MB`); `4bit` `p50=23,985 / p90=31,742` (`265.8 MB`); `4bit_blocks` `p50=23,707 / p90=31,730` (`266.2 MB`); `4bit_then_8bit` `p50=82 / p90=654` (`147.8 MB`, **`89.3%`** of `8bit`)
    - `[5, 16]` rows (`2,123` steps): `8bit` `p50=21 / p90=44` (`165.7 MB`); `4bit` `p50=30,871 / p90=32,251` (`312.7 MB`); `4bit_blocks` `p50=30,788 / p90=32,246` (`314.0 MB`); `4bit_then_8bit` `p50=268 / p90=1,555` (`165.7 MB`, **`100.0%`** of `8bit`)
    - `[17, 127]` rows (`247` steps): `8bit` `p50=91 / p90=189` (`166.3 MB`); `4bit` `p50=32,296 / p90=32,317` (`329.2 MB`); `4bit_blocks` `p50=32,295 / p90=32,317` (`331.2 MB`); `4bit_then_8bit` `p50=1,996 / p90=5,969` (`189.2 MB`, **`113.8%`** of `8bit`)
  - **Sampled (`cut="all"`, noise-free global best across ranks):**
    - `[1, 4]` rows (`30` steps): `8bit` `165.5 MB`; `4bit` `100.1 MB`; `4bit_blocks` `101.7 MB`; `4bit_then_8bit` `90.7 MB` (`54.8%`)
    - `[5, 16]` rows (`2,123` steps): `8bit` `165.5 MB`; `4bit` `172.2 MB`; `4bit_blocks` `172.9 MB`; `4bit_then_8bit` `114.9 MB` (`69.4%`)
    - `[17, 127]` rows (`247` steps): `8bit` `165.7 MB`; `4bit` `161.2 MB`; `4bit_blocks` `161.7 MB`; `4bit_then_8bit` `111.2 MB` (`67.1%`)
- **Conclusion: drop.** Neither single-pass 4-bit screen (`266..331 MB` on greedy, almost the entire `32,320`-row shard surviving) nor two-pass `4bit_then_8bit` (`147.8..189.2 MB` on greedy, `114.9 MB = 69.4%` on `[5, 16]` even under the optimistic noise-free global cut) meets the `<= 65%` (`<= 107.6 MB`) byte-read gate across `1..16` rows. Keep the existing 8-bit `W_q` screen.
