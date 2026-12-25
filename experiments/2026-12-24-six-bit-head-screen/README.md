# A 6-bit first pass over the output head

**Status: measured Step 1 on `tp4-switched` (`sp1`–`sp4`), failed `greedy4` saving gate (`-54.8 µs` at `5..8` rows, `-96.2 µs` at `9..16` rows, up to `-867.3 µs` at `65..127` rows), dropped.** Base: `9192e5d2e86` (`candidate-90` `r10g`, image `spark-ds41f:exp-candidate-90-r10g`). The change is `88abb2d4d06`, all of it in `packages/spark_ds41`.

**One variable:** the bits a weight in the head's screening table, 8 to 6.

## What changes

Picking a token first reads a coarse copy of the output head, to find the vocabulary rows that could still win. It then reads only those rows at full precision (12 bits, exact), and they decide the token.

| | 8 bits (r9d) | 6 bits |
|---|---:|---:|
| Read first, a rank on `tp4` | 165 MB | 124 MB |
| Table in the display carve-out, a rank on `tp4` | 165 MB | 124 MB |

- **Lossless.** Each row carries a limit on how far its coarse score can be from the exact one. A coarser copy has wider limits, so more rows get the exact read. No row that could win is skipped.
- **The limit's allowance for FP32 rounding doubles**, to `0.001` of the row's norm. It covers the worst case of adding 5,120 products in both reads.
- **No switch.** The 6-bit table replaces the 8-bit one for greedy steps, sampled steps and the drafter's fallback.
- The 41 MB saved a rank lies in the display carve-out. Only another weight placed there can use it.

## What is known and what is not

Four bits failed on 2,400 real steps ([record](../2026-12-22-head-screen-4bit/README.md)): nearly the whole vocabulary survived the first pass. At 8 bits, 9 to 91 rows survive.

**How many survive at 6 bits decides this test.** The figures below are estimates, from a model fitted to the 4-bit and 8-bit counts:

| Step | Rows left (estimate) |
|---|---:|
| about 6 rows, best token only | 340 |
| about 6 rows, best four (what production asks for) | 1,700 |
| 64 rows, best token only | 3,400 |

- One surviving row costs 7,680 bytes, so 6 bits stop saving bytes at about 5,400 rows.
- The expected gain is about 0.14 ms of a 25.9 ms step, or 0.5% for one stream. That is below what a suite can show, so the bundle's times decide.

## Order

1. **Count and time, no build** (`count.json`). One test boot of r9d saves the head's inputs to `cache/head-inputs-6bit` on rank 0's node. Take no timing from that boot. Then `bundles/six` runs the image's head and this branch's head side by side on those inputs, over each rank's real shard.
   - The bundle mounts `vocab.py` from the checkout it runs in, so that checkout must be at this branch. It stops with a message if it is not.
   - The saved inputs hold served benchmark text. Keep them on the node and delete `cache/head-inputs-6bit` afterwards.
2. **Build** `spark-ds41f:exp-six-bit-head-screen-r1` from this branch with `tp4.json`, only if step 1 passes.
3. **Image tests.** Bundle `tests.json`, then run it with `scripts/lab.py kernel-local`:

   ```sh
   scripts/release_tests.py bundle experiments/2026-12-24-six-bit-head-screen/tests.json \
     spark-ds41f:exp-six-bit-head-screen-r1 ~/spark-lab/bundles/six-bit-head-tests six-bit-head
   ```

4. **Gate** (`gate-tp4.json`): determinism with and without log-probabilities, and batch invariance with sampled requests alongside.
5. **Qualify** (`qualify-tp4.json`): two boots of the `release`, `single-stream` and `sampled` suites, against candidate-88's recorded runs.

## Pass

Step 1, all of these:

- exit status 0: 6 and 8 bits pick the same tokens with the same scores in every step, and the greedy ones match the full head;
- `greedy4` saves at least 60 µs on average at 1 to 4, 5 to 8 and 9 to 16 rows;
- no `greedy4` or `sampled` band is slower on average.

Steps 3 to 5: every test and gate passes, and no suite point is slower than the recorded runs beyond their spread.

## Stop

- **`greedy4` misses its saving at 1 to 16 rows:** drop it. Too many rows survive, and no kernel work changes that.
- **Only wide steps are slower:** drop it too, unless their share of served steps makes the total a gain. Do not keep two tables: that costs 124 MB more a rank.
- **Any token or score differs:** a defect. Keep the inputs of that step and fix it before going on.

## Checked without a GPU

The table's C++ builder and the kernels' decode ran on a CPU behind stand-ins for the CUDA functions, over 24 rows of 512 weights:

- every weight decoded to its nearest level, and all 65,536 byte pairs decoded to the right values;
- every finite row lay within its limit, including rows of zeros and rows with far outliers;
- rows with an infinity or a NaN got an infinite limit, so they always get the exact read.

TileLang has not compiled the two changed kernels yet.

Host test suite: 1,331 tests, 2 errors, both in `test_mid_cut` and in code this branch does not touch.

## Runs

Step 1 measured on `tp4-switched` (`sp1`–`sp4` / `spark-0009`–`spark-0012`) against `spark-ds41f:exp-candidate-90-r10g`:

1. Capture boot (`experiments/2026-12-24-six-bit-head-screen/count/tp4-switched-dev.json`, `--empty-kv-cache`, not timed): ran `scripts/sonar_determinism.py --tokens 192 --long-lines 700 --wide --no-logprobs` (`0` differences) and `scripts/batch_invariance_gate.py --repeats 3 --scenarios plain_nothink,shared_prefix,mixed_sampled` (`0` mismatches), saving 1,200 real served steps (`10,601` tokens across `1..127` rows) to `cache/head-inputs-6bit`, then stopped the engine.
2. Side-by-side head screen (`scripts/lab.py kernel-local experiments/2026-12-24-six-bit-head-screen/bundles/six` on `sp1`), followed immediately by deleting `cache/head-inputs-6bit` on all four nodes:
   - **Parity (`calls_that_differ`):** `6bit_against_8bit = 0`, `6bit_against_full_head = 0` (exit 0).
   - **Surviving vocabulary rows (`left`, max rank out of 32,320 rows per rank) and cold-L2 whole-head time (`time`, slowest rank, µs):**

| Case | Rows | Steps (count / timed) | 8-bit left `p50` (`p90`) | 6-bit left `p50` (`p90`, `max`) | 8-bit mean, µs | 6-bit mean, µs | Saved (`8bit - 6bit`), µs | Steps slower |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `first_pass` | `1..4` | 18 / 18 | — | — | 736.0 | 579.9 | `+156.1` | 0 / 18 |
| `greedy` | `1..4` | 18 / 18 | 8 (14) | 57 (293, 9,203) | 762.9 | 648.4 | `+114.5` | 1 / 18 |
| **`greedy4`** | **`1..4`** | **18 / 18** | **28 (54)** | **570 (1,343, 12,185)** | **780.3** | **707.0** | **`+73.3`** | **1 / 18** |
| `sampled` | `1..4` | 18 / 18 | 2 (4) | 3 (5, 18) | 775.3 | 625.1 | `+150.1` | 0 / 18 |
| `first_pass` | `5..8` | 1,037 / 24 | — | — | 750.9 | 593.5 | `+157.5` | 0 / 24 |
| `greedy` | `5..8` | 1,037 / 24 | 21 (42) | 491 (2,461, 12,444) | 775.9 | 683.1 | `+92.8` | 4 / 24 |
| **`greedy4`** | **`5..8`** | **1,037 / 24** | **71 (125)** | **1,454 (6,492, 17,275)** | **784.4** | **839.2** | **`-54.8`** | **8 / 24** |
| `sampled` | `5..8` | 1,037 / 24 | 7 (14) | 31 (195, 1,125) | 786.5 | 645.7 | `+140.8` | 0 / 24 |
| `first_pass` | `9..16` | 25 / 24 | — | — | 754.3 | 600.5 | `+153.7` | 0 / 24 |
| `greedy` | `9..16` | 25 / 24 | 36 (62) | 870 (4,189, 7,406) | 775.7 | 709.0 | `+66.7` | 2 / 24 |
| **`greedy4`** | **`9..16`** | **25 / 24** | **116 (208)** | **2,916 (9,043, 12,688)** | **792.4** | **888.6** | **`-96.2`** | **16 / 24** |
| `sampled` | `9..16` | 25 / 24 | 13 (23) | 42 (395, 1,617) | 794.9 | 669.0 | `+125.9` | 0 / 24 |
| `greedy4` | `17..32` | 80 / 24 | 252 (406) | 6,111 (14,715, 16,629) | 872.1 | 965.9 | `-93.8` | 13 / 24 |
| `greedy4` | `33..64` | 35 / 24 | 478 (769) | 14,370 (19,059, 20,239) | 1,001.1 | 1,502.5 | `-501.4` | 24 / 24 |
| `greedy4` | `65..127` | 5 / 5 | 701 (1,056) | 18,740 (20,477, 20,477) | 1,207.4 | 2,074.7 | `-867.3` | 5 / 5 |

## Conclusion

**Stopped and dropped at Step 1.** Although 6 bits is 100% lossless (`0` differing calls across 1,200 served steps) and cuts the first-pass table read by ~154–158 µs at `1..16` rows, production's top-4 greedy check (`greedy4`) leaves `1,454` (`p50`) to `6,492` (`p90`) surviving rows at `5..8` rows (a single-stream DSpark decode step) and `2,916` (`p50`) to `9,043` (`p90`) at `9..16` rows. The scattered 12-bit exact refinement of those survivors makes `greedy4` `54.8 µs` slower at `5..8` rows, `96.2 µs` slower at `9..16` rows, and `501–867 µs` slower at `33..127` rows, missing the `>= +60 µs` gate across `5..16` rows. `cache/head-inputs-6bit` was deleted from all four nodes.
