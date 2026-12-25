# A 6-bit first pass over the output head

**Status: written, not built or measured.** Base: `827c15da728` (candidate-88 r9d). The change is `88abb2d4d06`, all of it in `packages/spark_ds41`.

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

None yet.
