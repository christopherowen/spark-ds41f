# Fewer blocks an SM for three small kernels, timed in long trains

Status: open, nothing has run. Base commit: `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`). No source is changed before the timing.

## One variable

The number of blocks that a kernel's registers must leave room for on an SM (`__launch_bounds__`), for three kernels, one at a time.

## Question and rule, before the first run

On 28 December (`2026-12-28-compiler-pragmas`) each of them gained at some row counts and lost at others, on launches of 3 to 40 us timed 1 to 16 at a time. The GPU's timer moves in steps of 1.024 us, so a step was 3 to 4% of such a sample.

| Kernel | Setting | Gained | Lost |
|---|---|---|---|
| `mhc_post_collapse_norm` | 4 blocks | 64 rows warm, +5.5 to +10.8%, level cold | 1 to 9 rows, up to -18% cold and -8% warm |
| `mhc_finalize_prefill` | 6 blocks | 128 to 207 rows, +1.3 to +4.9% cold, +2.9 to +8.7% warm | 300 and 342 rows warm, -8 and -12% |
| `engram_post_gate_blocked` | 3 blocks | 97 rows warm on two to four Sparks, +5.6 to +14.3% | 6 rows on four Sparks, -3.9% cold and -5.4% warm |

1. Which of these stay in trains of 500 us, and outside what the plain build shows against itself?
2. The rule: a setting is used from and up to the row counts where it wins or is level both cold and warm. The kernel is built twice and the code picks by rows, which it knows when it launches. If the gain exists only warm, it counts only for a
   launch whose inputs the kernel before it has just written.
3. The reason has to be named: registers, instructions, or blocks that run at once at that row count.

What it can bring is small: the norm runs once a layer or less, 7 us at 64 rows, so 5 to 10% are at most 0.03 ms of a step with ten requests.

## Cluster shapes

All: the kernels are the same on every shape, only the number of Sparks that the norm and the gate read from differs (1 to 8 in the tests).

## Commands

```
experiments/2026-12-29-small-kernel-limits/session.sh OUT tests/kernels/test_deepseek_v41_tilelang_mhc.py tests/kernels/test_deepseek_v41_tilelang_engram.py
```
