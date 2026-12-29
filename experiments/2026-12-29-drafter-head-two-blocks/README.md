# The drafter's head from 129 rows: two blocks an SM

Status: open, nothing has run. Base commit: `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`), whose head kernel no longer reads past its last row.

## One variable

`drafter_mxfp4_lm_head_pp256_kernel(blocks_per_sm=2)`: the compiler may use only as many registers as let two blocks run on an SM. The engine still builds the kernel with one.

## Question and rule, before the first run

On 28 December (`2026-12-28-compiler-pragmas`) two blocks were 10 to 17% faster at 240 to 480 rows, 0.9 to 1.9 ms a launch, and between -5.3 and +7.2% at 130 and 160 rows. They were dropped because 32 requests with 5 drafts are 160 rows.
Four Sparks have 64 seats, so up to 320 rows. The head has since got a repair for its padding rows, which is work the old timing did not have.

1. Is two still faster from some number of rows on, and is that number the same cold, served and warm?
2. The rule: two blocks from the lowest row count from which every larger one timed is faster in all three states and outside what the control shows; one block below it. The number of rows is known when the kernel is launched, so the code chooses.
3. The bytes must be equal. If no such row count exists the kernel stays as it is.

## Cluster shapes

| Shape | Seats | Most rows | Acts |
|---|---:|---:|---|
| Four to eight Sparks | 64 | 320 | above 25 requests |
| Three Sparks | 16 | 80 | never: another tile below 129 rows |
| Two Sparks and one | 8 | 40 | never |

## Commands

```
export BASE_COMMIT=de15338cd45 BASE_FILES=vocab
experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh OUT/head.jsonl 2026-12-29-drafter-head-two-blocks/head_blocks.py
experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh OUT/test.txt test tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k drafter
```
