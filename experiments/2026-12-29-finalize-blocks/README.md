# Short pieces of a prompt: the finalize kernel leaves room for six blocks

**Status: built on 29 December 2026 and merged into `exp/2026-12-29-kernels-for-the-ring`, where its unit tests passed. No boot yet.** Base commit: `09ae09fccde` (`exp/2026-12-29-proven-next`). **One variable:** the number of blocks an SM that `mhc_finalize_prefill` leaves registers for, in pieces of 128 to 207 rows.

## Change

`mhc.py` builds the kernel twice, as before and with `T.annotate_min_blocks_per_sm(6)`, and picks by the rows of the piece: the second one from 128 to 207 rows, the first one for everything else. A prompt runs this kernel in pieces of
512 rows, so it acts on prompts of 128 to 207 uncached tokens and on last pieces of that size. No setting. An engine compiles four more kernels at its first start.

## Evidence

Timed alone on 29 December (`exp/2026-12-29-small-kernel-limits`, dgx2, trains of 500 us, one run, 28 December before it with the same signs): the kernel is 1.3 to 5.8% faster with weights from memory and 0.6 to 11.0% with them in the
cache, 0.1 to 1.8 us a launch, the same bytes. At 300 rows the same bound is 1.5 to 16% slower, so the limit stays at 207. **At most 0.15 ms of the first token of such a prompt.** 208 to 299 rows and pieces below 128 rows were not timed and
keep the first build.

## Test

`test_short_pieces_of_a_prompt_bound_their_blocks`: at 128, 200, 207, 208, 300, 612 and 640 rows, which build each piece takes, and the same bytes in every output with and without the bound. `test_declared_calls_are_the_forwards` and the
other tests of the file as before. Run on the joined branch at `3ab9465d114` (dgx2, image r12): the whole file passed, and so did the launch-order check on it. This branch alone was not run.

## Cluster shapes

| Shape | Acts | Measured | Left |
|---|---|---|---|
| All | prompts, or last pieces, of 128 to 207 rows | the kernel alone, once | a boot together with the kernels for the ring; the answers have to stay the same |

## For the integrator

Merge after `exp/2026-12-29-kernels-for-the-ring`, which also changes `mhc.py` (another kernel, `finalize`). The kernel's name stays, so the list in `tests/kernels/deepseek_v41_pdl_sources.py` covers both builds.
