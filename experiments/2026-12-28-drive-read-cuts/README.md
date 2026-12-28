# Where expert reads are cut

**Status: measured, nothing to build.** Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10).

The drive takes at most 128 KiB per command (`max_hw_sectors_kb`). The reader cuts an expert into 1 MiB pieces from its own start,
which lies on a 4 KiB boundary of the file, not on a 128 KiB one. Would cuts on larger boundaries be faster?

`cut.c` reads one, two or three random experts at once with `io_uring` and `O_DIRECT` from the 40 prepared files, W13 of all before W2, and
times each batch until its last byte. The seven ways take turns. One variable: where the cuts lie, and in four of them the piece size.
99.1% of the files' bytes lie on the drive on the same 128 KiB grid as in the file, so a cut in the file is a cut on the drive.

`spark-0016`, 2026-12-28, 868 batches of each kind (`runs/cut-1.txt`):

| Pieces | 1 expert, ms | 2 | 3 |
|---|---:|---:|---:|
| 1 MiB from the expert's start (today) | 1.496 | 2.954 | 4.362 |
| 1 MiB, cut on 128 KiB | -0.2% | +0.1% | +0.2% |
| 1 MiB, cut on 1 MiB | +0.4% | +0.4% | +0.4% |
| 512 KiB, on 512 KiB | +0.8% | +0.9% | +0.8% |
| 256 KiB, on 256 KiB | +1.5% | +1.1% | +1.2% |
| 2 MiB, on 2 MiB | 0.0% | +0.4% | +0.2% |
| 1 MiB, on 1 MiB, each expert in one run | +0.3% | -2.8% | -2.7% |

The boundary does not matter on this drive. Reading each expert in one run is 2.7% faster for the last byte of two or three experts, but
then the W13 halves come later, and a layer starts with those. Not covered: a drive whose interrupts are grouped, and reads beside others.

A first run stopped with an error because the buffer was too small for 256 KiB pieces; it timed nothing.

```bash
gcc -O2 -o cut cut.c && ./cut EXPERT_FILES
```
