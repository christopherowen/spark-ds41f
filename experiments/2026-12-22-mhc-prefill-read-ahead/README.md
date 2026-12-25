# Read ahead in prefill's mHC projection

**Status: not built, not measured on a GPU.** Contains GPU kernel source that has never been compiled. Base commit: `ae48823b1e3`.

**One variable:** whether each tile of `mhc_project_streams_chunk` also starts moving the rows of the tile three later into L2.

## Why

In the r13w trace this kernel and its finalize take 124 ms of a 1,050 ms prefill chunk. A 512-row launch moves about 63 MB (four residual streams read, four written, four rank parts read) in 290 µs: 217 GB/s. The routed gate/up pass reaches 267 GB/s on the same machine. If the difference is time spent waiting for loads, reading ahead can recover it: at most 54 µs a launch, about 15 ms a chunk, **1.4%**. If it comes from mixing reads with writes, the gain is zero.

## Change

`project_streams_chunk` issues one L2 prefetch for each load it makes, 48 rows ahead at the same columns. About 96 tiles run at once and 40 cover a row tile, so 48 rows is the next wave. It stops at the last row and names only rows and bands the call reads, all of which have arrived when the launch starts. The last tiles of a launch cover the start of the next.

An earlier prefetch in this file slowed decode, because it ran before the launch's dependency wait and competed with an all-reduce. This one runs after the wait, and only in the prefill kernel.

## Risks

- The kernel already uses 248 of 255 registers. The added addresses are constant offsets from existing ones, but check the compiled count and spills first. A spill would cost more than this can gain.
- Outputs cannot change: a prefetch returns no value.

## To measure

`test_read_ahead_changes_no_bits` compares both forms byte for byte on a GPU host; it has not run. Time the 512-row launch alone with a cold L2, and drop the change there if it is not at least 10 µs faster. Then `prefill.json`: the performance image once, this image twice.
