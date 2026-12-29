# Take the L2 cache's marks off inside the stream

- **Date:** 2026-12-29
- **Status:** tested, timed and run in an engine on one Spark. It goes in with the read-ahead (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`), which contains it
- **Base commit:** 9c67e1da332 (`exp/2026-12-29-proven-next`: candidate-91 r17 with the proven changes)
- **One variable:** how mHC takes the persisting mark off its scratch lines in the L2 cache at the end of a prompt entry.

## Why

In prompts of 512 rows and more, mHC works in chunks of 512 rows whose scratch (7.4 MB) is marked as persisting in the 24 MiB L2 cache. At its end it called `cudaCtxResetPersistingL2Cache`, so that the next kernels have the
whole cache. That call has a cost its description does not name: **work that any other stream gets after it waits until all kernels queued before it are done.** The CPU itself does not wait.

The call comes when all of a layer's attention is queued. The experts read from the drive during attention then arrive in staging but cannot be copied to their slots until attention is over, 161 ms later in the median, and with
192 MiB of staging the drive stands still (`2026-12-29-late-copies`, with the search and the probe that showed it).

## Change

The last whole chunk's finalize kernel runs under a cache window with the normal property instead of the persisting one. It reads every scratch line once more, and such a read takes the mark off, in the order of the stream and
for these lines only. The call for the whole cache stays in two places: after an error in the middle of an entry, and once at the end of a prompt step, when the old cache limit is put back.

## What the call can hold up, from the code

| Where | When | What waits |
|---|---|---|
| mHC, `tilelang/mhc.py` | each entry with 512 rows and more, twice a layer | copies of experts to their slots (one and two Sparks); copies of saved conversations (all shapes) |
| Experts, `tilelang/moe.py` | after 96-row tiles with the ticket kernel, in a layer whose experts are all in memory: every layer on three and four Sparks, on one and two Sparks only a layer that has nothing to read | copies of saved conversations; on one and two Sparks also what such a layer reads ahead for the next one, until its own experts' kernels are done. Left as it is |
| `model/l2_prefetch.py` | once when a prompt step follows decode steps | the same, behind at most one decode step. Left as it is |

**Decode steps never make the call:** they have fewer than 512 rows, and a captured graph never enters this path. On three and four Sparks the exchange between the nodes waits for the compute stream anyway, at a point
after the call, so it loses nothing.

## Tests

In `test_deepseek_v41_tilelang_mhc.py`, already a release test:

- `test_prefill_entry_leaves_no_line_marked`: follows which lines are marked through every launch, for whole and partial last chunks
- `test_prefill_entry_takes_marks_off_after_an_error`
- `test_entries_below_a_chunk_mark_nothing`: 8 and 511 rows
- `test_prefill_entry_bits_do_not_depend_on_the_cache_window`: equal to the bit with and without the window
- `test_prefill_entry_does_not_hold_up_other_streams`: a copy on another stream is done while kernels queued before the entry still run. It fails with the call

dgx2, 03:15 to 03:20 UTC, image `spark-ds41f:exp-candidate-91-r12` (`runs/unit-tests.txt`): **277 passed, none failed.** With `mhc.py` from before, the last test fails with "the copy waited for the compute stream": the
entry of the engine itself holds the copy up, not only the probe. The other failures there are of tests that follow the new window's names.

## Timings

dgx2, 03:31 UTC, nothing else on the GPU: `time.sh`, output in `runs/timings-dgx2.txt`.

What a copy on another stream waits, with about 196 ms of kernels queued before a 32K entry (96 copies of 1 MiB, three turns within 3 ms):

| Way | First copy done | Last copy done |
|---|---:|---:|
| reset of the whole cache, as before | 198 ms | 200 ms |
| marks taken off in the stream | 0.4 ms | 1.9 ms |
| no cache window | 0.4 ms | 1.9 ms |

The entry itself, ms for 20 entries, alone and each followed by a product with 10 MB of weights (median of 12, in turn):

| Rows | Reset | In the stream | No window | Reset, product | In the stream, product | No window, product |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 325.3 | 326.2 | 386.1 | 398.4 | 398.6 | 463.0 |
| 8,192 | 83.0 | 82.9 | 97.1 | 103.8 | 103.3 | 118.8 |
| 4,000 | 40.9 | 41.0 | 47.7 | 51.1 | 51.1 | 57.8 |
| 2,048 | 21.4 | 21.3 | 24.4 | 27.5 | 26.7 | 30.0 |
| 1,000 | 10.9 | 11.6 | 11.8 | 14.2 | 14.3 | 14.4 |
| 512 | 6.1 | 6.0 | 6.2 | 8.6 | 7.7 | 7.9 |

The cache window keeps its gain of 14 to 16% from 4,000 rows. The one slower case is 1,000 rows without a product: 0.03 ms an entry, because its only whole chunk is also its last and the 488 rows after it find no marks.
With a product after it, as in a layer, the difference is 0.004 ms.

`l2_demote.cu` (`2026-12-29-late-copies`) shows why the change has this form: lines stay marked when they are read without a window (0.518 against 0.423 ms for 20 MiB) or when other memory is read, and lose the mark when they
are read under a window with the normal property (0.423 ms), as after a reset of the whole cache (0.422 ms).

## Cluster shapes

- **Acts on:** the code runs on every shape in prompts of 512 rows a rank and more. A gain is possible only where copies are issued during attention: one and two Sparks, whose experts are read from the drive.
- **Measured on:** one Spark: kernels (above), and one engine with switches (dgx4, 2026-12-29, `runs/one-engine` of `2026-12-29-read-ahead-in-attention` on its branch), each variant twice, all answers the same. Alone it changes no first token: 13.7 against 13.8 s at 30,200
  tokens, 44.6 and 44.6 at 138,600. With the next layer's experts read during attention, the drive brings 40 to 42 GB in a full chunk's attention instead of 3.7, and the first token comes after 11.3 instead of 13.2 s and 39.7 instead of 43.2.
- **To test on the others:** two Sparks: the time to the first token of a 128K prompt. Three and four: that nothing got slower, the scratch's marks go one chunk earlier than before.
