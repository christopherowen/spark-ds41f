# The reader takes over all queued reads

- **Base:** `exp/2026-12-29-proven-next`, 3854f40dc72 (candidate-91 r17 with the proven changes)
- **Branch:** `exp/2026-12-29-reader-takes-over-all-reads-for-candidate-91`
- **The one change:** the native expert reader has room for every read that a layer takes over, instead of 64 and 256
- **Origin:** 82992b43ad4 of `exp/2026-12-29-read-ahead-in-attention`, without the read-ahead

## The fault

When a layer needs experts whose reads were queued before as guesses, `submit_pool_reads` takes those reads over: they leave the queue and are read with the layer's own. It kept them in two arrays of a fixed size.

- **64 reads in one call.** From the 65th on, a read left the queue and was saved nowhere. It never ran, no error was raised, and after the wait its slot was reported as ready. The kernels would have computed
  with the expert that was in the slot before.
- **256 slots until the wait is done.** A slot past the 256th stayed marked as taken over for good. A later guess into it would have counted as a read that a layer waits for.

**Nothing served meets it today.** At most 64 guesses are under way at a time over all layers (`MAX_BG_INFLIGHT` in `cache.py`), and one call queues 8, or 12 for the drafter. But the limit in Python and the one in C
know nothing of each other: a larger number in `cache.py` gives wrong answers without a message. The read-ahead during attention asked for 128 and would have.

## The change

Both arrays get their size from what is asked: the reads of the call, and the number of slots, as a slot can be in the list once. A slot that is in it twice is now an error of the call. The cost is one `malloc` and `free`
in a call that waits for the drive.

The reader's other arrays of a fixed size were looked through for the same. A full queue, too many files and too many routes raise an error; more than 128 victims take the path in Python; more than 64 pieces of a first half
are not read early. None drops work without a word.

## Test

`test_a_layer_takes_over_any_number_of_queued_reads` in `test_native_reader_failures.py`, already a release test: the native reader alone, no GPU. One call takes over 100 and 300 queued reads, with much staging and with
little. Every byte of every slot is compared, twice in a row, and nothing may be left pending.

dgx1, 2026-12-29 02:51 to 02:53 UTC, image `spark-ds41f:exp-candidate-91-r12`, no engine (`runs/unit-tests.txt`):

| `test_native_reader_failures.py` | Passed | Failed |
|---|---:|---:|
| with the change | 31 | 0 |
| with the reader from before | 27 | 4, the four cases of the new test |

No engine has run with this change alone. `exp/2026-12-29-common-boot` contains it.

## Cluster shapes

- **Acts on:** one and two Sparks, where experts go through slots. Three and four Sparks hold all experts and never open this reader for them.
- **Measured on:** nothing to measure: no read is asked for, sent or awaited differently below 65 at once.
- **To test on the others:** nothing beyond the unit test, which does not depend on the shape.
