# A save that meets a faulted request's block takes no drive slots for the rest

**Question.** When a request stops on a numerical fault while one of its blocks is being saved to or read from the drive, the block stays in the slot
table, poisoned, until that transfer ends. What happens to another request that offers the same block in the meantime?

**Answer.** `prepare_store` puts off the block and everything after it in its KV group (`keys_to_retry`), which is right. But it had already taken
slots for all new blocks of the group, and never gave them back. They were lost until `reset_cache()` or a restart, and on a full drive good blocks
were evicted for them. Now a group takes no slots for the blocks behind a poisoned one.

One variable: which blocks `SparkNVMeOffloadingManager.prepare_store` takes slots for. Base: `180101ae` (candidate-92 r7). The files changed here are the same at `f262e810`, which this branch starts from.

**Effect on speed: none expected.** Without a fault, the plans are the same as before (below). The leak has not been seen in service: it was found by
reading, and needs a fault, a transfer under way and a second request with the same block at once.

## Ways into the leak

Read in the code, and both simulated:

- The connector offers a long prompt's blocks. How often vLLM offers the blocks of `keys_to_retry` again was not checked. Each offer lost slots.
- `EndsOnDrive.store` offers the whole blocks of a short prompt when its request ends. It gives up a partial plan by releasing `keys_to_store`, which
  does not include the lost slots.

No other way out of `prepare_store` was found that loses slots. When the drive has too few slots, the group has used all it got. Between taking slots
and filling them, the code only updates tables and queues a write, and nothing there is expected to raise.

## Runs

### Simulated, 31 December 2026

The real `manager.py`, `slot_table.py` and `ends.py` on x86 with Python 3.10, with stand-ins for vLLM's base types. No vLLM, torch, drive or GPU. One
run. The script is not part of this change. "Give back" is an earlier version of the fix, which freed the unused slots at the end of `prepare_store`.

A drive of 1,000 slots, 64 new blocks behind one poisoned block, slots lost / good blocks evicted:

| Ready blocks | Times offered | Before | Give back | This change |
|---|---|---|---|---|
| 900 | 1 | 64 / 0 | 0 / 0 | 0 / 0 |
| 900 | 5 | 320 / 221 | 0 / 0 | 0 / 0 |
| 900 | 20 | 999 / 900 | 0 / 0 | 0 / 0 |
| 999 (full) | 1 | 64 / 64 | 0 / 64 | 0 / 0 |
| 999 (full) | 5 | 320 / 320 | 0 / 64 | 0 / 0 |
| 999 (full) | 20 | 999 / 999 | 0 / 64 | 0 / 0 |

`EndsOnDrive.store`, three short requests with seven new blocks behind the poisoned one: 21 slots lost before, 0 with either fix.

Random stores, loads, failed transfers and request ends, 300 seeds of 400 operations. Faults are far more frequent than in service:

| Slots | Faults | Seeds that lost slots: before | Give back | This change | Before against this change |
|---|---|---|---|---|---|
| 60 | no | 0 | 0 | 0 | every plan equal, slot numbers and evictions included |
| 1,000 | no | 0 | 0 | 0 | every plan equal, slot numbers and evictions included |
| 60 | yes | 247 (57 slots at most) | 0 | 0 | differ, as they should |
| 1,000 | yes | 166 (123 slots at most) | 0 | 0 | the same blocks stored and put off |

After every operation no slot was free twice, and none was both free and in use.

### In the candidate-92 r7 image

| Code | Test | Result |
|---|---|---|
| base | an earlier version of the new test | fails |
| give back | an earlier version of the new test | passes |
| base | `test_kv_offload_poisoned_slots.py` | both cases fail at `assert not plan.evicted_keys` |
| this change | `test_kv_offload_poisoned_slots.py` | both cases pass |
| this change | `test_ends_on_drive.py`, `test_sink_draft_zero.py`, `test_kv_offload_replay_alignment.py`, `test_kv_offload_prefill_segments.py` | all pass (126 with the new test) |
| base | the same four files | all pass (124) |

One run each, on one Spark, with the changed files mounted over the image's. Output: `results/image-tests.txt`.

```
python3 -m pytest -q -rfs -p no:cacheprovider tests/v1/core/test_kv_offload_poisoned_slots.py tests/v1/core/test_ends_on_drive.py \
    tests/v1/core/test_sink_draft_zero.py tests/v1/core/test_kv_offload_replay_alignment.py tests/v1/core/test_kv_offload_prefill_segments.py
```

### The repository's own tests

`python3 -B -m unittest discover -s tests -p 'test_*.py'` on Linux, once at `f262e810` and once with this change: 1,400 tests each, 2 skipped, and the
same two do not pass in either: `test_bench.ReferenceShapeTest.test_suite_prefill_includes_262144_under_256k_and_skips_larger` and
`test_verdict_statistics.TableEndToEndTest.test_reference_repeat_arm_is_averaged`. `git diff --check` is clean.

### On four Sparks

`tp4-ring`, candidate-92 r7 with this change's `manager.py` mounted over the image's, stock kernel with 4 KiB pages, no memory saver. One start each. This
only checks that the engine runs and nothing got slower; no request faulted.

| | Base | This change |
|---|---|---|
| Another question about a known text of 8,000 tokens, answer against a cold one | 24 of 24 the same | 24 of 24 the same |
| Prose, 1 / 16 streams, tok/s | 105 / 281 | 105 / 281 |
| New code, 1 / 16 streams | 139 / 431 | 140 / 432 |
| Tool-call edits, 1 / 16 streams | 150 / 432 | 150 / 434 |

Temperature 0, one round of 20 s each, with a client of our own, not the suites.

## Not tested

- A real fault on a running engine.
- A small side effect, from reading: if a group offers nothing new before the poisoned block, the request's last block in that group is no longer
  marked as recently used by that offer.

## Cluster shapes

- **Acts on:** every shape that saves KV blocks to the drive. The code runs in the scheduler only.
- **Measured on:** `tp4-ring`, one start with this change.
- **To test on the others:** the unit tests cover them.
