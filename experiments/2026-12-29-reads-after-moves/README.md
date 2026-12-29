# A newly read expert waits for the move that fills its slot

Base: `ae5f6e51511` (candidate-91 r15); fix `16c1ccecd16`; candidate-91 r16 (`3e4970b73d0`) is merged. One variable: the order of two GPU streams in
`GlobalExpertSlotPool._empty_slots`. Runs on dgx2, 29 December 2026, 01:33 to 01:53 UTC, image `spark-ds41f:exp-candidate-91-r12`, beside other
containers.

## What happened

With `prefill_scratch_in_slots`, a prompt step of 1,024 rows or more borrows its scratch from the last expert slots. The valuable experts there first
move to other slots. Two mistakes met:

1. The moves are copies in the GPU's main stream. What the drive reads is copied by a second stream, and nothing ordered the two. If a new expert got
   a slot that a move was still to fill, the new expert could land first, and the late move then overwrote it. The slot kept the wrong expert until it
   was given away again, and every row routed to it was computed with the wrong weights.
2. Empty slots were moved as well, onto other empty slots. Those left the list of free slots and were the first to be given out, so the first mistake
   hit them most easily.

Both are in the candidate since `bae5b789e48` of 26 December 2026.

It was found by `test_a_planned_prompt_reads_less_and_computes_the_same` on `790c42b84ae`, a merge for tests only. There the prompt borrows scratch
right after the slots came back empty; the same test in the candidate has no such step and passed.

## Runs

`plan_watch.py` names the wrong experts and what happened to their slots. On `790c42b84ae` with work left on the GPU (`DELAY=60`), layer 0 of step 73:
14 of 1,024 rows wrong; experts 13 and 24 wrong, in slots 170 and 172, both given out in that step, both still wrong when computed again. The list also
names experts without a slot, which says nothing. An earlier version of the script saw the same 14 rows wrong in two runs, one of them beside a load.

`tests/kernels/moe/test_expert_pool_moves.py` leaves work on the GPU, borrows scratch, and reads experts, in one case into slots that moves are to fill.

| Code | Runs | Result |
| --- | --- | --- |
| r15 with the new test (`3f7272021c1`) | each case 2 alone and 2 beside a load, in 5 runs | both fail, 4 of 4: the four experts just read are wrong; empty slots left the free list |
| with the fix (`16c1ccecd16`) | 2, with all of `test_expert_pool_prefill_plan.py` | all pass |

One more run of r15 with the test was stopped after 4.5 minutes in its first turn (01:44:27 to 01:49:05 UTC), with a CPU core busy and no output. The
run with the fix had started in the same second and used the same kernel cache. It did not come back in the 5 runs above; its cause is not known.

```
once.sh NAME COMMIT SECONDS tests/kernels/moe/test_expert_pool_moves.py
beside.sh NAME COMMIT TURNS load|quiet tests/kernels/moe/test_expert_pool_moves.py
EXTRA="-e DELAY=60" beside.sh NAME 790c42b84ae 1 quiet -p plan_watch "tests/kernels/moe/test_expert_pool_prefill_plan.py::test_a_planned_prompt_reads_less_and_computes_the_same[device-True]"
```

## Change

- After the moves the main stream records an event, and the copy stream waits for it on the GPU. The CPU waits for nothing.
- Only slots that hold an expert are moved. Empty slots stay in the free list.

No speed was measured. By reading, the wait delays copies only in a step that moves experts, and fewer slots are copied than before.

## Not known

How often this happened in service, and whether any wrong answer seen before came from it.

## Cluster shapes

- Acts on: one Spark, the only shape of candidate-91 with `prefill_scratch_in_slots`.
- Measured on: unit tests on one GPU. No engine has run it yet.
- To test on the others: nothing now. Two Sparks need it as soon as their profile borrows scratch from the slots.
