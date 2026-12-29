# The slot count when the memory of lent slots cannot move

**Question.** On one Spark the last 526 expert slots have memory only between long prompts (`expert_offload.prefill_memory_slots`). Before a long
prompt `_release_memory` unmaps them and maps the end of the prompt buffers. What does the pool say about its slots if the second step fails?

**Answer.** It said that all slots still had memory: `mapped_slots` was set after both steps. In candidate-91 since `ce02c24c12e` (26 December).
The count is now set before the memory goes, and is right at every moment.

**Effect today: none on answers or speed.** The error ends the engine (from reading the code of vLLM's step loop), and the slots are emptied before
their memory goes, so no kernel could read one. It matters for code that goes on after such an error, as the branch
`exp/2026-12-29-memory-of-middle-prompts` does.

One variable: the place of one assignment in `expert_slots/cache.py`. Base: `8090b70965a`, then candidate-91 r15 (`ae5f6e51511`) merged in.

## Test

`test_the_thread_gets_its_cpus_back_even_if_a_move_fails` lets the prompt buffers fail with "no memory" and now also asks for the count.

| Commit | Image | Node | Result |
|---|---|---|---|
| `8090b70965a` with the new test | candidate-91 r12 | dgx4 | the new assertion fails |
| `b76f61c2829` | candidate-91 r12 | dgx4 | `test_prompt_memory.py`: 11 passed |
| on r15 | | | to run |

No engine has been started with this change yet.

## Cluster shapes

- **Acts on:** shapes that lend slot memory to long prompts, which is one Spark today.
- **Measured on:** unit tests on one Spark, no engine start.
- **To test on two, three and four:** nothing while `prefill_memory_slots` is 0 there. A shape that sets it needs only the test above.
