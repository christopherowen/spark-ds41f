# What the expert slots leave to others

Base: candidate 92 with image r11j (`fdfe60bce68`). One variable: how much available memory the slots leave when they take theirs back after a
long prompt. Status: does what it should on one Spark; the heaviest load and two Sparks still to run.

## Why

With 6,003 slots on one Spark, 50 to 60 of the 563 that lend memory stayed without it after each prompt. Every 16 steps the engine looked for that memory
again, 5 to 10 ms each time, on lists of other CPUs that are too short to give any back. The reserve came from the Python server:

| Kept for | Before | Now | Measured |
|---|---:|---:|---|
| counting the tokens of a long text | 480 MiB | 64 | the Rust server takes 8 MiB, 47 for a chat |
| PyTorch's blocks of short prompts | 620 | 300 | 150 to 200 at most in 25 lengths |
| what both processes take for good | 440 | 280 | 170 to 280 in 20 runs without texts as long as the context |

Steps of long prompts and images keep the old limit (`LONG_STEP_MARGIN`): two Sparks came down to 2.69 GiB with it. And lists that are too short to give
memory back no longer count as memory that could come (`long_list_bytes`).

## One Spark, 2 January, dgx4

The same load (`speed-same.py`, `after.py`), r11j before and with the change:

| | r11j | with the change |
|---|---:|---:|
| slots without memory right after a prompt | 54 on average | 2 to 6 |
| looks for memory on other CPUs' lists | 183 | 16 |
| 1 x 1,154 tokens, first token | 6,709 ms | 6,634 |
| 1 x 55 tokens, first token and decode | 782 ms, 22.59 tok/s | 766, 22.73 |
| 8 x 55 tokens, decode | 57.98 tok/s | 58.28 |
| 8 x 1,187 tokens, first token | 12,560 ms | 12,516 |
| a short prompt right after long ones | 571 ms | 582 |
| the same 3 s later | 396 ms | 373 |
| least memory available | 3.46 GiB | 2.77 |

One run each, so differences of 1% say little. **The late first token right after long prompts is not fixed by it**, as had been hoped. 2.77 GiB is above the 2.6 we ask for,
but the heaviest load (`full.sh`) is still to run.

Tests: 51 in `test_prompt_memory.py` and `test_cpu_lists.py`, 43 in `test_expert_pool_prefill_plan.py`, all passed on dgx2. In a first run 11 of the 43 failed because the
container did not allow io_uring.
