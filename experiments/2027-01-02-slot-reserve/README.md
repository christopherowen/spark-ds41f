# What the expert slots leave to others

Base: candidate 92 with image r11j (`fdfe60bce68`). One variable: how much available memory the slots leave when they take theirs back after a
long prompt. Status: the smaller reserve is rejected, since the heaviest load came down to 2.57 GiB for 1% of speed. What stays is that the engine no longer looks for memory that cannot come back.

## Why

With 6,003 slots on one Spark, 50 to 60 of the 563 that lend memory stayed without it after each prompt. Every 16 steps the engine looked for that memory
again, 5 to 10 ms each time, on lists of other CPUs that are too short to give any back. The reserve came from the Python server:

| Kept for | Now | In the rejected arm | Measured |
|---|---:|---:|---|
| counting the tokens of a long text | 480 MiB | 64 | the Rust server takes 8 MiB, 47 for a chat |
| PyTorch's blocks of short prompts | 620 | 300 | 150 to 200 at most in 25 lengths |
| what both processes take for good | 440 | 280 | 170 to 280 in 20 runs without texts as long as the context |

The arm is `overlay/cache.py`. Steps of long prompts and images keep the old limit there. Lists that are too short to give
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

**The late first token right after long prompts is not fixed by it**, as had been hoped. Its cause is another one
(`exp/2027-01-02-late-first-token`).

### What the memory buys

Three arms, the same load: r11j, only the search removed, and the smaller reserve with it. dgx3 and dgx4:

| | r11j (dgx4) | search only (dgx3, dgx4) | smaller reserve (dgx3, dgx4) |
|---|---:|---:|---:|
| 1 x 55 tokens, first token, ms | 782 | 779, 781 | 773, 766 |
| the same, decode, tok/s | 22.59 | 22.53, 22.45 | 22.76, 22.73 |
| 8 x 55 tokens, decode, tok/s | 57.98 | 58.27, 57.77 | 59.25, 58.28 |
| 1 x 1,154 tokens, first token, ms | 6,709 | 6,700, 6,694 | 6,611, 6,634 |
| 8 x 1,187 tokens, first token, ms | 12,560 | 12,558, 12,526 | 12,572, 12,516 |
| looks for memory on other CPUs' lists | 183 | 42, 101 | 5, 16 |
| least memory available, GiB | 3.46 | 3.47, 3.49 | 2.79, 2.77 |

So 50 more experts give about 1%, in both pairs. With the heaviest load on one Spark (`full.sh`, a text of 145,406 tokens, groups, restored prompts, bursts; dgx4) the
least memory available was **2.57 GiB**, under the 2.6 we ask for. The same load with the old reserve, run later on the same node, left 3.05 GiB with r11j and 2.77 with r11l, which returns lent slots sooner
(3.32 and 3.37 were from a shorter load, without the answers and speeds before it). Two Sparks stayed at 2.75 and 3.85 GiB.
1% is not worth that margin, so the reserve stays as it was. Removing the search alone costs no memory and changes no time beyond the spread.

Tests: 50 in `test_prompt_memory.py` and `test_cpu_lists.py`, 43 in `test_expert_pool_prefill_plan.py`, all passed on dgx2. In a first run 11 of the 43 failed because the
container did not allow io_uring.
