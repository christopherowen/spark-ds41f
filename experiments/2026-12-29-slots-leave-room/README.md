# The slots leave as much memory as others may take without asking

Status: written. Unit tests and the boot are still to run.

Base: `03b3418d993` (`exp/2026-12-29-round-seven`). Branch: `exp/2026-12-29-slots-leave-room`. The one variable: how much memory the last expert slots leave available when they get theirs back.

## The problem

After a long prompt the lent slots come back until 3 GiB are left, on every node and whatever that is for. Other things then take memory without asking the slots. In the boot of round seven
with 5,927 slots (`dgx3`, 29 December, 06:43 to 07:04 UTC, `2026-12-29-memory-round-two`):

| What | GiB |
|---|---:|
| Available after the slots came back | 2.94 to 3.00 |
| PyTorch keeps blocks of prompts below 1,024 tokens, after ten lengths | 0.31 to 0.34 |
| The API server counts the tokens of a text with 1,046,941 tokens (`/tokenize`), for about a second | 0.47 |

The lowest value of the boot was 2.45 GiB, with the count right after a long prompt. In the worst order, the count right after short prompts with scores, it would be about 2.2 by calculation. The
memory guard stops the engine below 2.

## The change

`memory_beside_slots` in `expert_slots/cache.py` adds up what has to stay available, so a change of one part moves the sum by itself:

| Part | MiB | Where it comes from |
|---|---:|---|
| The guard's limit | 2,048 | the profile's `host.memguard_gib`, which the recipe now passes to the engine |
| `SHORT_PROMPTS_KEEP` | 620 | what PyTorch keeps after 25 rising lengths below 1,024 rows (`2026-12-29-cache-back-when-low`) |
| `COUNT_TAKES` | 480 | the count above, 466 measured |
| `MEMORY_MARGIN` | 440 | both processes grow between two long prompts, and pages wait on the CPUs' lists |
| Sum | 3,588 | 3.5 GiB |

The recipe's lines and `get_memory_guard_bytes` are those of `exp/2026-12-29-cache-back-when-low`, word for word, so that both changes join.

No output can change: only how many experts stay in memory.

## Expected, written before the boot (29 December, 07:15 UTC)

- **Lowest available memory** in the worst order: about 2.65 GiB (3.5, less 0.05 for the return itself, 0.33 and 0.47). With 25 lengths of short prompts before it, about 2.4.
- **Slots without a screen:** all 5,927 until the full context. In the boot above 3.56 GiB were available with all of them after a prompt of 41,227 tokens, so only 0.06 GiB is to spare; in the later boot `new-2`, with prompts up to 5,428 tokens, it was 3.78 to 3.92. After
  the full context about 33 fewer, because the engine and the API server have grown by 0.6 GiB.
- **Slots with a connected screen,** which takes about 0.4 GiB: about 22 fewer from the first long prompt on, about 5,905, and about 5,865 after the full context.

**The change is wrong as it is if** the lowest value in the worst order is below 2.6 GiB, or if slots stay without memory on a node without a screen before the full context.

## Tests

`test_the_slots_leave_what_others_take` in `tests/test_prompt_memory.py`: after the slots have come back, the short prompts and the count together leave the guard's limit and the margin; and if one of
the four parts grows by ten slots' memory, ten slots fewer come back.

## Cluster shapes

- **Acts on:** one Spark, with 64 KiB and with 4 KiB pages: only there slots lend memory to prompts (`prefill_memory_slots`).
- **Measured on:** nothing yet.
- **Two Sparks:** the recipe passes the guard's limit too, but nothing there uses it. Three and four Sparks hold all experts: nothing changes.
