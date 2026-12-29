# The slots leave as much memory as others may take without asking

Status: passed on freshly rebooted screen-connected `dgx1` in `new-3` (29 December, 08:50 to 09:09 UTC, `r20` merged with `exp/2026-12-29-one-spark-memory`): **`>= 3.02 GiB` available at every moment across all 62 requests** (limit `2.60 GiB`), including `count-rising` (**`3.15 GiB`** vs `2.31` in `new-2`), `count-worst` (**`3.15 / 3.14 GiB`** vs `2.73`), `count-after` (**`3.18 / 3.20 GiB`**), and `count-lengths` (**`3.20 / 3.21 GiB`**), with `21/21` exact SHA parity against `new-2` and `6/6` recorded `mid` answers equal.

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

### During the start, the slots take nothing back

The first boot on `dgx1`, whose screen is connected, did not come up (29 December, 07:45:18 to 07:47:52 UTC, commit `8f35944eaf3`, `results/dgx1/new-1`):

| Time | What | Available, GiB |
|---|---|---:|
| 07:46:39 | lowest while 391 kernels were compiled, four to five processes | 7.80 |
| 07:47:41 | the warm-up has begun, 5,364 slots have memory | 11.09 |
| 07:47:42 | the warm-up's fourth small step gives all 5,927 slots their memory | 3.83 |
| 07:47:44 | the rest of the warm-up | 3.38 |
| 07:47:45 | the host's copies of the GPU programs have moved to a file | 4.30 |
| 07:47:49 | the graphs are captured | 3.45 |
| 07:47:51 | the engine and the API server get ready | 2.96 |

During a start the guard's limit is `host.startup_memguard_gib`, 3 GiB, not 2. So it ended the start, 39 MiB below. The pool took the memory back in the middle of the start, before the rest of the
start had taken its own. Without a screen the same start kept 3.79 GiB (`dgx3`). With the 3 GiB of before it would have ended the same way.

The pool now knows its start: `starting` is true from `finalize_allocation` until `resume_first_fill`, which the worker calls when "the start's own steps are over". Until then the last slots stay without
memory; they get it in the fourth small step after it, which takes 0.25 s once per start.

A first form of this repair (`6eddce88119`) asked whether the step's requests were registered. That is true for the warm-up's mixed steps as well, which bring requests of their own, so nothing changed: boot
`new-2` came up with 3.43 GiB at the lowest. Its unit test had made the same assumption. `3e539f9470c` has the form above.

### After the start, the line counts for what the first requests take for good

In boot `new-2` the slots had all their memory with 3.5 GiB available when the server was ready. Ten short prompts and a count later it was 2.31, before any long prompt. What took it, from the sizes
of the processes and the engine's GPU memory (`memory-count.txt`, `memory-rising.txt`):

| What | MiB | For good |
|---|---:|---|
| The API server keeps this of its first long count, which `COUNT_TAKES` contains already | 260 | yes |
| The engine's own memory grows with the first prompts | 110 | yes |
| The driver loads the programs of these prompts: the engine's GPU memory grew by 612, PyTorch's by 319 | 293 | yes |
| PyTorch keeps blocks of short prompts, `SHORT_PROMPTS_KEEP` | 319 | until the next long prompt |
| The count itself, on top of what the server keeps | 230 | for a second |

The second and the third were in no part of the sum. `PROCESSES_GROW`, 440 MiB, is for them: the pool notes the size of both processes when the start is over, and leaves in addition whatever is missing
until they have grown by this much. The driver's part shows in no process, but it comes with the engine's. With a screen that is up to 28 slots less until then.

## Expected, written before the boot (29 December, 07:15 UTC)

- **Lowest available memory** in the worst order: about 2.65 GiB (3.5, less 0.05 for the return itself, 0.33 and 0.47). With 25 lengths of short prompts before it, about 2.4.
- **Slots without a screen:** all 5,927 until the full context. In the boot above 3.56 GiB were available with all of them after a prompt of 41,227 tokens, so only 0.06 GiB is to spare; in the later boot `new-2`, with prompts up to 5,428 tokens, it was 3.78 to 3.92. After
  the full context about 33 fewer, because the engine and the API server have grown by 0.6 GiB.
- **Slots with a connected screen,** which takes about 0.4 GiB: about 22 fewer from the first long prompt on, about 5,905, and about 5,865 after the full context.

**The change is wrong as it is if** the lowest value in the worst order is below 2.6 GiB, or if slots stay without memory on a node without a screen before the full context.

## Results on `dgx1`, with a connected screen (29 December, 07:55 to 08:05 UTC)

Boot `new-2`, commit `6eddce88119`: the line, with the slots still back in the middle of the start. In the worst order (`worst.py`):

| Part | Lowest available, GiB | Slots with memory |
|---|---:|---:|
| Start (its limit is 3) | 3.43 | 5,927 |
| Two counts right after the start | 2.99 | 5,927 |
| Ten short prompts with scores | 2.49 | 5,927 |
| Count after them | **2.31** | 5,927 |
| Prompt of 41,227 tokens | 2.33, 3.43 at its end | 5,887 after it |
| 1,046,941 tokens | 3.12 | 5,856 after it |
| Six short prompts | 3.04 | 5,856 |
| **Count after them** | **2.73** | 5,856 |
| 366, 1,023 and 1,360 tokens | 2.82 | 5,856 |

- After long prompts the line does what it was calculated for: 2.65 GiB was expected in the worst order, 2.73 measured. 40 slots stayed without memory after the first long prompt (22 expected) and 71 after the full
  context (62 expected).
- The rest of the order (prompts up to 138,000 tokens, then 25 rising lengths) did not run: the node was needed for the candidate, and the engine was stopped at 08:05.
- All 21 answers and prompt scores are the same as in the boots before on `dgx3`.
- Unit tests of `6eddce88119`: 525 passed. Two starts compiled all kernels with a screen connected: 7.8 GiB at the lowest while compiling, with four to five processes at 1 GiB each.

### Boot `new-3`, joined `one-spark-memory` on `dgx1` after cool reboot (29 December, 08:50 to 09:09 UTC)

Ran `HANDOFF.md` Run 1 (`ac1e961705e` / `9beb651e1f9`, node `up since 2026-12-29 09:47:59 CET`, `1` screen connected):

| Part | `new-2` (`6eddce88119`), GiB | `new-3` (`one-spark-memory`), GiB | Slots with memory after |
|---|---:|---:|---:|
| Start (limit `3.0`) | 3.43 (5,927 slots) | **3.36** (`3.38` with lists; **11.44** at ready) | 5,364 (tail held back) |
| Two counts right after the start (`count-first`) | 2.99 | **10.94 / 10.85** | 5,364 |
| Ten short prompts with scores (`rising`) | 2.49 | **3.03** (`5,364 -> 5,927` at 4th step, `231 ms`) | 5,927 |
| **Count after them (`count-rising`)** | **2.31** | **3.15** (`3.32` with lists) | 5,927 |
| Prompt of 41,227 tokens (`41K-first`) | 2.33, 3.43 end | **3.02**, 3.43 end | 5,921 |
| 1,046,941 tokens (`full`) | 3.12 | **3.02**, 3.45 end | 5,890 |
| Six short prompts with scores (`scores`) | 3.04 | **3.04** | 5,890 |
| **Count after them (`count-worst`)** | **2.73** | **3.15 / 3.14** (`3.34` with lists) | 5,890 |
| `mid` & `edge` (`366..4,050` tokens, `1,360+` borrowing `900 MiB`) | 2.82 (partial) | **3.12–3.48** | 5,886–5,889 |
| `138,574` and `41,227` tokens (`138K`, `41K-after`) | — | **3.43**, **3.32** | 5,888, **5,887** |
| **Count after them (`count-after`)** | — | **3.18 / 3.20** (`3.35` with lists) | 5,887 |
| 25 rising lengths `330..1,002` with scores (`lengths`) | — | **3.06–3.19**, 3.29–3.46 end | 5,887 |
| **Count after them (`count-lengths`)** | — | **3.20 / 3.21** (`3.36` with lists) | 5,887 |

- **Answers:** `21 / 21` SHAs identical to `results/dgx1/new-2/worst.json`, and `6 / 6` recorded `mid` answers identical.
- **Process sizes (`RssAnon`, MiB, `(API server, EngineCore)`):** `(1030, 2218)` before `count`, `(1291, 2218)` after `count`, `(1294, 2327)` after `rising`, `(1298, 2339)` after `41K-first`, `(1369, 2817)` after `full`, `(1393, 2814)` after `worst`, `(1397, 2821)` after `after`, `(1398, 2832)` after `lengths`.
- **PyTorch cache returns (`_give_cache_back`):** `40` returns across the 41 short prompt-with-scores steps (at most one per prompt step), freeing `90–386 MiB` (median `318 MiB`) in `2.1–21.3 ms` (median `2.7 ms`).
- **Unit tests:** `26/26` `test_prompt_memory.py`, `51/51` `compile-and-scores`, and `451/451` across all 18 expert/MoE test files (`18/18` in `test_expert_pool_prefill_plan.py` once its `defer_allocation=True` and mocked `_processes_grow_to` fixture parameters were updated).

## Tests

`test_the_slots_leave_what_others_take` in `tests/test_prompt_memory.py`: after the slots have come back, the short prompts and the count together leave the guard's limit and the margin; and if one of
the four parts grows by ten slots' memory, ten slots fewer come back. `test_the_last_slots_get_no_memory_during_the_start` and `test_the_slots_count_for_growth_until_it_has_happened` hold the two
repairs, and `test_expert_first_fill.py` checks both ends of the start on a real pool.

## Cluster shapes

- **Acts on:** one Spark, with 64 KiB and with 4 KiB pages: only there slots lend memory to prompts (`prefill_memory_slots`).
- **Measured on:** one Spark with 64 KiB pages and a connected screen (above). `tp1-4k` has not run it.
- **Two Sparks:** the recipe passes the guard's limit too, but nothing there uses it. Three and four Sparks hold all experts: nothing changes.
