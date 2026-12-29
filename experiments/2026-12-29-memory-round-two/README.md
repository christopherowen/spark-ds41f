# Memory for 58 more expert slots, and shorter first starts

Status: three boots on one Spark. 58 more slots are 0.6 to 2.3% faster with the recorded answers, but the lowest available memory was 2.45 GiB and the limit is 2.6. So round seven waits for
`exp/2026-12-29-slots-leave-room`, which leaves more memory beside the slots. One boot of the old arm is missing for the rule of two and two.

Base: `84301477269` (`exp/2026-12-29-proven-next`: candidate-91 r18 with the shared window blocks, the settings buffers, the reader's repair and the prompt gaps). This branch joins four
changes for one visit to a node; each has its own branch and record.

| Change | Branch | What it should give on one Spark |
|---|---|---|
| Steps of 1,024 to 4,095 rows borrow 900 MiB from the last slots, and as many slots as fit come back after a long prompt | `exp/2026-12-29-memory-of-middle-prompts`, on this base as `exp/2026-12-29-middle-prompts-on-proven` | about 0.8 GiB more at the tightest point while serving, calculated |
| 1 GiB instead of 1.5 for each compile process of a start | `exp/2026-12-29-compile-process-memory` | about a minute less for a first start, calculated |
| Prompt scores in pieces of 256 rows | `exp/2026-12-29-prompt-scores-in-pieces` | up to 0.77 GiB that three prompts with scores used to keep, measured |
| Memory on the lists of other CPUs comes back when it gives more of the lent slots their memory | `exp/2026-12-29-slots-back-with-all-lists` | after long prompts the lent slots came back up to 107 s late, measured |

The first and the last change the same function, `_take_memory_back`. Joined (`exp/2026-12-29-lent-slots-come-back-soon`): as many slots as fit come back, and before that the other CPUs' lists, if they
make room for more of them. While some are missing, a look every 16 small steps does the same if at least 8 more would fit. Two tests show it, one from each side.

The third change is here because the 58 slots need it. With 5,869 slots three prompts with the scores of their tokens left 2.91 GiB available, and short prompts after those and a full context
2.47 (`2026-12-29-window-blocks-and-freed-memory`). They have fewer than 1,024 rows, so they borrow nothing. 58 slots more, 0.87 GiB, would leave about 2.0, and at 2 GiB the memory guard stops the engine.
**So the 58 slots must not come without the scores in pieces.**

The first change is there for more slots: what such a step borrows need not lie free. So `new` has 58 slots more, 5,927 instead of 5,869 (`tp1-more.json`), and the memory left free at the
tightest point should stay about the same.

## Expected, written before the first boot (29 December, 03:34 UTC)

- **Decode:** 0.5 to 1.5% more with one and with four requests. 141 more slots gave 1.2 to 4.3% (`2026-12-28-one-spark-gains`); 58 are 41% of that. One pair of boots cannot show it: two
  boots of the same build have differed by up to 1%. Two pairs can only if all four boots fall in line.
- **Answers:** all equal to the recorded ones.
- **Lowest available memory while serving:** with prompts of 1,024 to 4,095 tokens within 0.2 GiB of `old`, because such a step borrows about what the 58 slots took. With shorter prompts and
  while decoding 0.9 GiB less than `old`, about 3.2 GiB. After the three prompts with scores 2.7 GiB or more; below 2.6 the 58 slots are too many. Not tested here: a full context after those, the
  2.47 GiB case, which takes 7 minutes more.
- **First start:** about a minute less of six, as `2026-12-29-compile-process-memory` calculates. A first start here has nothing at all in its cache. The common boot's first start took 113 s
  with 4 processes and compiled 633 kernels in 57 s; 378 kernels in 35 s is about ten times the speed of the earlier starts with an empty cache, so its compiled binaries must have been in the cache.
- **Where it can hurt:** a prompt of 1,024 to 4,095 tokens that comes while an answer runs. The last 59 slots then lose their memory, the GPU stops when it goes and when it comes back (about
  30 ms together, calculated), and the running answer reads again what it misses. `while_answering.py` measures it: four such prompts beside one answer of 700 tokens, twice, then the answer alone.

**The memory is missed, and the change is wrong as it is, if** on both `new` boots the answer with prompts beside it is slower than on both `old` boots by more than the answer alone is faster,
or if its longest gap grows by more than 0.1 s, or if the first token of those prompts comes more than 2% later. Then the slots should lend only when no answer runs, or keep the memory longer
when prompts follow one another.

**The lent slots after a long prompt.** The second start of each arm also runs the recorded prompt of 41,400 tokens. `moves.py` writes to the log how many slots lose and get their memory, and when. With the
joined rule the slots that fit must be back after four small steps, and the rest within 16 steps of the memory being there. In the common boot all 563 stayed away for up to 107 s.

## The visit

`visit.sh` boots `new-1 old-2 new-2 old-3`, as many as fit before its end; a stop after the second still leaves one pair. This order is from 06:17 UTC, before the first boot: the lowest memory with
5,927 slots is what decides, the speed comes second.

- `new-1` is a first start with an empty kernel cache. It runs the recorded prose and code prompts with one and four requests, then all other recorded prompts (400 to 4,050 tokens, 41,400 and 138,000), then `lengths.py` of
  `2026-12-29-window-blocks-and-freed-memory` (eight rising lengths and three prompts with scores).
- `old-2` and `old-3` run the prose and code prompts and `while_answering.py`; `new-2` runs everything.
- What `old` leaves with these prompts was measured in the common boot (`2026-12-29-window-blocks-and-freed-memory`): 3.44 GiB with ordinary prompts, 2.91 after those with scores, 2.47 after a full context, which this visit does not run.

**The code of the boots on dgx3** (decided at 06:19 UTC, before the first one): `new` is round seven (`exp/2026-12-29-round-seven`), `old` is what it stands on, rounds four to six (`8705c124767`), instead of
round two on `84301477269`. So the lowest memory after prompts with scores is that of the code that would go out. Both arms then have the scores in pieces, and `old` may leave more than the 2.91 GiB
above. Both start with the kernels that rounds four to six have compiled on that node, so none of these is a first start:

    SEED=~/projects/spark-ds41f/cache/spark-ds41f/jit/tilelang bash visit.sh HOLDER 0728

## Results

**Unit tests** (dgx4, 29 December, 04:28 to 04:42 UTC, r12 image; engine code of `d2704b101b8`):

| Tests | Result |
|---|---|
| Experts' list (17 files) | 438 passed, 2 failed: `test_a_planned_prompt_reads_less_and_computes_the_same` used a fixture under a name that the base has changed. Repaired in `8bc728a4808`; the file then passed, 16 of 16 |
| `test_prompt_memory.py`, beside six other containers | 16 passed, 4 not checked: the others moved the node's memory by 0.8 to 1.9 GiB meanwhile |
| `test_prompt_memory.py`, alone on the empty node | 20 passed |
| compile processes, CPU lists, prompt scores | 17, 8 and 18 passed |

**First start of the base with nothing in the kernel cache** (`84301477269`, 5,869 slots, dgx4, one start, `boot.sh old-1` with `START_ONLY=10`):

| | |
|---|---|
| Container started to "startup complete" | 423 s (04:42:07 to 04:49:10 UTC) |
| Compiling | two rounds: 378 kernels in 223 s, 247 in 121 s; 5, then 4 processes in each |
| Lowest available memory | 4.54 GiB at the very end; 4.89 with the CPUs' lists. The guard stops a start below 3 |
| Lowest while compiling | 10.1 GiB, with 2.1 more on the lists |
| Lowest while serving | 4.51 GiB with one request, 3.80 with copying requests that another run sent for four minutes |
| Then, one request at a time | prose 19.2 to 22.5, code 23.8 and 24.3 tokens a second in the last four; no error |
| Files | `results/first-start-dgx4/` |

**Unit tests of round seven** (`03b3418d993`, dgx1, 29 December, 06:55 to 06:58 UTC): 512 passed: prompt memory 20, compile processes and scores 44, the experts' list 448. Host tests on
another machine: 1,392 passed, 2 skipped.

**The boots on dgx3** (29 December, 06:42 to 07:27 UTC, no screen; `results/dgx3/`). `old` is `8705c124767` with 5,869 slots, `new` is `03b3418d993` with 5,927.

| Boot | Ran | Notes |
|---|---|---|
| `new-1` | recorded prose and code; then round four's order: rising prompts with scores, 41,227 tokens, the full context, scores, 366 to 4,050 tokens, 138,574, 41,227, the count | started in 112 s with kernels to compile |
| `old-2-refused` | nothing | mine: I had put files into the node's checkout, and the start refuses a checkout with uncommitted files. Repeated as `old-2` |
| `old-2` | recorded prose and code; prompts beside a running answer | |
| `new-2` | the same | the end of the visit cut the second half of the prompts beside an answer |

Tokens per second and first token, averages of each group:

| | `old-2`, 5,869 | `new-1`, 5,927 | `new-2`, 5,927 |
|---|---:|---:|---:|
| Prose, one request | 20.42, 1.45 s | 20.55, 1.43 s | 20.55, 1.43 s |
| Code, one request | 25.07, 1.31 s | 25.27, 1.29 s | 25.27, 1.29 s |
| Prose, four requests | 32.38, 2.76 s | 32.78, 2.74 s | 32.69, 2.74 s |
| Code, four requests | 35.07, 2.79 s | 35.56, 2.77 s | 35.88, 2.78 s |

- **Decode:** 0.6 and 0.8% more with one request, 1.0 to 2.3% with four. The two `new` boots differ by at most 0.9%, and every single request of the group with one request is faster than in `old-2`.
- **Answers:** 36 of 36 as recorded in all three boots. In `new-1` also the 28 requests of round four's order have the same answers and scores as in round four's boot.
- **Prompts of 1,807 to 5,428 tokens beside an answer of 700 tokens:** first token 8.62 to 11.59 s against 8.65 to 11.65; one of the seven that ran in both came later, by 0.11 s. The answer beside
  them: 10.31 against 10.24 tokens per second in the first round; the second round of `new-2` was cut. Lending costs 14 ms, taking back 31 to 33 ms for 53 slots.
- **The rule for "the change is wrong as it is" is not met** on what ran.

Lowest available memory in `new-1`, beside round four's boot with 5,869 slots (dgx4), in GiB:

| | 5,869 (dgx4) | 5,927 (dgx3) |
|---|---:|---:|
| Prompts with scores before the full context | 4.09 | 3.25 |
| 41,227 tokens | 3.92 | 3.06 |
| Full context | 3.77 | 2.94 |
| Prompts with scores after it | 3.48 | 2.64 |
| 366 and 1,023 tokens | 3.48 | 2.63 |
| 1,360 to 4,050 tokens | 2.95 | 2.92 |
| 138,574 tokens | 2.73 | 2.92 |
| 41,227 tokens again | 3.58 | 2.81 |
| The server counts the tokens of the full text | about 3.3 | **2.45** |

- **Steps of 1,024 rows and more** are no longer the tight place: they borrow. Shorter prompts and the count are.
- **The count right after the prompts with scores** did not run in this order. By calculation it ends at about 2.2 GiB.
- **The slots come back** within 0.04 s after a long prompt, all or all but 1 to 5 of them; after the count, when the API server keeps 0.22 GiB more, all but 14 to 17.

## Cluster shapes

- Acts on: the first change only on one Spark (`prefill_memory_slots`); the second on the start of every shape.
- Measured on: one Spark with 64 KiB pages and no screen (dgx3), the boots above.
- To test on the others: one first start each, with the lowest available memory.
