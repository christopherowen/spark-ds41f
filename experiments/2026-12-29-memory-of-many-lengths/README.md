# Prompts of many lengths fill the memory

**Status: dropped.** On two Sparks prompts of rising length leave no memory behind (measured, below), so there is nothing for the block to do. On one
Spark the block works, but it costs 0.7 GiB from the start, and without it prompts of rising length take 0.83 GiB at most. The one real loss there, prompts with scores, is addressed separately on
`exp/2026-12-29-prompt-scores-in-pieces`.

Base: `ae5f6e51511` (candidate-91 r15). Branch: `exp/2026-12-29-memory-of-many-lengths`. The one variable is where PyTorch gets the memory of a
prompt step from. Measured on one Spark with 64 KiB pages.

## The problem

Prompts that are each a little longer than the last take more and more memory. It was found with prompt scores on one Spark: 14 prompts of 100 to 787
tokens took 4.7 GiB (`exp/2026-12-29-shared-window-blocks`). Ordinary prompts do it too, but how far depends on the shape:

- **One Spark: bounded.** With expert slots that long prompts borrow, the engine empties PyTorch's cache before every step of 1,024 to 4,095 rows
  (`GlobalExpertSlotPool.prepare_memory`), and longer steps use the slots' memory. Only shorter steps and prompt scores can pile up. Measured: 18
  rising lengths from 50 to 4,095 tokens took 0.83 GiB.
- **Two Sparks: no loss.** 40 rising lengths from 50 to 4,095 tokens changed the level by 0.04 GiB at most and by nothing at the end.
- **Three and four Sparks:** not measured.

Earlier versions of this page said that prompts lose memory without limit on every shape, and then, from reading the code, on two to four Sparks.
Both were wrong.

**The cause.** A prompt step runs outside the captured graphs and asks PyTorch for some hundred buffers whose sizes go by its rows. PyTorch keeps
every block it once got from the driver and gives it out again only for a request that fits. A longer prompt fits none of the blocks of the shorter
ones, so it gets a new set beside them. Two settings that look like a remedy do not act:

- `garbage_collection_threshold:0.6` counts against a memory fraction, and none is set.
- After a prompt the engine empties the cache only if its largest step had more than 4,096 rows, and not while another long prompt runs.

**How far it goes.** `replay.py` runs PyTorch's real allocator with the recorded requests of one step (`step-4040.json.gz`, 4,040 rows, one Spark),
scaled to other lengths. It leaves out that one Spark empties the cache before steps of 1,024 to 4,095 rows, so its "today" does not hold there.
"Kept" is what PyTorch holds beside the model at the end:

| Prompts, one after the other | The largest step needs, MiB | Kept today, MiB | Kept with one block, MiB |
|---|---:|---:|---:|
| 28 rising lengths, 50 to 4,095 tokens | 560 | 3,110 | 736 |
| 102 rising lengths, 50 to 4,095 | 560 | 10,056 | 736 |
| mixed lengths, 50 to 4,095 (200 today, 401 with the block) | 560 | 1,240 | 740 |
| 18 rising lengths to 17,920, the cache never emptied because another long prompt runs | 2,452 | 10,792 | 3,200 |

The few MiB above 730 (1.3 times 560, and 2 for the small piece) are PyTorch's 2 to 20 MiB blocks for small buffers.

Growth stops once the longest length has been there, because its blocks then fit all shorter ones. Until then every new length costs more. A
conversation that grows by a few tokens with each turn, sent without a saved beginning, is such a case.

**What a user sees.** The memory guard stops the engine when less than 2 GiB are available on one Spark (3 GiB on three and four): all open requests
fail, and the engine has to be started again. The guard comes with `bin/spark cluster start`. An engine started without it takes the node's last
memory. The recorded case is dgx3 on 2026-09-21 (`docs/recovery.md`): the driver reported 172 times that it had no memory, the machine did
not restart, and nobody could log in for more than six hours.

## The change

`spark_ds41/worker/step_memory.py` takes the memory of prompt steps once, as **one allocation from the driver**, and hands it to PyTorch's cache.
PyTorch splits it for each step and joins the parts afterwards. A small piece in the block stays in use, so emptying the cache does not free the block.

- **When:** once, after the graphs are captured. On one Spark the start before that is the tightest phase, and there is no weight pool.
- **Size:** 1.3 times the most that the largest step has in use. If the start runs such steps to compile their kernels, it notes their peak. In the
  image of the boots it ran none, so it runs two dummy steps of its own there (2,047 and 4,095 rows).
  The replay needs 1.15 for every order of lengths up to 4,095 rows (1.1 fails for 401 rising lengths), and 1.3 for lengths up to 18,432 with two prompts
  at a time (1.2 fails).
- **On one Spark** the block is for steps of up to 4,095 rows. Longer ones use the memory that expert slots lend them, as before.
- **If it does not do:** every prompt step looks whether PyTorch took more from the driver. If a step the block is for did, the log names its rows
  and the size, and the cache is emptied at the next graph step.
- **Prompt scores** (`prompt_logprobs`) come in pieces of 256 rows instead of 1,024. A piece takes 126 MiB instead of 505 and fits the block. The call
  that emptied the cache between pieces when less than 8 GiB were available is gone: it freed nothing that the next piece did not take again.

Nothing is mapped or freed while a kernel runs, and no output can change: only addresses differ.

**Why not `expandable_segments`.** It would solve this as well (624 MiB kept in the first replay). But it builds its memory from pieces of 2 MiB, whose page tables Linux
cannot move. `2026-11-21-boot-variance-contiguous-pool` saw them break up the free blocks of 512 MiB (233 before, 8 after) and lost 1.2% decode speed until the next
restart of the node.

**Page tables do not grow either way.** 240 rounds of taking and freeing about 1 GiB left `SecPageTables` at 44.0 to 44.2 MiB, with `cudaMalloc` and with single
`cuMemCreate` pieces (dgx2). In the engine they stayed level too (results).

## Commands

```
experiments/2026-12-29-memory-of-many-lengths/replay.py                # the table above; needs a GPU, no engine
experiments/2026-12-29-memory-of-many-lengths/visit.sh HOLDER          # the two boots; on branch exp/2026-12-29-many-lengths-boots
```

`visit.sh` boots candidate-91 r16 with the freed memory (`exp/2026-12-29-freed-memory-for-candidate-91`, 5,781 slots), without this change (`freed-1`) and with it
(`block-1`). `client.py` sends, one after the other and at temperature 0: one and four short questions, a prompt of 30,000 tokens, 18 prompts of
50 to 4,095 tokens in rising order, ten of the same lengths in mixed order, and three with prompt scores. After each answer it notes the available memory,
the memory on the CPUs' lists, `SecPageTables` and the free blocks of Linux's largest size.

`two_nodes.py` is for two Sparks: a long prompt that empties the cache, 40 rising lengths, and a long prompt again. What comes back then was PyTorch's
cache.

## Results

One Spark (`dgx4`, 64 KiB pages, 5,781 slots, 563 of them lent), 29 December 2026, 02:18 to 02:42 UTC. Levels are available memory plus the pages on the CPUs'
lists, in GiB.

| | Without (`freed-1`, `48d4f7a4829`) | With the block (`block-1`, `78d4783484c`) |
|---|---:|---:|
| Start | 123 s | 117 s |
| Lowest available memory while starting, without the lists | 3.60 | 3.57 |
| After the prompt of 30,000 tokens | 4.69 | 3.98 |
| After 50 tokens | 4.67 | 3.96 |
| After rising lengths to 1,100 tokens | 4.43 | 3.97 |
| After rising lengths to 2,460 tokens | 4.18 | 3.95 |
| After rising lengths to 4,095 tokens | 3.84 | not run |
| After ten mixed lengths | 3.94 | not run |
| After three prompts with scores (330, 560, 800 tokens) | 3.16 | not run |
| First tokens of the first 12 rising prompts, together | 72.5 s | 71.9 s |
| `SecPageTables` while serving | 57,664 to 57,728 kB | 57,856 kB |

- **The block does what it is for:** the level stays between 3.93 and 3.98 GiB, and PyTorch never asked for a second large block. It is 731 MiB for steps of up
  to 4,095 rows, which need 561 (366 for 2,047 rows).
- **On one Spark it is not worth its memory.** It holds 0.7 GiB from the start, and without it the same lengths take 0.83 GiB at the most.
- **Answers:** 15 of 15 equal. The 0.8% between the first tokens is one boot against one and shows nothing.
- **Page tables** return to 45,824 and 45,888 kB after the engines (45,056 before the first).
- **No free block of 512 MiB** was there at any reading before, during or after the boots (of 256 MiB, 2 to 4 without an engine), so at the end of the
  start the block cannot be one piece of that size.

**What the second boot does not show.** Its client had only 130 s, so it left out the short questions for speed, and it ended at 2,460 tokens: the longer rising
lengths, the mixed lengths and the prompt scores did not run. Two starts before it had the change but took no block: the first call came before
the start had measured a step, and the second was in a function that this image's runner replaces. Both were stopped early
(`no-block-stopped`, `no-block-stopped-2`); their 9 answers were equal too. The unit tests call the block directly and did not notice. A test of the
call in the start is still missing and has to come before any further use.

**Two Sparks** (`dgx1` and `dgx2`, 64 KiB pages, package `5a3b86bea1e`), 29 December 2026, after a boot of 04:01 to 04:10 UTC, with `two_nodes.py`. Available memory
plus the pages on the CPUs' lists, in GiB:

| | `dgx1` | `dgx2` |
|---|---:|---:|
| After emptying the cache | 7.42 | 9.37 |
| After 40 rising lengths, up to 4,095 tokens | 7.42 | 9.37 |
| After emptying the cache again | 7.42 | 9.37 |
| After three prompts with scores | 7.41 | 9.36 |

The level does not even fall by what one step of 4,002 rows needs, so these steps get their buffers from memory that PyTorch already holds and that emptying the
cache does not give back. Which memory that is was not looked up. Each answer's line is in `experiments/2026-12-29-two-spark-window/results/base-2/rising/client.txt`
on `exp/2026-12-29-two-spark-test-build`.

Small results: `results/`.

## Cluster shapes

- **One Spark:** measured, not taken.
- **Two Sparks:** measured without the block; nothing to gain, dropped.
- **Three and four Sparks:** not measured. Like two Sparks they lend no slots. If the memory ever sinks there, `two_nodes.py` shows it, and the block would have to be taken right
  after the weight pool, from the same large free blocks, not at the end of the start.
