# Prompts of many lengths fill the memory

**Status: BOOTS.**

Base: `ae5f6e51511` (candidate-91 r15). Branch: `exp/2026-12-29-memory-of-many-lengths`. The one variable is where PyTorch gets the memory of a
prompt step from. Measured on one Spark with 64 KiB pages.

## The problem

Prompts that are each a little longer than the last take more and more memory, and nothing gives it back. It was found with prompt scores on one
Spark: 14 prompts of 100 to 787 tokens took 4.7 GiB (`exp/2026-12-29-shared-window-blocks`). Ordinary prompts do the same. In the boots of
`2026-12-28-one-spark-gains`, six prompts of 366 to 2,955 tokens lowered the available memory from 4.35 to 3.75 GiB.

**The cause.** A prompt step runs outside the captured graphs and asks PyTorch for some hundred buffers whose sizes go by its rows. PyTorch keeps
every block it once got from the driver and gives it out again only for a request that fits. A longer prompt fits none of the blocks of the shorter
ones, so it gets a new set beside them. Two settings that look like a remedy do not act:

- `garbage_collection_threshold:0.6` counts against a memory fraction, and none is set.
- The engine empties the cache itself only after a prompt whose largest step had more than 4,096 rows, and not while another long prompt runs.

**How far it goes.** `replay.py` runs PyTorch's real allocator with the recorded requests of one step (`step-4040.json.gz`, 4,040 rows, one Spark),
scaled to other lengths. "Kept" is what PyTorch holds beside the model at the end:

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
- **Size:** 1.3 times the most that the largest step has in use. The start runs such steps anyway to compile their kernels; it now notes their peak.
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
`cuMemCreate` pieces (dgx2). In the engine: see the results.

## Commands

```
experiments/2026-12-29-memory-of-many-lengths/replay.py                # the table above; needs a GPU, no engine
experiments/2026-12-29-memory-of-many-lengths/visit.sh HOLDER          # the two boots; on branch exp/2026-12-29-many-lengths-boots
```

`visit.sh` boots candidate-91 r16 with the freed memory (`exp/2026-12-29-freed-memory-for-candidate-91`, 5,781 slots), without this change (`freed-1`) and with it
(`block-1`). `client.py` sends, one after the other and at temperature 0: one and four short questions, a prompt of 30,000 tokens, 18 prompts of
50 to 4,095 tokens in rising order, ten of the same lengths in mixed order, and three with prompt scores. After each answer it notes the available memory,
the memory on the CPUs' lists, `SecPageTables` and the free blocks of Linux's largest size.

## Results

BOOTS

## Cluster shapes

- **Acts on:** all shapes. Prompt steps run outside the graphs everywhere, and the cache keeps their blocks everywhere.
- **Measured on:** one Spark.
- **Before it goes to two, three and four Sparks:** the block has to be taken right after the weight pool, from the same large free blocks, not at the end
  of the start. Its size changes too, because without lent slots it covers the longest prompt step of the profile (2.1 to 2.4 GiB for 16,000 to
  18,000 rows by the replay). Then one boot of each shape with the same client, long prompts included.
