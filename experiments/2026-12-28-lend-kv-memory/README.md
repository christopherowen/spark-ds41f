# Lending the unused end of the KV cache to the experts

**Status: measured, 2026-12-28; not built, nothing to promote.** The memory is worth 1.0% with one stream and 2.7% with four, and only if older cached conversations are dropped for it. Without that, the free end of the cache is gone after about 94 short questions or one long prompt.

Base commit: `5392aa579d8` (`exp/2026-12-27-candidate-91`, r7). Shape: `tp1` with 4 KiB pages (`experiments/2026-12-27-candidate-91/tp1-4k.json`).

One Spark reads the experts it does not hold from the drive, so memory is worth most as expert slots. Its KV cache takes 2.56 GiB from the start. The question is how much of that the slots could use while no request needs it, with the same answers, the full 1M context and no cached conversation lost without saying so.

## What the KV cache is made of

`scripts/kv_capacity.py`, for this shape:

- 12,076 blocks of 227,840 bytes, one contiguous range (block-outermost layout), so an unused end can be unmapped as one piece.
- A request of the full 1,048,576 tokens holds 4,142 blocks.
- The other 7,680 are the window caches of two prompt chunks of 32K tokens (15 groups, a block per 128 tokens, two steps in flight). Nothing but a long prompt needs them.

vLLM hands out blocks in the order of their ids at first, and reuses released blocks without cached content before untouched ones. A released block with cached content goes to the end of the queue and stays until every other block has been used.

## Step 1: is it worth building? Rules, written before the runs

1. `watch.json` (one boot, a survey) lists the blocks in use and cached after each request of a mix of short questions, chats and long prompts. It shows for how long an end of the pool stays free if no cached conversation is dropped.
2. `ceiling.json` gives 7,576 blocks to 96 more slots for good. Those are all the blocks beyond a full-length context, so no version that keeps that much cache can gain more. Two boots of it against two of `base.json`, in the order base, ceiling, ceiling, base.

Build it only if the ceiling gains 2% or more in decode, as the mean of both boots, with one stream (prose and code together) or with four, and loses nothing beyond the base's own spread; and if the survey shows that the end stays free in ordinary use.

```
experiments/2026-12-28-lend-kv-memory/arm.sh NAME PROFILE GROUPS OUTDIR
```

## The survey (`watch-1`)

2026-12-28, 11:53 to 12:05 UTC, on sp5 (`spark-0013`). `kv_watch.patch` writes a line to `kv-watch.jsonl` after large steps, after each finished request and every 64 steps.

| After | Blocks cached | Highest cached id | Most in use at once |
| --- | ---: | ---: | ---: |
| 14 short questions, one after the other | 658 | 661 | 50 |
| four chats of four turns, about 6,000 tokens each | 1,374 | 1,771 | 809 |
| two prompts of about 36K tokens | 2,287 | 6,411 | 4,576 |
| a prompt of 125K tokens | 2,984 | 10,266 | 8,098 |
| 10 more short questions | 4,192 | 10,634 | 50 |

- **Requests use little; what stays cached is the limit.** One finished short question leaves 47 blocks: 16 whole ones, one per group, and 31 with the unfinished ends of its prompt and its answer. So the 4,396 blocks beyond which the loan would begin are full after about 94 short questions, or after the ten minutes of this survey.
- **A long prompt scatters them.** Its cached blocks lie among the window blocks that it used and released, so after one of 125K tokens the end of the pool that is free without moving anything falls from 10,300 blocks to 1,810.
- **The drive holds 2,467 of the 4,192**, all from prompts of 1,024 tokens or more. The ends of answers and the short questions (1,725 blocks) are nowhere else. Dropping one costs up to 256 tokens of prompt again, or the whole question.
- The slots that could borrow memory, by time: without moving blocks 135 before the long prompts and 19 after; moving cached blocks to low ids, 137 and 102, falling to none as the cache fills up; keeping at most 4,396 blocks and dropping the rest, 96 at any time but during a long prompt.

## The ceiling

2026-12-28, 12:05 to 12:31 UTC, on sp5, groups `c1,c4`, in the order base, ceiling, ceiling, base. tok/s after the first token, all boots:

| Group | base | 96 more slots for good | Change |
| --- | ---: | ---: | ---: |
| prose, 1 stream | 17.41, 17.36 | 17.46, 17.54 | +0.7% |
| code, 1 stream | 20.93, 20.90 | 21.19, 21.23 | +1.4% |
| prose, 4 streams | 26.34, 26.11 | 26.89, 26.77 | +2.3% |
| code, 4 streams | 26.52, 26.40 | 27.40, 27.16 | +3.1% |
| first token, 1 stream (prose, code) | 1.87, 1.62 s | 1.83, 1.58 s | -2.0, -2.6% |
| read from the drive in the four groups | | | -2.0 to -3.0% |
| lowest memory available | 4.3, 4.2 GiB | 5.3, 5.5 GiB | |

All 30 answers are the same, by hash, in the four boots. The ceiling has more memory left because its buffers fit chunks of 16K, not 32K; the slots do not use it. `experiments/2026-12-27-one-spark-limits` measured the same thing with 123 slots on an older base: +1 to 2% and +1.5 to 4.4%.

## Conclusion

- One stream gains 1.0%, four gain 2.7%, so the first half of the rule holds with four streams only. The second half does not hold: the end of the cache does not stay free. **Not built.**
- The gain could be kept for good in one way: hold at most 4,396 cached blocks between long prompts and drop the least recently used beyond that. Those are what is left today when a prompt of 64K tokens or more meets a full cache, since its window blocks take up to 7,680. It would still be a loss: a server that sees no long prompt now keeps about 250 finished short questions, and would keep 94. Chats of 1,024 tokens or more could come back from the drive, without the ends of their answers.
- That version needs more than the unmapping that `prompt_memory` has: a second step in the slot memory, moving the blocks that a long prompt leaves at high ids (its own next turn needs them) with their hashes, saved ends and window seals, and waiting for saves to the drive that still read a released block. That is a lot of new code in the KV path for 1.0% and 2.7% at the very most, less what refilling 96 slots after each long prompt costs.
- Seen on the way: 7,680 blocks, 1.63 GiB, serve two chunks because the next chunk gets its window blocks while the first still runs. The 125K prompt had 8,098 blocks in use, of which about 490 were its text.

### What was not covered

No code was written, so there are no unit tests and no run with a prompt that takes lent memory back. `ceiling.json` cannot run the long groups like the base, because its chunks are 16K; they were left out. One node, two boots an arm.

## Commands

On sp5 at commit `5c780ab6c37` (survey) and `8fd82d49c24` (ceiling), under a hold for the node:

```
experiments/2026-12-28-lend-kv-memory/arm.sh watch-1 watch c1,chats,long,back,huge,back,after ~/lend-kv/runs
experiments/2026-12-28-lend-kv-memory/arm.sh base-1 base c1,c4 ~/lend-kv/runs
experiments/2026-12-28-lend-kv-memory/arm.sh ceiling-1 ceiling c1,c4 ~/lend-kv/runs
experiments/2026-12-28-lend-kv-memory/arm.sh ceiling-2 ceiling c1,c4 ~/lend-kv/runs
experiments/2026-12-28-lend-kv-memory/arm.sh base-2 base c1,c4 ~/lend-kv/runs
```
