# Lending the unused end of the KV cache to the experts

**Status: in progress, 2026-12-28; nothing here is promoted.**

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
