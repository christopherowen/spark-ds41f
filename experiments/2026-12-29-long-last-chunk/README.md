# The last whole chunk of a prompt takes the rest along

- **Date:** 2026-12-29
- **Status:** written. The unit tests and an engine have not run yet.
- **Branch:** `exp/2026-12-29-long-last-chunk`, on `4527b01b6f7` (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`: the common tip `1e6f109fa1a`, the L2 marks taken off inside the stream, the read-ahead). The memory
  that comes and goes with a chunk is from `exp/2026-12-28-two-chunks-a-layer` (`ff50a822383`), where every chunk of a prompt was to be long. That version never ran.
- **One variable:** where the last chunk of a prompt begins that is alone in the engine.

## Question

A prompt runs in chunks that end at multiples of 32,768 tokens. What is left after the last multiple is a chunk of its own, however short it is. On one Spark it costs a pass over 20 layers and, in each of them, the experts that the
chunk before it had pushed out: 4.2 s for 4,000 tokens, measured (`2026-12-28-prompt-gaps/runs/marks-gaps`), where 4,000 tokens more in a chunk cost 0.8 s. How much sooner does an answer start if the last whole chunk takes the rest along?

## Calculated (`passes.py`, `end.py`; no engine)

The longer chunk needs memory for its rows, which the expert slots give: 97 slots for each 4,096 tokens. Each of them is an expert more to read. So the gain is largest for a short rest:

| Rest, tokens | Slots that give memory | Sooner |
|---:|---:|---:|
| 256 | 6 | 1.0 s |
| 1,000 | 24 | 1.9 s |
| 2,000 | 47 | 2.9 s |
| 4,000 | 95 | 3.3 s |
| 8,192 | 194 | 3.1 s |
| 16,384 | 388 | 2.6 s |
| 28,672 | 679 | 0.9 s |

In all: 16% for 40,000 tokens, 9% for 104,000, 5% for 120,000, 2% for 350,000. Over all lengths from 65K to 131K the mean is 6.6%, and 88% of them gain. The code gives memory in steps of 4,096 tokens, so a rest of 256 takes 97 slots, not 6.

**Read ahead for the later layers instead?** Closed with `end.py`: layers 20 to 39 run 128 rows and use 147 of 384 experts each. The experts that decode used most are the right ones in 58 to 76%. Reading them during the last chunk
saves 0.5 s if 128 tokens are left, 0.2 s with 256 and nothing from 1,000 on.

## The change

1. **Only the last chunk.** Every other chunk ends where it does today. A chunk takes the rest along if the chunk and the rest are at most 61,440 tokens, the prompt is the only request in the engine, and the KV cache has room for all of it.
   A next turn that passes a multiple is one chunk too: 200 tokens before it and 1,000 after it were two passes.
2. **Memory by the rows.** Between long prompts the expert slots have all of it. A usual chunk takes what it takes today (`prefill_memory_slots`), a longer one more, in steps of 4,096 tokens up to `long_chunk_memory_slots`.
   The buffers' addresses stay the same.
3. **Most of it goes back in the middle of the step.** After layer 20 only the last tokens of the prompt go on. The slots get back all but what a usual chunk takes, so the later layers and the answer find room for their experts.
4. **It pauses.** A chunk with more tokens than a usual one stops after every third layer. A request that arrived meanwhile runs then, if it may pass the long prompt at all. A usual chunk does not stop.
5. **It waits for the chunk before it** if both together need more KV blocks than are free: each keeps the blocks of all its tokens until its output is back.
   The KV pool stays as small as it is. It is sized for usual chunks (5,040 blocks on one Spark), and a longer one needs up to 224 more in the set of blocks that all window layers share. If they are not free, as near the end of a full
   context, the chunk is a usual one.

Without `long_chunk_memory_slots` and a step budget (`max_num_batched_tokens`) with room for more than a usual chunk nothing changes.

## Rule, written before any run

- **The same answers with both cuts.** The cut depends on whether another request is there, so every prompt has to give the same tokens either way. `2026-12-28-prompt-buffers` says it does: 1,040 answers were the same with chunks of 32,768
  and of 61,440 tokens. If a single one differs, the cut has to follow from the prompt alone.
- The first token comes sooner at every length with a rest, in both boots, by whatever amount.
- **The first 60 tokens of the answer, timed on their own**, are no slower: the slots that gave their memory lose their experts, and the answer may miss them.
- **The longest pass in seconds**, before and after, and the first token of a short request that arrives during it.
- Prompts without a rest or below 32,768 tokens, and decode with one and four requests: level.
- The lowest memory available stays above what the profile asks for.

## Cluster shapes

| | |
|---|---|
| **Acts on** | shapes with aligned chunks, `prefill_memory_slots`, and a step budget above one usual chunk: with a profile of its own, one Spark |
| **Measured on** | nothing yet |
| **Two Sparks** | the slots hold all experts of layers 0 to 19, so a rest costs a pass and few reads, about half of the gain here. To test there: prompts just above a multiple, and the memory of the KV cache |
| **Three and four Sparks** | no slots that give memory. A longer step would need its buffers all the time. The gain is one pass over the weights and one round of messages between the nodes a layer |
