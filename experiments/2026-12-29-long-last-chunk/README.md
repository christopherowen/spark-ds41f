# The last whole chunk of a prompt takes the rest along

- **Date:** 2026-12-29
- **Status:** written, all unit tests pass, no engine has run. `runs/unit-1.txt`, `runs/unit-2.txt`: this branch. `runs/unit-joined.txt`: joined with the proven changes and the plan for long prompts (`4ce0f472797`), as it will be measured: 878 passed, none failed. The
  test of the Engram rows fails 27 times without the repair (3db945c9957) and passes with it. In `unit-2.txt` one path was wrong; that file ran in `unit-joined.txt`.
- **Branch:** `exp/2026-12-29-long-last-chunk`, on `092f5841d57` (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`: line 3 of the proven changes `84301477269`, the L2 marks taken off inside the stream, the read-ahead). The memory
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
2. **Memory by the rows.** Between long prompts the expert slots have all of it. A usual chunk takes what it takes today (`prefill_memory_slots`), a longer one more, in steps of 4,096 tokens.
   The buffers' addresses stay the same.
3. **Most of it goes back in the middle of the step.** After layer 20 only the last tokens of the prompt go on. The slots get back all but what a usual chunk takes, so the later layers and the answer find room for their experts.
4. **It pauses.** A chunk with more tokens than a usual one stops after every third layer. A request that arrived meanwhile runs then, if it may pass the long prompt at all, and from then on the chunk stops after every layer, for one step
   of the others each time. A usual chunk of a prompt that is alone does not stop.
5. **It waits for the chunk before it** if both together need more KV blocks than are free: each keeps the blocks of all its tokens until its output is back.
   The KV pool stays as small as it is. It is sized for usual chunks (5,040 blocks on one Spark), and a longer one needs up to 224 more in the set of blocks that all window layers share. If they are not free, as near the end of a full
   context, the chunk is a usual one.

6. **Its Engram rows are read ahead in full.** While a chunk runs, the worker reads the rows of the next one from the drive. It has to know how long that will be, and asks the same rule as the scheduler (`ChunkSizes.next_chunk`). Until
   `test_engram_rows_of_long_chunks.py` this was missing: the rows of the rest were read only when the long chunk had begun, and for the first chunk of every prompt above 61,000 tokens rows were read for the whole new budget, 28,672 tokens
   more than that chunk has. From the drive's traffic on two Sparks (0.8 GB a node for 16,384 tokens) that is about 0.1 MB a token on one Spark: 0.03 s of the drive for a rest of 4,000 tokens, 0.25 s for 28,672, and 0.1 s at the start of a long
   prompt, where only one of the two tables is read ahead. If the scheduler takes a shorter chunk than expected, because another request arrived or the KV cache is full, the step uses the part it needs, as before.

**No new setting.** Where a profile gives long prompts the memory of expert slots (`prefill_memory_slots`), the engine works out the rest: the longest chunk is 28,672 tokens more than a usual one, the step budget rises by as much
(`make_room_for_long_chunks`, before vLLM derives anything from it), and the slots that give memory follow from the slot's size and 414,720 bytes a token, as measured with chunks of 61,440 (`2026-12-28-prompt-buffers`: 679 slots of 17.5 MB
for 28,672 tokens). `sizing.max_num_batched_tokens` stays the budget of a usual step, and the KV cache is sized by it.

**No slots are given up for it.** `tp1` keeps 5,869 slots and `tp1-4k` 5,472. An earlier version of this branch took 21 away. That number was no sum of buffers but what two older profiles with slot counts set by hand differed in, after the
KV cache was taken off. The sum, from the source:

| Buffer with an entry for every token of the budget | Bytes a token | 32,816 tokens | 61,488 tokens | Written, read | Memory |
| --- | ---: | ---: | ---: | --- | --- |
| Engram's rows (12,288), input and draft hidden states, output of a chunk that is not the last (10,240 each), attention candidates, compressor, the experts' scratch, vLLM's workspaces, Engram's rows for the GPU | about 414,000 with what PyTorch takes during the pass | | | in the step only | lent by the slots, past the first 4,096 tokens |
| Engram's row numbers for the GPU, two layers | 384 | 12.0 MiB | 22.5 MiB | when the step is prepared, which can be while the one before it runs | always |
| Engram's row numbers for the reader, two layers, pinned | 384 | 12.0 MiB | 22.5 MiB | the same | always |
| positions, requests, slots and lengths of each cache group | about 144 | 4.5 MiB | 8.4 MiB | step preparation, the step | always |
| slot numbers of each cache group, for the target and the drafter | about 90 | 2.8 MiB | 5.3 MiB | step preparation, the step | always |
| mHC's constant mixes | 32 | 1.0 MiB | 1.9 MiB | once at the start, every step | always |
| token ids, positions, masks, rows of the last layers, sink columns, tickets and other single columns | about 110 | 3.4 MiB | 6.5 MiB | step preparation or the step | always |

One host buffer comes earlier than the rest: the Engram rows read ahead, 6.3 KB a token, are written while the usual chunk before the long one runs. With 28,672 tokens more they take 173 MiB more in that chunk. It is an ordinary
buffer that the reader fills with the CPU, so nothing about it changes. The usual chunk before a long one takes the memory of 11 slots more instead, 574 and not 563 (`_memory_slots_before_long`), and the long chunk then takes what it always
takes. The price is 11 experts to read again, 0.015 s once a prompt. Two cases still use the free memory: a prompt whose first chunk is the long one, whose rows are read from the moment it arrives until the slots have made room, and
a long chunk that was expected and does not come, because another request arrived.

What is always there grows by about 1.1 KB a token: 33 MB, or what two slots hold. Everything large is lent already. The 33 MB cannot come from the slots for one pass only: the row numbers are written before the pass, partly while the step
before it runs, pinned memory cannot come and go in parts, the constant mixes are read in every step, and the rest is many arrays of 0.03 to 0.5 MiB, each less than a mapping call is worth. So they come out of the memory that stays free
(2.47 GiB at the lowest in the boot with 5,869 slots). Calculated; the boot lists every such buffer with its size (`[buffer]` in its log) and says what stays free.

## Rule, written before any run

- **The same answers with both cuts.** The cut depends on whether another request is there, so every prompt has to give the same tokens either way. `2026-12-28-prompt-buffers` says it does: 1,040 answers were the same with chunks of 32,768
  and of 61,440 tokens. If a single one differs, the cut has to follow from the prompt alone.
- The first token comes sooner at every length with a rest, in both boots, by whatever amount.
- **The first 60 tokens of the answer, timed on their own**, are no slower: the slots that gave their memory lose their experts, and the answer may miss them.
- **The longest pass in seconds**, before and after, and the first token of a short request that arrives during it: no later than today, see the next section.
- **Four requests that are answering**, before the long prompt comes or from its pauses on: their longest gap between two tokens is no longer than today.
- Prompts without a rest or below 32,768 tokens, and decode with one and four requests: level.
- The lowest memory available stays above what the profile asks for.

## What others wait, calculated before any run

From the times above (`passes.py`): layers 0 to 19 take 10.5 s in a first chunk of 32,768 tokens, 7.7 s in a later one, and 5.4 s more for 28,672 more rows with 0.9 s for the experts of 679 slots; layers 20 to 39 take 4.7 s, always in
one piece. The step after the running one is chosen when that one ends, so a request that arrives waits for one piece at most, and then for its own step, which is the same with both cuts.

| | Today | With the longer chunk |
|---|---:|---:|
| Longest pass without a pause, long prompt alone | 12.4 s (a last chunk of 28,000 tokens: 7.7 + 4.7) | 4.7 s (layers 20 to 39); three of the layers before them take 2.5 s |
| So a short request that arrives waits at most | 12.4 s and its own step | 4.7 s and its own step |
| Four requests answer before the long prompt comes: their longest gap | 4.7 s (layers 20 to 39 of the last chunk) | the same: the prompt is not alone, so its chunks are the usual ones, 8,192 tokens with a pause every third layer |
| Four requests arrive during the pass and answer in its pauses: their longest gap | 4.7 s | 4.7 s |
| The gaps before that one | 0.8 s: chunks of 8,192 tokens with a pause every third layer | 0.8 s: the long chunk pauses after every layer while another request is there |

In the first version the long chunk paused after every third layer in any case, for four steps of the others, which would have given them gaps of 2.5 s. The pause after every layer costs the long prompt the steps of the others, about as
many as beside usual chunks, and for a cut inside a group of layers that share their attention candidates a copy of those (120 MiB for 61,440 tokens). `boot.sh` measures all rows.

## Cluster shapes

| | |
|---|---|
| **Acts on** | one Spark, both page sizes (`tp1`, `tp1-4k`): the profiles with `prefill_memory_slots`. No switch and no number of its own |
| **Measured on** | nothing yet |
| **Two Sparks: not used** | Their slots keep their memory during prompts, so a longer step has none to take, and its buffers would hold it at all times. They also hold all experts of layers 0 to 19, so a rest costs a pass and few reads: about half of the gain here. To use it there, the profile needs `prefill_memory_slots`, and then a boot with prompts just above a multiple and a look at the KV cache |
| **Three and more Sparks: not used** | All experts are in memory and there are no slots that could give any. A longer step would need its buffers all the time. The gain would be one pass over the weights and one round of messages between the nodes a layer |
