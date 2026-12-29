# Two prompt chunks read a layer's experts once

- **Date:** 2026-12-28
- **Status:** parked on 2026-12-29 at 02:00 UTC. Written, never run: neither the unit tests in this form nor an engine. This branch is the change on the read-ahead, see "On the read-ahead".
  `exp/2026-12-29-prompt-changes-on-r15` has it on candidate-91 r15 with the fix of moves between slots (16c1ccecd16), with a script for eight boots on one node, about 2 h 20 min.
- **Base commit:** `cc6e192e166` (`exp/2026-12-29-prompt-gaps-with-read-ahead`: even misses, prompt gaps and the read-ahead during attention). Written first on `3110838d417` (candidate-91 r10),
  `exp/2026-12-28-two-chunks-a-layer`, commits up to `17f6ca4d443`. Shape: `tp1`.
- **One variable:** how many tokens of a long prompt pass through a layer before the next layer starts, while no
  other request is there: 61,440 instead of 32,768.

## Question

A prompt runs in chunks of 32,768 tokens. A chunk uses about 7,300 of the 7,680 experts of layers 0 to 19, the slots
hold fewer, and so every chunk reads about 2,600 of them (50 GB) again. If twice the tokens pass through a layer at
once, its experts are read once for both. Can prompts above 64K tokens start sooner that way, without the losses that
the 60K chunks of `2026-12-28-prompt-buffers` had elsewhere?

## What is known

From `2026-12-27-one-spark-limits` and `2026-12-28-prompt-buffers`, two boots each:

| | 32K chunks | 60K chunks, always |
|---|---:|---:|
| prompts of 104K to 114K tokens | 43.0 s | 38.1 s (-11%) |
| a prompt of 382K tokens | 128.5 s | 118.8 s (-7%) |
| prompts of 24K to 29K tokens | 15.9 s | 16.7 s (+6%) |
| the 48 tokens after a prompt of 104K to 114K | 14.5 tok/s | 11.3 tok/s (-23%) |
| four prompts of agent size, their 64 tokens each | 35.0 tok/s | 32.3 tok/s (-7%) |

The GPU marks of the same record (`runs/gpu-marks-2`, `runs/gpu-marks-64k-2`) say where a layer's time goes, in a steady chunk:

| Part of a layer | 32K rows | 60K rows |
|---|---:|---:|
| attention and the rest | 205 ms | 384 ms |
| the routes on the CPU, GPU idle | 22 ms | 22 ms |
| experts, all of them in memory | 239 ms | 347 ms |

- The experts' time is about 118 ms for each pass, whatever its rows, and 3.7 ms for each 1,000 rows. So most of what a
  60K chunk saves is not reads: the pass over a layer's weights is made once for both halves, and so is the trip to the CPU.
- A chunk with all its experts in memory would take 9.3 s instead of 9.7 to 10.1. Reads alone are worth at most 6.5%.

## Design

Three ways to let two chunks share a layer:

| | Saves | Extra memory while it runs | What it changes |
|---|---|---|---|
| Two chunks take turns, layer by layer | reads | one chunk's hidden states, 1.6 GiB | the model's layer loop holds two chunks; new block tables, new scheduler step |
| The same, with one pass of the experts for both | reads, one pass and one trip a layer | the same and twice the experts' scratch | the same, and the layer is cut in two |
| One chunk of twice the size, only while the prompt is alone, whose memory comes and goes with it | reads, one pass and one trip a layer | everything a chunk needs, twice | the scheduler's chunk size and the slots' memory |

The third is taken. Its gain is measured already, it needs no new state in the model, and everything it lost came from
memory that it held when no such chunk ran. That can be avoided:

1. **The chunk is long only while the prompt is alone** in the engine. All other steps keep today's size and memory.
2. **The memory has three sizes, not two.** Between long prompts the expert slots have all of it, a chunk of up to 32K
   tokens takes what it takes today, and only a longer chunk takes more.
3. **No more memory for the KV cache.** Today's cache holds the window records of two 32K chunks, because the next chunk is
   scheduled while the last one runs. One long chunk fits into the same blocks if the next one waits for its end.
4. **A request that arrives waits no longer than today.** A long chunk stops between layers, every third layer, and looks.
   If somebody came, their steps run in these pauses, as they do beside chunks of up to 8,192 tokens today; the chunk keeps
   its rows and goes on afterwards. Chunks of 32K do not stop today: a request that arrives waits for the end of one,
   about 5 s on average. A prompt of up to 32K tokens passes in a pause too, where it may pass the long prompt at all.

(The first version of point 4 cut the chunk when somebody came and did the other rows again later. Pausing needs no change
in the model and does no work twice. Changed before any run.)

5. **A long last chunk gives most of its memory back early.** After layer 20 only the prompt's last few tokens go on. The
   slots then get back all but what a usual chunk takes, so that layers 21 to 39 and the first tokens after the prompt
   find more experts in memory.

What to look at when it runs: the first tokens after a long prompt; the wait between two long chunks, since the second is
scheduled only when the first is back; and the time to move about 11 GiB more between the slots and the chunk's buffers.

## Rule, written before any run

Boots in the order without, with, with, without, on one node, at temperature 0. Keep it if

- in both boots with it, prompts of about 110K and 380K tokens start sooner than in both boots without it. There is no
  minimum gain;
- prompts of 1K to 60K tokens, the tokens after a long prompt, decode with one and four requests, and the first token of a
  short request that arrives during a long prompt are not worse, beyond the spread of the boots without it;
- all answers are the same;
- the lowest memory available stays above the profile's floor (3 GiB).

If something gets slower, find out why and change that before the idea is dropped. If the prototype has the same GPU waits as
two chunks of 32K, find out what the GPU waits for. Once this works, look at still longer groups.

## On the read-ahead (2026-12-29)

The change was moved to a newer state before any run of it. It applied without a conflict. Read through again with what is new there:

- **What it can still gain.** The 7 to 11% above are from before the 96-row prompt kernels, the even misses and the read-ahead. These took part of it: the experts' kernels of a 32K chunk take 3.0 s now
  (`2026-12-28-prompt-gaps`), 4.8 s then. Calculated, not measured: 0.5 to 1.7 s for each pair of chunks, so 0.5 to 3 s of 35 at 100K tokens and 3 to 9 of 97 at 350K.
- **Reads.** While a long chunk runs, about 3,850 slots hold experts, so a layer misses about 190 of 384. Two usual chunks miss 149 each. The attention of 60K rows takes about 384 ms, in which the drive reads about 270.
  So the read-ahead may fetch 128 experts for each 32,768 rows, 240 in a long chunk, and hardly any wait should be left.
- **Slots whose memory goes** to a long chunk may be waiting for an expert that was read ahead: `_empty_slots` waits for those reads first.
- **The last chunk** gives memory back after layer 20. Nothing is read ahead there, since the read-ahead ends with the layers that run all rows.

`chain.sh` runs it on a dgx node, with the versions it builds on, each compared with the one before:

    even-1 ahead-1 both-1 chunks-1 chunks-2 both-2 ahead-2 even-2

## Cluster shapes

| | |
|---|---|
| **Acts on** | shapes whose step budget has room for more than a usual chunk and an aligned grid, with `prefill_memory_slots`: with this profile one Spark only |
| **Measured on** | nothing yet in this form |
| **Two Sparks** | the slots hold all experts of layers 0 to 19, so only the pass over the weights and the trip to the CPU can be saved, not reads. To test there: prompts above 64K tokens, and the memory of the KV cache |
| **Three and four Sparks** | no slots that give memory back. Without `long_chunk_memory_slots` and a larger step budget nothing changes |
