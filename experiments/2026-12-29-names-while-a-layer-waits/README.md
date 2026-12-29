# Names for the next layers' experts while a layer waits for the drive (one Spark)

Status: recorder written, its logic tested without a GPU; not yet run on a Spark. Nothing here changes how the engine serves.

While a layer waits for experts from the drive, the GPU has nothing to do. It could go on with the experts that are in memory: the next
layer's attention and router then run on a sum that lacks the missing experts, and the experts they choose are names that the drive can
read early. A replay with estimated names (`2026-12-29-know-the-next-step`) could not say how often such names are right in the engine, nor
how early they are known. This records both, for one, two and four requests at a time, without training or fitting anything.

- Base: `274d3c7a116` (candidate-91 r18, image `spark-ds41f:exp-candidate-91-r18`), shape `tp1`.
- The one change: `packages/spark_ds41/spark_ds41/names_ahead.py`, called from three places in `expert_slots/cache.py` and
  `tilelang/moe_experts.py`. It acts only if `/cache/names-ahead/mode` exists.

## What it does

A decode step is a list of captured graphs with the experts of each layer between them. The recorder keeps the memory that is live before the
experts of a layer, runs the list on with only the experts in memory (a dry run: no read, no slot changes hands), keeps the routes that each layer
then chooses, puts the memory back and runs the step as always. The routes of the true run show which names were right.

| step | dry runs | for |
| --- | --- | --- |
| plain (1 in 4) | none | how long each layer waits, undisturbed |
| short (2 in 4) | from every 8th layer, 8 layers far; the first layer moves from step to step | names 1 to 8 layers ahead, from every layer |
| whole (1 in 4) | one to the end of the model, from layer 0, 8, 16 or 24 in turns | how the names decay with distance, and which tokens come out: how far such a run could tell in advance which drafts are right |
| check | one, and the true run three times | whether anything is left behind |

Recorded for each step: requests and rows, true routes, missing experts, when the routes and the matrices of a layer were there, today's guesses; for
each dry run the names and weights, which experts were in memory or being read when it began (only the others can save anything), and the GPU's own
time for the experts and for the attention and router of each layer. The drive's own counters at both ends of a step show how much of it the drive really works.

## Does it change the answers?

It must not, and it checks that itself. The first step of every captured graph, and later one step in 64, compares checksums of all GPU memory that torch
has given out, except the slots, which a dry run only reads: after a dry run with its memory put back, the live memory must be the same to the bit; and a true run
after a dry run must leave the same keys and values, the same final state and the same routes as a true run without one. A graph gets no dry runs before it
has passed, and none at all after four failures. The client also asks three questions with and without dry runs and compares the answers.

Outside the live memory a dry run writes to the caches of keys and values (rows that the true run writes again) and to scratch memory. Scratch is reported, not judged.

## Unit tests

`packages/spark_ds41/tests/test_names_ahead.py`. On a machine without a GPU (made-up model of 40 layers whose pieces reuse each other's memory):

- steps give the same results to the bit with and without dry runs, the look-ahead's corrections among them
- with every expert in memory, all names are the true routes; with some missing, they are what the partial sum gives when worked out by hand
- the check passes when all is put back, and sees one live block that was forgotten; four failures end the dry runs
- memory that nobody declared is found, reported and put back from then on
- switched off, or after a failed dry run, nothing stays on; turns of the steps; merging of blocks; checksums see one changed bit and two exchanged words

In the image, with a GPU (`record.sh` runs them first and does not boot the engine if one fails): the recorder loads with the engine's own modules, and the
same model runs through real captured graphs that share a memory pool, compared with a second copy without a recorder. **These two have not run yet.**

## The run

    experiments/2026-12-29-names-while-a-layer-waits/record.sh ~/names-ahead-1 150 120 120
    python3 experiments/2026-12-29-names-while-a-layer-waits/analyse.py ~/names-ahead-1/steps.pkl

One boot. 6.5 minutes of questions (2.5 for one request at a time, 2 each for two and four), about 4 of conversations and copies, plus unit tests, boot and the comparison of answers.

The last part runs without dry runs and keeps in `routes.pkl` every layer's routes, prompts too, and each request's tokens, for two other questions:

- `2026-12-29-own-use-counts`: what a conversation's own use counts are worth in its next turn. One agent alone (a talk of three turns and one of two), two beside each other, and three of whom two run at a time. The next turn is a new question or a tool's output, in prose and in code, and what was said before is still in memory. No recording so far has second turns.
- copied text read ahead, for prose: two answers, one after the other, that repeat about 1,500 tokens word for word. The recordings so far only have copied code.
 The node's hold must name
`names-while-a-layer-waits`. Speeds of this run mean nothing: the dry runs slow it down, and give the drive time that it would not have.

## Limits

- A dry run here starts when the layer's routes are known and computes the layer's experts in memory again. In the engine that sum exists already, so the names would come
  a little earlier than `lead` says.
- Dry runs give reads under way more time to finish, so a few more experts are in memory in the steps with dry runs than in plain ones.
- Every dry run starts from the true state of its first layer. How good the names are if one goes on from an earlier dry run is what "2 ahead" and further say.
