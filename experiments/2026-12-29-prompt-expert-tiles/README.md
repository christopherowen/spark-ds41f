# Expert tiles of a short prompt on three and four Sparks

Status: open, nothing has run on this branch. Base commit: `27efa145f7f` (`exp/2026-12-29-kernel-limits-for-candidate-91`). No source is changed yet.

## How it came up

Taller expert tiles were timed on 28 December with the routes of recorded answers (`2026-12-28-kernel-limits-next`, `runs/tiles/`) and dropped for three and four Sparks, because one row count can be two things.
Per cent against the served 16-row tiles, cold, two texts and one decode step:

| Rows | Four, prompt text | Four, decode step | Three, prompt text | Three, decode step |
|---:|---:|---:|---:|---:|
| 128 | -0.4, -0.8 | | +0.7, +1.8 | |
| 192 | +1.1, +3.7 | -3.3 | +5.2, +5.2 | +1.0 [-6.3, +8.0] |
| 256 | +3.5, +4.5 | | split | |
| 320 | +4.9, +9.4 | | split | |
| 384 | +9.6, +2.7 | -2.0 | split | |

Text returns to the same experts, so 16-row tiles read them again and again: at 384 rows, 214 experts take 279 tiles. A decode step of as many rows holds many requests, and only half its rows are live: 237 experts take 247 tiles.
There taller tiles save no reads.

## The code can tell the two apart

- A decode step runs as a recorded graph. While it is recorded, the forward context says `cudagraph_runtime_mode == FULL`. A step with a prompt chunk of more than one new token is never given such a graph (`decode_graph_eligible`
  in the engine's model runner), so its context says `PIECEWISE` or `NONE`.
- The kernels of a graph are chosen when it is recorded, once for each size and mode. So a choice by mode costs nothing in a step and needs no setting.
- Three Sparks have 16 seats, so no decode step reaches 128 rows. Four Sparks have 64 seats and decode steps of up to 384 rows: only there the mode matters.

### A decode step without a graph

Decode steps can also run without a recorded graph: when no graph fits, for example with more rows or adapters than were recorded, and when graphs are switched off. During a start the runs that measure memory and the run
before each recording have none either, but those answer nobody. The context then says `NONE`, so from 129 rows on such a step would take a prompt's tiles. That may cost 2 to 3% of its experts' time. It must not change an answer: the same tokens can go once through a graph and
once without. So the timing runs both kinds of tiles on the same decode rows, dead rows included, and compares the output bit by bit, and the change gets a unit test that does the same at 129, 192, 384 and 409 rows.

Steps of up to 128 rows are the same with and without a graph.

## What the earlier timing did not show

The engine sends the experts' sum straight into the network's buffer up to 409 rows (`DIRECT_ROCE_MAX_ROWS`). The 96-row tiles it has work in four column strips, whose sums cannot go there. Used as they are, they would need another copy of
up to 4 MiB a layer. So the tiles must write all columns at once, which is another kernel with 25 MB of scratch instead of 6, and has to be timed.

## One variable

The tiles of a step of 129 to 409 rows that is no decode step.

## Question and rule, before the first run

1. Are 96-row tiles with all columns at once (`whole`) faster than the served ones on prompt text, and from which row count on every text?
2. Is a prompt chunk beside decode rows (`mixed`) not slower?
3. Every arm writes the same bits for the same rows, in all three kinds of steps. One difference ends this.
4. The change is made for the row counts where `whole` wins on all three texts outside what the control shows and is not slower on both mixed steps, as said in 3. Decode steps keep their kernels, whatever the numbers say about them.
5. If only `strips` wins, the copy it needs has to be timed on a ring first.

## What it can bring

Experts take 3.0 to 4.4 ms a layer at 192 to 384 rows on four Sparks: 120 to 175 ms of a short prompt's first token. 3 to 9% of that is 4 to 15 ms. Short prompts are common: the new turn of a conversation whose text before is in the cache.

## Cluster shapes

| Shape | Acts |
|---|---|
| One and two Sparks | no: decode steps have at most 48 rows there, and their limits are set by rows (`expert-tiles-one-spark`, `expert-tiles-two-sparks`) |
| Three | prompts whose uncached part has 129 to 204 rows |
| Four | the same from 129 to 409 rows |
| Six and more | not timed |

## Commands

```
export BASE_COMMIT=de15338cd45 BASE_FILES=moe MODEL_DIR=...   # as for expert_tiers.py
run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh
$run OUT/four.jsonl  2026-12-29-prompt-expert-tiles/prompt_tiles.py 4
$run OUT/three.jsonl 2026-12-29-prompt-expert-tiles/prompt_tiles.py 3
```
