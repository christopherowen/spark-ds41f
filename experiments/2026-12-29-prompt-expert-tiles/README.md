# Expert tiles of a short prompt on three and four Sparks

Status: timed twice on 29 December 2026, no source is changed. 96-row tiles that write all columns at once (`whole`) do **not** meet the rule: the repeat does not confirm them beside decode rows. The same tiles in four column strips
gain in a step that holds a prompt alone, on four Sparks from 258 rows on: 83 to 309 us a layer before the copy they need. That is the change to build next. Base commit: `27efa145f7f`
(`exp/2026-12-29-kernel-limits-for-candidate-91`).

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

## Result

Per cent faster than the served 16-row tiles, weights from memory, layer 20 with recorded routes; positive is faster. Run 2 on dgx1, 06:17 to 06:20 UTC (`runs/again-*`), is the repeat, at more sizes. Three texts, two mixed steps, one decode step.
**Every arm wrote the same bytes in every case,** decode rows included. The control (the served kernels against themselves) reads within 1.1%, one case -2.0%. "Tiles saved" is how many fewer tiles the text needs with 96 rows.

| Sparks | Rows | Run | Tiles saved, text | `whole`, text | us a layer | `whole`, mixed | decode rows | `strips`, text | us a layer | `strips`, mixed | decode rows |
|---|---:|---:|---:|---|---:|---|---:|---|---:|---|---:|
| Four | 144 | 1 | 15% | -0.6, -0.7, -0.1 | -12 | -2.2, -1.4 | -4.3 | -0.2, +0.2, +0.6 | +11 | -0.8, -0.8 | -3.8 |
| Four | 192 | 1 | 19% | -0.5, +2.3, +0.5 | +19 | -0.9, -2.4 | -4.5 | +1.4, +2.1, +2.1 | +27 | -2.6, -0.6 | -3.1 |
| Four | 258 | 1 | 22% | +1.2, +2.3, +3.1 | +74 | -1.9, -0.2 | -3.8 | +3.6, +1.8, +6.5 | +131 | -1.1, +0.0 | -2.9 |
| Four | 324 | 1 | 23% | +2.1, +3.1, +4.1 | +86 | +0.3, -1.1 | -3.6 | +4.2, +5.2, +4.8 | +166 | +2.2, +0.6 | -1.4 |
| Four | 336 | 2 | 23% | -0.1, +0.2, +0.5 | +17 | +1.7, +0.8 | -3.6 | +2.3, +2.4, +3.1 | +83 | -0.4, +0.1 | -3.5 |
| Four | 348 | 2 | 24% | +0.1, +1.0, +0.8 | +60 | -2.0, -1.0 | -2.8 | +4.5, +3.3, +2.9 | +153 | +0.2, +0.1 | -1.1 |
| Four | 360 | 2 | 24% | +2.8, +3.5, +1.1 | +88 | -1.4, -2.0 | -3.8 | +4.0, +4.5, +3.4 | +165 | -0.6, -0.7 | -0.9 |
| Four | 372 | 2 | 25% | +0.3, +0.2, +2.4 | +43 | -1.5, +1.0 | -0.5 | +2.4, +5.7, +4.7 | +194 | -1.0, +2.4 | -2.9 |
| Four | 384 | 1 | 25% | +5.7, +4.1, +3.8 | +193 | +0.1, +0.0 | +0.4 | +6.7, +8.1, +8.1 | +291 | +2.0, +1.9 | -1.7 |
| Four | 384 | 2 | 25% | -0.1, +1.8, +2.1 | +63 | -2.2, +0.8 | -1.6 | +2.7, +5.0, +5.3 | +166 | -0.4, +0.5 | -2.7 |
| Four | 396 | 2 | 26% | +3.9, +2.3, +2.5 | +142 | -1.9, +0.2 | -2.9 | +3.6, +6.8, +7.0 | +237 | -0.8, +0.9 | -3.0 |
| Four | 408 | 1 | 26% | +3.8, +5.6, +2.7 | +173 | +3.6, +0.2 | +0.3 | +5.5, +6.6, +10.2 | +309 | +2.6, +2.4 | -1.6 |
| Four | 409 | 2 | 26% | +2.1, +3.8, +5.0 | +167 | -2.8, +0.6 | -1.8 | +6.7, +7.3, +7.3 | +291 | +2.2, +3.4 | -0.9 |
| Three | 144 | 1 | 15% | +0.4, +0.8, +2.3 | +46 | -0.4, +1.2 | -2.9 | +0.6, +1.0, +1.4 | +36 | -0.6, +1.3 | -3.5 |
| Three | 168 | 2 | 15% | -1.2, -0.2, +3.2 | +6 | -1.2, -0.7 | +0.3 | -1.1, +1.6, +1.4 | +52 | -1.7, -0.9 | -3.2 |
| Three | 180 | 2 | 17% | -0.3, +1.1, +1.6 | +29 | +0.2, +1.6 | -4.2 | +0.4, +1.7, +2.3 | +46 | -1.4, +0.2 | -4.1 |
| Three | 192 | 1 | 19% | +2.3, +3.1, +4.7 | +125 | -0.1, +1.8 | -1.7 | +2.4, +3.5, +4.1 | +113 | +0.4, +0.9 | -2.5 |
| Three | 192 | 2 | 19% | +0.7, +1.8, +2.5 | +58 | -0.9, +1.0 | -0.8 | +1.0, +3.4, +3.5 | +86 | -2.8, -0.7 | -2.8 |
| Three | 198 | 2 | 19% | -1.2, +1.9, +3.1 | +58 | -0.4, -0.9 | -3.1 | +1.0, +2.0, +3.6 | +83 | -0.7, -0.9 | -4.9 |
| Three | 204 | 1 | 20% | +2.7, +3.2, +3.6 | +97 | -0.1, +1.1 | +0.1 | +2.4, +5.2, +5.5 | +155 | +3.0, +1.2 | +0.5 |
| Three | 204 | 2 | 20% | +0.3, +1.9, +4.0 | +64 | +0.4, -1.5 | +0.1 | -1.3, +1.0, +4.1 | +65 | -1.3, -2.2 | -3.2 |

1. **`whole` is out by point 4 of the rule.** In run 1 it held at 384 and 408 rows on four Sparks. In run 2 a mixed step loses 0.9 to 2.8% at most sizes, and text gains only a third as much at 384 rows (half as much at 192 on three).
2. **The gain is the tiles saved.** Running text needs a fifth to a quarter fewer tiles and gains. Beside decode rows, half of the step has little to save; a decode step saves 1 to 6% of its tiles and mostly loses, up to 4.9%.
3. **`strips` is better than `whole` on text.** On four Sparks from 258 rows on, all 33 texts of both runs gain, 1.8 to 10.2%. Its scratch stays at 6 MB.
4. **Three Sparks gain less:** +0.4 to +5.5% on text from 180 rows, and one text of 204 rows lost 1.3% in run 2. Not enough to build there on its own.

## What to build

The step's make-up is known before it is launched: whether it holds one prompt chunk and no decode row. The choice by `cudagraph_runtime_mode` above does not tell a mixed step from a prompt alone, so it is not enough.

- **Four Sparks, 258 to 409 rows, a prompt chunk with no decode row beside it: the 96-row tiles in strips.** Everything else keeps its kernels.
- The strips' sums need the copy into the network's buffer, up to 4 MiB a layer. The gain must be larger than that copy, which has to be timed on a ring (point 5 of the rule).
- A unit test must compare both tiles bit by bit at 258, 384 and 409 rows, and a step with one decode row must take the served ones.

## What it can bring

Experts take 3.0 to 4.4 ms a layer at 192 to 384 rows on four Sparks: 60 to 90 ms of a short prompt's first token in layers 0 to 19. Over these 20 layers the gains of `strips` above are 1.7 to 6.2 ms from 258 rows on, less the copy. Layers 20 to 39 see only a prompt's last 128 rows (`replay_window`) and gain nothing. An earlier version counted 40 layers, twice as much. Short prompts are common: the new turn of a conversation whose text before is in the cache.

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
