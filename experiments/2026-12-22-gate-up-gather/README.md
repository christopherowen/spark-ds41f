# Gather loads in the prefill gate/up kernel

**Status: not compiled, not measured on a GPU.** Base commit: `31c4a3e2690`, on candidate-88's r4 image. Run [the gather check](../2026-12-22-gather-load-check/README.md) first.

**One variable:** how a tile's activation rows are loaded. The rest is today's kernel, line for line.

## Why

Gate/up is about a fifth of prefill kernel time. Its producers issue a K step's activation copies and then wait for them to land. While they wait they cannot start the next step, so only one step loads at a time even when the other stage is free. A deeper queue is not possible: a third stage does not fit in shared memory.

If the hardware hands a stage over when its loads land, the producers need not wait, and both stages can be loading.

## Arms

| Arm | What it is |
|---|---|
| `today` | the kernel the serving plan declares |
| `landed` | today's 768 copies a step, handed over by the hardware when they land |
| `gather` | 24 gathers of four rows a step instead, handed over the same way |
| `pipeline` | the resident kernel of [the overlapped-load test](../2026-12-22-prefill-gate-up-pipeline/README.md) |

`landed` separates the two effects. If `gather` only matches it, the gain is the overlap and not the instruction.

## Change

`variants.py` builds `landed` and `gather` from the image's own kernel source with a few text edits. It stops if an edit does not match exactly once, so it cannot quietly test something else. Production code is untouched.

An empty tile row loads row 0 instead of being filled with zeros. Its scale is still zero and no output is written for it.

## Risks

- **The gain is small at best.** We estimate that memory sits idle for 4 to 7% of this pass, which is about 1% of prefill. Gather, overlap and the resident kernel recover the same idle time, so their gains do not add up.
- A wrong barrier count shows up as a hang or as wrong bytes that come and go. Each arm is compared ten times a size.
- In serving, the shared experts overlap this pass, so a win here still needs a serving run.

## To run

`kernel.json` runs the bundle on dgx1 and dgx4. It needs no build.

**Pass:** the same bytes as `today` in every run, faster than `today` at 18,432 rows on both nodes by more than the spread of the repeats, and no slower at the smaller sizes. If `landed` and `gather` are level, take `landed`: it is a three-line change.
