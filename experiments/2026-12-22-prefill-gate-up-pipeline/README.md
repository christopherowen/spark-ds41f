# Overlapped loads in the prefill gate/up kernel

**Status: not compiled, not measured on a GPU.** Base commit: `31c4a3e2690`, on candidate-88's r4 image.

**One variable:** the schedule of the tall prefill gate/up kernel. The arithmetic is the same.

## Why

Gate/up is about a fifth of prefill kernel time: 10.6 ms a layer on a full 18,432-token chunk.

Today's kernel (`moe_ws_gate_up_fused_96`) launches one CTA per 96-row, 384-column tile. Its loads stop in two places:

- each K step waits for its activation copies to land before the next step's are issued;
- nothing loads while a tile runs its epilogue, or while the next tile starts up.

## Change

`gate_up_pipeline.py` keeps one CTA resident on each SM. It claims tiles from a shared counter, has two K steps of activation copies in flight across four stages, and starts loading the next tile while the last one's epilogue runs. The epilogue moves from all 384 threads to the 256 consumers.

Production code is untouched: the bundle mounts the kernel into the r4 image.

## Arms

| Arm | What it is |
|---|---|
| `today` | the kernel the serving plan declares, two stages |
| `stages4` | the same kernel with four stages |
| `pipeline` | the new schedule, four stages |

`stages4` shows whether a deeper queue is enough on its own. It would be a one-argument change.

## Risks

- **The gain may be zero.** By our estimate this pass already reads memory near the attainable rate. Overlap only recovers time in which memory sits idle, which we put at 4 to 7%.
- Four stages take about 170 KB of shared memory an SM.
- The producers keep the 40 registers they have today and now hold the tile state too. The script counts spill instructions if the image has `cuobjdump`.
- Tiles are claimed in plain order, without today's swizzle over three-tile panels. This can change how often the L2 is hit.
- In serving, the shared experts overlap this pass. A resident kernel holds its SMs until the end, so a win here still needs a serving run.

## To run

`kernel.json` runs the bundle on dgx1 and dgx4. It needs no build.

**Pass:** every run writes the same bytes as `today`, and `pipeline` or `stages4` is at least 10% faster at 18,432 rows on both nodes. That is worth about 2% of prefill. Otherwise drop it.
