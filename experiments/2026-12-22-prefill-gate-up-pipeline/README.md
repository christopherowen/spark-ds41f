# Overlapped loads in the prefill gate/up kernel

**Status: not compiled, not measured on a GPU.** Base commit: `31c4a3e2690`, on candidate-88's r4 image.

**One variable:** the schedule of the tall prefill gate/up kernel. The arithmetic is the same.

## Why

Gate/up is about a fifth of prefill kernel time: 10.6 ms a layer on a full 18,432-token chunk.

Today's kernel (`moe_ws_gate_up_fused_96`) launches one CTA per 96-row, 384-column tile. Its loads stop in two places:

- each K step waits for its activation copies to land before the next step's are issued;
- nothing loads while a tile runs its epilogue, or while the next tile starts up.

## Change

`gate_up_pipeline.py` keeps one CTA resident on each SM. It claims tiles from a shared counter and starts loading the next tile while the last one's epilogue runs. A stage is handed over by the hardware when its copies land, so the producers never stop to wait and both stages can be loading at once. The epilogue moves from all 384 threads to the 256 consumers.

It keeps today's two stages. A third would need 128 KiB of shared memory, and a block may have 99 KiB.

Production code is untouched: the bundle mounts the kernel into the r4 image.

## Arms

| Arm | What it is |
|---|---|
| `today` | the kernel the serving plan declares |
| `pipeline` | the new schedule |

## Risks

- **The gain may be zero.** By our estimate this pass already reads memory near the attainable rate. Overlap only recovers time in which memory sits idle, which we put at 4 to 7%.
- The producers keep the 40 registers they have today and now hold the tile state too. The script counts spill instructions if the image has `cuobjdump`.
- Tiles are claimed in plain order, without today's swizzle over three-tile panels. This can change how often the L2 is hit.
- In serving, the shared experts overlap this pass. A resident kernel holds its SMs until the end, so a win here still needs a serving run.

## To run

`kernel.json` runs the bundle on dgx1 and dgx4. It needs no build.

**Pass:** every run writes the same bytes as `today`, and `pipeline` is at least 10% faster at 18,432 rows on both nodes. That is worth about 2% of prefill. Otherwise drop it.

## Results (`r5`, `dgx1` & `dgx4`)

- Initial 4-stage run (`gate-up-pipeline`) failed launch with `169,216` bytes dynamic shared memory (`> 99 KiB` GB10 block limit).
- 2-stage resident run (`gate-up-pipeline-r2`): `0` byte differences at all row counts (`512..18,432`), but slower than `today` due to persistent plain-order tile claiming vs 3-tile panel swizzle:
  - `18,432` rows: `today = 10,137.3 us`, `pipeline = 10,939.1 us` (**`-7.33%`**)
  - `9,216` rows: `today = 7,243.5 us`, `pipeline = 7,771.9 us` (**`-6.80%`**)
  - `4,608` rows: `today = 5,409.4 us`, `pipeline = 5,557.0 us` (**`-2.66%`**)
  - `512` rows: `today = 4,262.6 us`, `pipeline = 4,265.7 us` (`-0.07%`)
- **Conclusion: drop.**
