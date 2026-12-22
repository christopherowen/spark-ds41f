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

## Results (`r5`, `dgx1` & `dgx4`)

After unwrapping `with T.sblock("ws_gemm"):` in `variants.py` (`0469a442018`) so TVM ScriptCompleter accepts raw `A.data` TMA descriptor creation (`gate-up-gather-r2`):
- **Byte parity:** `0` runs with different bytes across all 4 arms (`today`, `landed`, `gather`, `pipeline`) × `10` checks × `4` heights (`512..18,432` rows), agreeing on `dgx1` and `dgx4`.
- **Cold-L2 kernel time (`us`, `dgx1`):**
  - `18,432` rows: `today = 10,193.8`, `landed = 10,224.4` (`-0.30%`), `gather = 10,808.0` (**`-5.68%`**), `pipeline = 10,984.3` (**`-7.20%`**)
  - `9,216` rows: `today = 7,170.8`, `landed = 7,138.0` (`+0.46%`), `gather = 7,996.1` (**`-10.32%`**), `pipeline = 7,652.1` (**`-6.29%`**)
  - `4,608` rows: `today = 5,261.2`, `landed = 5,248.7` (`+0.24%`), `gather = 5,595.8` (**`-5.98%`**), `pipeline = 5,393.1` (**`-2.45%`**)
  - `512` rows: `today = 4,202.2`, `landed = 4,206.3` (`-0.10%`), `gather = 4,204.3` (`-0.05%`), `pipeline = 4,204.3` (`-0.05%`)
- Why `gather` wins in isolation (`gather-load`, `+37.9%`) yet loses inside `ws_gate_up_96` (`-5.68%` to `-10.32%`): inside `ws_gate_up_96`, producer warp 0's TMA unit is already saturated streaming FP4 expert weight slabs (`B_shared`); issuing 24 TMA `gather4` descriptors for `A_shared` contends on the SM's TMA engine, whereas `today`'s `cp.async` loads `A_shared` over the LSU/L1 async-copy path in parallel with TMA weight loads. `landed` is indistinguishable from `today` within repeat spread.
- **Conclusion: drop (keep `today`).**
