# Prefetch requests released by landed data

**Status: measured on `dgx1` and `dgx4` (2026-12-23), not taken.** Base commit: `efa7e9a3a45` (`spark-ds41f:exp-candidate-88-performance-r7`).

**One variable:** what releases the next L2 prefetch request. Today it is a 200 ns timer. Here it is the arrival of earlier data.

## Why

The prefetch kernel asks for weights in 64 KiB requests and waits 200 ns after each. It cannot see whether the data has arrived.

- **One issuing block was too slow for one window.** Until r11k a 12 MB fill took 58 µs, 207 GB/s, and the FFN window [ended late](../2026-11-18-ffn-prefetch-pace/README.md).
- **Four blocks probably ask too fast.** Since r11k (`489e71f5849`) the kernel uses the four blocks the settings name. Its docstring gives 29 µs for 12 MiB. That is about 430 GB/s, and the routed experts' stream reaches 266.6 GB/s, so requests must queue at the memory.
- **A queue hurts the kernels beside the fill.** On c61-r14 an unpaced two-block fill stretched WO-A from 29.8 to 65.6 µs a layer (`TODO.md`).

A timer has to be tuned for each window and row count. Feedback would hold the queue at a fixed length instead.

## Change

`prefetch_gated.py` is today's kernel with a probe after each request: a 16-byte bulk copy of the request's last bytes into shared memory, which signals a barrier when it lands. Each block keeps at most N probes in flight and issues its next request when the oldest has landed. Request size, order, blocks and cache policy stay the same. It writes no global memory, so outputs cannot change.

Production code is untouched.

## Arms

| Arm | What it is |
|---|---|
| `none` | no prefetch |
| `landed` | the window's bytes are in L2 before the clock starts: the most any pacing could give |
| `timer` | today: four blocks, 200 ns |
| `timer-again` | the same, for the noise |
| `timer-1-block` | one block, as before r11k |
| `gated-1`, `gated-2`, `gated-4` | four blocks with 1, 2 or 4 probes each: 256 KiB, 512 KiB or 1 MiB in flight |

## What the bench times

`bench.py` runs the WO window on one GPU from a cold L2. The prefetch is on the side stream. The main stream runs a stand-in for the sparse-MLA kernels, then the image's own WO-A and WO-B at TP4 rank shapes. The stand-in is a chain of dependent loads that takes 8 or 40 µs alone. Row counts are 1, 6, 16 and 32, with the promoted window sizes (15 MB, and 10 MB at 32 rows).

It prints one JSON line a case:

- `fill`: how long each prefetch kernel runs, and how long WO takes right after it. If `after` for a gated arm is well above `landed_us`, its probes land before the data they stand for, and the idea fails here.
- `window`: the main stream's time an arm, and its parts.
- `rule`: the verdict below.

## Prediction

A small gain: 1 to 2 µs a layer in the 8 µs cells, from WO-A, and none in the 40 µs cells. Over 40 layers that is at most 0.3% of a one-stream step. `landed` against `timer` shows the real headroom. If that gap is under 1%, stop: no pacing can help this window.

## Rule, fixed before the first run

A gated arm passes when, on both nodes, it is:

1. at least 1% faster than `timer` over the eight cells, and by at least twice the `timer-again` difference;
2. slower than `timer` in no cell, in the whole chain or in WO-A alone, by more than 0.5 µs and more than 1% or the worst repeat;
3. faster than `timer-1-block`. Otherwise the block count is the lever, not the probes.

If several pass, take the one with the fewest probes. If none passes, keep the timer.

The exit status is not this verdict. It is 0 when every output matched and the bench was valid, 1 when bytes differ, and 2 when a `validity` line is false. An exit of 2 says nothing about the idea.

## Risks

- **Probes may overtake requests.** The manual does not order a prefetch and a later copy. The `fill` case checks it.
- **The kernel stays resident longer.** It holds four blocks and a little shared memory until the data lands, not until it is requested. A kernel beside it that needs a whole SM could wait.
- **A barrier mistake would hang.** The wait traps after 5 ms instead, which fails the run with a CUDA error.

**Not covered:** the FFN and NEXT windows, which run beside all-reduces and network traffic; the direct-to-network form of WO-B; and graph replay. A pass here needs a two-boot serving run before anything changes.

## Checked without a GPU

- The issue loop, compiled as host C++ against a model of the barrier: it issues exactly today's requests, once each, never more than N in flight, and none is left at exit. Three deliberately broken versions were caught.
- The bench's control flow and its rule, on a fake device: no difference, a real gain, and one corrupted output.
- `lab.py run --dry-run` and `kernel-local --dry-run`.

The kernels themselves have never been compiled. A compile error on the first run is possible.

## To run

`kernel.json` runs the bundle on dgx1 and dgx4 and stops serving first. It needs no build. The usual hold rules apply.

- The lab reads specs from the node's checkout, and `candidate queue` takes only specs that are on `origin/main`. Merge this branch first, or cherry-pick its one commit onto the branch the nodes run.
- If a newer candidate-88 build is serving, change `image` in the bundle's `candidate.json` to it. The bench stops if that image's prefetch settings differ from the ones above.
- Each node's lines are in `~/spark-lab/results/prefetch-probe-gating-r1/probe-gating-<node>/output.txt`.

## Results

Measured on `2026-12-23` across `dgx1` (`48.8 °C` post-cooling) and `dgx4` (`37.8 °C` post-cooling) with the serving engine stopped, running `python3 scripts/lab.py kernel-local ~/spark-lab/bundles/prefetch-probe-gating-r1/probe-gating --out ~/spark-lab/results/prefetch-probe-gating-r1/probe-gating-<node>` on `spark-ds41f:exp-candidate-88-performance-r7`.

All validity checks passed on both nodes (`cold >= 1.2x landed`, `timer` faster than `none`, `7 / 8825` late samples `< 10%`), and byte parity was exact (`samples_with_different_bytes: {}`).

| Node | Arm | Mean chain vs `timer` | Saved / layer (µs) | Saved / 40-layer step (µs) | Slower cells vs `timer` | Pre-registered rule |
|---|---|---:|---:|---:|---|---|
| `dgx1` | `timer-again` | `+0.07%` | — | — | none | noise floor |
| `dgx1` | `timer-1-block` | `+0.23%` | — | — | `1, 6` rows | reference |
| `dgx1` | `gated-1` | `+2.80%` | `-3.09` | `-123.4` | `1r/8µs, 1r/40µs, 6r/8µs, 6r/40µs, 16r/8µs` | **failed** |
| `dgx1` | `gated-2` | `+6.08%` | `-6.55` | `-261.8` | `1r/8µs, 1r/40µs, 6r/8µs, 6r/40µs, 16r/40µs` | **failed** |
| `dgx1` | `gated-4` | `+3.51%` | `-3.67` | `-146.7` | `1r/8µs, 1r/40µs, 6r/8µs, 6r/40µs` | **failed** |
| `dgx4` | `timer-again` | `+0.15%` | — | — | none | noise floor |
| `dgx4` | `timer-1-block` | `-3.71%` | — | — | `1r/8µs, 6r/8µs` | reference |
| `dgx4` | `gated-1` | `+0.53%` | `-0.41` | `-16.6` | `1r/8µs, 1r/40µs, 6r/8µs, 16r/8µs, wo_a 1r/8µs` | **failed** |
| `dgx4` | `gated-2` | `+2.32%` | `-2.82` | `-112.6` | `1r/8µs, 1r/40µs, 6r/8µs, 6r/40µs` | **failed** |
| `dgx4` | `gated-4` | `+3.53%` | `-3.71` | `-148.5` | `1r/8µs, 1r/40µs, 6r/8µs, 6r/40µs` | **failed** |

### Conclusion

- The `fill` diagnostic confirmed that `cp.async.bulk` + `mbarrier` probes do wait for real DRAM fill (`after = 43.3–43.6 µs`, matching or beating `landed_us = 54.3 µs`), and at `32` rows `gated-1` shortened the chain (`-8.78%` / `-3.02%` on `dgx1`, `-9.09%` / `-3.54%` on `dgx4`).
- However, keeping four probe-gated blocks resident until DRAM data lands (`fill = 54.6–63.6 µs` vs `33.4–33.5 µs` for `timer`) slows the concurrent latency-bound `walk` stand-in (`68 µs → 82–93 µs`) on `1`- and `6`-row decode steps (`+4.3%..+15.0%` slower chains across both nodes), failing rules 1 and 2 on every gated arm.
- **Decision:** Keep the 4-block 200 ns timer L2 prefetch; do not adopt probe gating.
