# A faster start on one Spark

**Status: measured, 2026-12-28; taken into candidate-91 r7.** Base commit: `b4cd13b7a3b` (`exp/2026-12-28-start-check-copy`, on candidate-91 r5). Shapes measured: `tp1` (4 KiB and 64 KiB kernels) and `tp2-switched` (4 KiB kernel).

## Where a warm start spends its time

`copy-2` of `experiments/2026-12-28-start-check-copy`: 86.6 s on a node with 4 KB pages, kernels ready.

| Part | Seconds |
| --- | ---: |
| checks before anything is touched, among them the doctor twice, one after the other | 16.4 |
| old engine's guard, memory put in order, container started, vLLM imported | 12 to 13 |
| configuration and the engine process | 10.5 |
| the model without weights | 7.5 |
| the prepared experts' check and the other weights | 5.7 |
| the draft model | 2.5 |
| **memory for the expert slots, and the first 4,800 experts read into them (82 GB)** | **10.8** |
| kernels, prefetch plans, workspaces | 11 |
| CUDA graphs | 6 |
| server | 3 |

## The changes

1. **The first experts are read beside other work, until a request comes** (`expert_slots/cache.py`). `finalize_allocation` gives every first expert its slot as before and then hands the reads to a thread with a reader of its own, each layer's most used experts first. Whatever uses the slots or the staging ends the fill after the batch it is reading (64 experts, about 1 GB), and the experts not yet read give their slots up (`pause_first_fill`). A step of the start itself or graph capture only pauses it: it goes on when the start is over (`resume_first_fill`). A request ends it for good, because the request's own experts are the better guess, and they go into the free slots. It applies wherever experts are offloaded (`tp1` and `tp2-*`).
2. **The checks before a start run beside each other** (`spark_ds41f/cluster.py`): this checkout's, the kernels' and the nodes', and on each node the doctor beside the other questions. The findings and their order are the same, and every one of them still comes before the start touches a node.

The two act on different parts of a start, and `start.txt` and the engine's log time each part, so one pair of boots measures both.

## Commands

```
experiments/2026-12-28-faster-start/arm.sh NAME start warm,c1 OUTDIR
```

The base arm is the same profile at the commit before the changes. `SONAR` names a Sonar checkout. `start.txt` has the time of every line.

## Fixes caught by the GPU test gate before measurement

Running `pytest` on `test_expert_first_fill.py`, `test_expert_pool_fast_decode.py` and `test_expert_pool_optimizations.py` at `3d45fb1a292` caught two defects in `expert_slots/cache.py`:

1. `GlobalExpertSlotPool.__init__` defaulted `self.device` to `torch.device("cuda")` without an explicit index (`device.index is None`, which is also how `model.py` constructs the pool in serving), causing `torch.cuda.set_device(self.device)` on the `expert-first-fill` thread to fail with `ValueError: Expected a torch.device with a specified index or an integer, but got:cuda`. Resolved `self.device` to `torch.device("cuda", torch.cuda.current_device())` when unindexed.
2. Unit tests constructing bare `GlobalExpertSlotPool` stand-ins with `__new__` hit `AttributeError: '_first_fill'` in `allocate_slots`, `pause_first_fill`, `resume_first_fill` and `PooledLayerSlotView.run`; guarded those checks with `getattr`, and added `pause_first_fill()` at entry of `borrow_scratch` and `prepare_memory`.

With those fixes (`c7d27f923c7`), `70/70` `tests/test_restart_guards.py` host tests and `168/168` GPU kernel and direct-loader tests (`1` skipped) passed.

## Results

2026-12-28, 08:11 to 08:59 UTC. Every temperature-0 answer matched `base-1` by SHA-256 across every boot on each testbed (`12/12` `warm,c1` requests per boot, `0` errors), and `experiments/2026-12-24-saved-prompt-end/check.py` on `fast-settled` passed all `24` prompt lengths with `0` wrong answers.

### `tp1`, 4 KiB-page kernel (`sp7` / `spark-0015`, `7.0.0-1027-nvidia`)

| Boot | Arm | Kernels | `cluster start` plan (s) | `cluster start --apply` (s) | Background fill | `prose-c1` (tok/s) | `code-c1` (tok/s) | Lowest `MemAvailable` (GiB) | SHAs equal `base-1` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `warm0` | `start.json` | compiled | 11.30 | 130.88 | 4,946 / 4,946 in 7.4 s | 17.00 | 20.92 | 4.72 | yes |
| `base-1` | `copy.json` (`b4cd13b7a3b`) | ready | 15.79 | 84.59 | — | 16.92 | 20.92 | 4.72 | yes |
| `fast-1` | `start.json` | ready | 12.29 | **75.87** | 4,946 / 4,946 in 7.8 s | 17.07 | 20.99 | 4.63 | yes |
| `fast-2` | `start.json` | ready | 12.49 | **75.49** | 4,946 / 4,946 in 7.7 s | 17.01 | 20.96 | 4.68 | yes |
| `base-2` | `copy.json` (`b4cd13b7a3b`) | ready | 15.83 | 83.97 | — | 16.99 | 20.93 | 4.66 | yes |
| `fast-settled` (15 s idle after ready) | `start.json` | ready | 13.11 | **75.69** | 4,946 / 4,946 in 7.7 s | 17.04 | 20.93 | 4.74 | yes |

Warm `cluster start --apply` improved from `84.59, 83.97 s` (mean `84.28 s`) to **`75.87, 75.49, 75.69 s`** (mean **`75.68 s`, `-8.60 s` / `-10.2%`**), and read-only preflight plan time improved from `15.81 s` to `12.63 s` (`-20.1%`).

### `tp1`, 64 KiB-page kernel (`dgx4`, `7.0.0-1027-nvidia-64k` + `memory-saver 0.4.2`)

| Boot | Arm | Kernels | `cluster start` plan (s) | `cluster start --apply` (s) | Background fill | `prose-c1` (tok/s) | `code-c1` (tok/s) | Lowest `MemAvailable` (GiB) | SHAs equal `base-64k-1` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `base-64k-1` | `copy.json` (`b4cd13b7a3b`) | ready | 16.89 | 77.96 | — | 17.30 | 21.05 | 7.56 | yes |
| `fast-64k-1` | `start.json` | ready | 12.74 | **69.62** | 4,946 / 4,946 in 7.8 s | 17.29 | 20.95 | 7.62 | yes |
| `fast-64k-2` | `start.json` | ready | 12.49 | **69.35** | 4,946 / 4,946 in 7.9 s | 17.28 | 21.07 | 6.97 | yes |
| `base-64k-2` | `copy.json` (`b4cd13b7a3b`) | ready | 16.73 | 77.78 | — | 17.34 | 21.13 | 7.59 | yes |

**First starts, with an empty kernel cache** (dgx4, 29 December, candidate-91 r12 with and without `exp/2026-12-29-memory-on-one-cpu`, three starts): the fill read 5,114 of 5,114 experts in 7.8 s each time and was done before the first of the 378 kernels of the model compiled. So it takes nothing from the longest part of such a start.

*(An initial `fast-64k-1` attempt failed before readiness with `ENOSPC` because three separate 128 GiB experiment `kv_slots.bin` files had accumulated under `cache/*-kv`; removing the unused experiment `*-kv` directories freed 384 GiB and all four ABBA boots above ran cleanly.)*

Warm `cluster start --apply` on 64 KiB pages improved from `77.96, 77.78 s` (mean `77.87 s`) to **`69.62, 69.35 s`** (mean **`69.49 s`, `-8.38 s` / `-10.8%`**), and preflight plan time dropped from `16.81 s` to `12.62 s` (`-24.9%`).

### `tp2-switched`, 4 KiB-page kernel (`sp1+sp2` / `spark-0009, spark-0010`)

| Boot | Arm | Kernels | `cluster start` plan (s) | `cluster start --apply` (s) | Background fill (each rank) | `prose-c1` (tok/s) | `code-c1` (tok/s) | Lowest `MemAvailable` (GiB) | SHAs equal `base-tp2-1` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `base-tp2-1` | `tp2-switched-dev.json` (`b4cd13b7a3b`) | compiled | 12.44 | 142.46 | — | 38.47 | 51.98 | 7.33 | yes |
| `fast-tp2-1` | `tp2-switched-start.json` | compiled | 8.00 | 134.10 | 10,240 / 10,240 in 7.9 s | 38.52 | 52.15 | 7.35 | yes |
| `fast-tp2-2` | `tp2-switched-start.json` | ready | 7.61 | **74.80** | 10,240 / 10,240 in 8.1 s | 38.73 | 52.39 | 7.75 | yes |
| `base-tp2-2` | `tp2-switched-dev.json` (`b4cd13b7a3b`) | ready | 12.42 | 85.71 | — | 38.60 | 52.33 | 7.71 | yes |

On two Sparks, warm `cluster start --apply` dropped from `85.71 s` to **`74.80 s` (`-10.91 s` / `-12.7%`)**, preflight plan time dropped from `12.43 s` to `7.81 s` (`-37.2%`), all `10,240` routed experts per rank were preloaded in `7.9–8.1 s` beside startup, and `scripts/sonar_determinism.py --wide` recorded `0` token differences across all six scenarios.

**Conclusion:** Take both changes into `candidate-91` (`r7`).
