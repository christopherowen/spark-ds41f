# 2026-12-21 — Per-device high-priority `shared_experts` overlap stream caching

## Root Cause, Hypothesis & One Changed Variable

- **Base commit:** `2c80ef365df279d6ff1df3d0dfab5a9c454562dd` (`2026-12-21-spark-ds41f-1221` + doctor gate check; `experiments/2026-12-21-engram-decode-ring/` `_reader.c` change reverted so this candidate alters strictly one runtime variable over `1221`).
- **Measured commit & image:** `3dbe013ec354a311f6ff17b2221fea4fce00bcad`, `spark-ds41f:exp-shared-experts-stream-r2` (`sha256:3a26277f69de1d274e8d4986f775e84db0b235377720d739cf63cf32b8f9176f`), `tp4-ring` (`dgx1..dgx4`).
- **Root cause of the `1221` closed-loop multi-stream decode regression (`c8..c32`, `poisson`, `stall-23/31`):**
  - Comparing `manifests/suites/2026-12-09-spark-ds41f-1209-tp4-c32/c32.json` (`375.52 tok/s`, `5.79 steps/s`, `64.88 output_tokens/step`) with `manifests/suites/2026-12-21-spark-ds41f-1221-tp4-c32/c32.json` (`288.60 tok/s`, `4.47 steps/s`, `64.63 output_tokens/step`) showed identical speculative draft acceptance and tokens/step; `100%` of the throughput loss came from step rate (`ttft p50: 548 ms -> 818 ms`), with the same step-rate loss visible at `c8` (`-7.7%`), `c16` (`-14.0%`), `c24` (`-19.7%`), `c32-sampled` (`-23.4%`), and `poisson` / `poisson-c32`.
  - Commit `bd8f30cc612` added `_se._stream = torch.cuda.Stream(device=_se_stream.device, priority=-1)` inside `DeepseekV4MoE._init_fused_moe_experts` (`packages/spark_ds41/spark_ds41/model/moe.py`), requesting a pooled `priority=-1` stream on each of 41 `DeepseekV4MoE` layers (`40` target + `1` draft) and fanning `_se._stream` out across all **32 hardware `cudaStream_t` handles** in PyTorch's `priority=-1` stream pool (`kStreamsPerPool = 32`).
  - Pure decode steps replay captured `FULL` CUDA graphs (zero runtime allocations), and pure cold prefill steps (`> 256` rows) bypass `_se._stream` (`SharedExperts` auxiliary-stream overlap upper limit is `256` rows), leaving `engine grid` and cold `prefill` (`32K..1M`) unaffected.
  - In closed-loop Sonar (`c8..c32`, `poisson`), whenever a stream finishes its 256-token reply and a new prompt joins the active decode/speculative-verification batch (`<= 256` rows), the mixed prefill+decode step executes eagerly with `SharedExperts` active on `_se._stream` (`record_stream` on both `main_stream` and `_se._stream`):
    1. `CUDACachingAllocator` keys `BlockPool` free-block lookups by `(device, stream, size)` in **both** `small_pool` (`< 1 MiB` / `< 103` rows, hit at `c8..c16`) and `large_pool` (`>= 1 MiB` / `103..256` rows, hit at `c24..c32`), so buffers freed on layer `L`'s stream handle cannot be reused by layer `L+1`'s distinct stream handle (`129` allocator segments / `2.32 GiB` reserved across `96..104` rows under 32 streams vs `6` segments / `0.27 GiB` under 1 stream; see `results/ses-r2-103row-bracket.json`).
    2. On every eager `malloc`, `process_events()` polls pending cross-stream `cudaEventQuery` queues across the 32 distinct `_se._stream` handles, and across 4 ranks with 80 `roce_direct` collective barriers per step, per-layer host launch gaps and arrival skew inflated every mixed replacement-join step by `~60–84 ms` even at `C8` (`~65` total rows, well below `103`).
- **One changed variable:** `packages/spark_ds41/spark_ds41/model/moe.py`
  - Cache a single `torch.cuda.Stream(device=dev, priority=-1)` per CUDA device (`_SHARED_EXPERTS_HI_STREAMS` / `_shared_experts_high_priority_stream`) and bind that single stream handle across all `DeepseekV4MoE` layers on the device.
- **Quality / numerical impact:** 0-ULP bit-exact (CUDA stream handle reuse only; `results/determinism-b1.jsonl` `6/6` wide scenarios `0` token diffs, `0` logprob diffs, `reference_sha256 = 7b4a6554e315fd92bba9e77981426dc16cddf35712447911e6445b302dce947f`).

## Mechanism Verification (`results/ses-r2-103row-bracket.json`, `results/live-replacement-diag-ses-r2.json`)

- **In-container stream & allocator probe:** `distinct_shared_expert_cuda_streams_for_41_layers = 1` (down from `32`); peak `CUDACachingAllocator` reservation across `96, 102, 103, 104` rows dropped from `2.32 GiB` (`129` segments) to `0.27 GiB` (`6` segments).
- **Live replacement-join latency (`settled decode + 1 joining ~22-token prompt`):**

| Load | Settled ITL (`32` streams -> `1` stream) | Eager-join ITL spike (`32` streams -> `1` stream) | Replacement TTFT (`32` streams -> `1` stream) |
| --- | ---: | ---: | ---: |
| **`C8`** (`7` settled + `1` join, `~65` rows) | `53.4 ms` -> `52.0 ms` | **`188.2 ms` -> `108.5 ms` (`-79.7 ms` / `-42.4%`)** | **`294.2 ms` -> `213.0 ms` (`-27.6%`)** |
| **`C16`** (`15` settled + `1` join) | `70.1 ms` -> `71.1 ms` | **`213.7 ms` -> `130.1 ms` (`-83.6 ms` / `-39.1%`)** | **`378.6 ms` -> `273.5 ms` (`-27.7%`)** |
| **`C32`** (`31` settled + `1` join) | `81.4 ms` -> `72.9 ms` | **`211.0 ms` -> `153.2 ms` (`-57.8 ms` / `-27.4%`)** | **`409.1 ms` -> `344.5 ms` (`-15.8%`)** |

## 2-Boot `tp4-ring` Results (`results/b1-*`, `results/b2-*`, `results/table-vs-*.txt`)

Exact commands (`CFG=experiments/2026-12-21-shared-experts-stream/tp4-dev.json`):
```sh
bin/spark --cluster-config "$CFG" bench --suite c32 --label ses-r2-tp4-ring-b{1,2} --output "$OUT/b{1,2}-c32" --cool-below 49 --cool-timeout 900
bin/spark --cluster-config "$CFG" bench --suite single-stream --label ses-r2-tp4-ring-b{1,2} --output "$OUT/b{1,2}-single-stream" --cool-below 49 --cool-timeout 900
bin/spark --cluster-config "$CFG" bench --suite sampled --label ses-r2-tp4-ring-b{1,2} --output "$OUT/b{1,2}-sampled" --cool-below 49 --cool-timeout 900
bin/spark --cluster-config "$CFG" bench --suite release --label ses-r2-tp4-ring-b{1,2} --output "$OUT/b{1,2}-release" [--corpus "$OUT/b1-release/model.json.gz"] --cool-below 49 --cool-timeout 900
```

| Suite / Metric | `1209` (`tp4-ring`) | `1221` (`tp4-ring`) | Boot 1 (`b1`) | Boot 2 (`b2`) | 2-Boot Verdict vs `1221` (`table-vs-1221-*.txt`) | 2-Boot Verdict vs `1209` (`table-vs-1209-*.txt`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **`single-stream` `c1` (greedy, tok/s)** | `90.06` | `90.05` | **`90.78 ± 2.66`** | **`90.72 ± 2.70`** | **`better`** (`paired +0.47% ± 0.19%`, `Qualification passed`) | **`same`** (`paired +0.77% ± 1.49%`, `Qualification passed`) |
| **`release` `c8` (greedy, tok/s)** | `215.10` | `198.58` | **`218.22 ± 1.41`** | *`~218.6` (8/10 win; see notes)* | **`+9.89%` (`b1`)** | **`+1.45%` (`b1`)** |
| **`release` `c16` (greedy, tok/s)** | `282.14` | `242.66` | **`287.30 ± 1.49`** | **`287.86 ± 1.56`** | **`better`** (`paired +16.85% ± 0.43%`, `window +18.6%`) | **`better`** (`+1.93%`) |
| **`c32` `c24` (greedy, tok/s)** | `330.81` | `265.52` | **`335.23 ± 2.43`** | **`334.98 ± 1.91`** | **`better`** (`+26.2%`, `Qualification passed`) | **`better`** (`+1.30%`) |
| **`c32` `c32` (greedy, tok/s)** | `375.52` | `288.60` | **`380.81 ± 2.22`** | **`381.67 ± 1.60`** | **`better`** (`+32.1%`, `Qualification passed`) | **`better`** (`+1.52%`) |
| **`sampled` `c1` (`T=1.0`, tok/s)** | `88.51` | `85.89` | **`87.10 ± 2.47`** | **`87.09 ± 2.51`** | **`better`** (`paired +1.01% ± 0.24%`, `Qualification passed`) | **`same`** (`paired -2.32% ± 3.54%`, `Qualification passed`) |
| **`sampled` `c8` (`T=1.0`, tok/s)** | `210.99` | `194.47` | **`212.27 ± 2.03`** | **`212.54 ± 1.73`** | **`better`** (`paired +8.35% ± 0.68%`, `window +9.15%`, `Qualification passed`) | **`same`** (`paired +0.22% ± 1.72%`, `window +0.60%`, `Qualification passed`) |
| **`sampled` `c16` (`T=1.0`, tok/s)** | `277.28` | `235.90` | **`279.57 ± 2.16`** | **`279.15 ± 2.41`** | **`better`** (`paired +17.37% ± 0.53%`, `window +18.51%`, `Qualification passed`) | **`same`** (`paired +0.65% ± 1.71%`, `window +0.82%`, `Qualification passed`) |
| **`c32` `c32-sampled` (`T=1.0`, tok/s)** | `370.57` | `283.77` | **`372.86 ± 1.35`** | **`373.67 ± 1.66`** | **`better`** (`+31.5%`, `Qualification passed`) | **`better`** (`+0.73%`) |
| **`release` `grid` (20 shapes geomean)** | — | `1221` ref | **`-0.57%` (`b2`)** | **`-0.57% ± 0.07%`** | **`better`** | **`better`** |
| **`release` `prefill` `32K / 131K / 1M` (tok/s)** | `9.70k / 10.22k / 9.67k` | `14.06k / 15.23k / 14.23k` | **`14.72k / 15.36k / 14.28k`** | *(halted in `c8`)* | **`same` / preserved** | **`+51.7% / +50.3% / +47.7%` `better`** |

## All Runs, Errors & Memory Observations (Zero Discarded Runs)

- **`b1-c32-partial-ssh-drop/`:** Preserved untouched; client SSH broken pipe during `stall-23` after `c32`, `c24`, `c32-sampled`, `poisson-c32` succeeded (`min MemAvailable = 13.21 GiB` on `dgx1`, `15.41–15.82 GiB` on `dgx2..4`).
- **`b1-c32/`, `b1-single-stream/`, `b1-sampled/`:** All steps `exit=0` (`min MemAvailable = 13.27 GiB` on `dgx1`).
- **`b1-release/`:** `model`, `grid`, `c16` (`287.30`), `c8` (`218.22`), `poisson` (`180.11`), `stall-11`, `stall-15`, `prefill` (`32K..1M`) all `exit=0`; `stall-3` completed `2/3` probe repeats (`failed: 1`, `exit=1`; `min MemAvailable = 12.22 GiB` on `dgx1`, `15.25–15.59 GiB` on `dgx2..4`).
- **`b2-c32/`, `b2-single-stream/`, `b2-sampled/`:** All steps `exit=0` (`min MemAvailable = 13.3–14.38 GiB` on `dgx1`, `16.16–16.97 GiB` on `dgx2..4`, `0.0` ms thermal slowdown). `sonar_table.py` passed strictly (`exit=0`) on `c32`, `sampled` (`c8` included), and `single-stream` against `1221`, and on `sampled` and `single-stream` against `1209` (on `c32` vs `1209`, decode passed across all loads while `stall-23/31` `prefill 131,072 tok/s under decode` reflects `1221`'s intentional 8-segment SP layer-preemption trade-off that cut `during_p90` by `-76%`, identical to `1221` within `0.3%`).
- **`b2-release/`:** Completed `model` (`outputs_sha256 = edcd1f66a2b7...`), `grid` (`-0.57% ± 0.07%`), and `c16` (`287.86 ± 1.56 tok/s`, `exit=0`), and ran 8/10 windows of greedy `c8` at `217.1–219.5 tok/s` (`MemAvailable = 8.94 GiB` on `dgx1` after `model` `prompt_logprobs` scoring; `14.76–15.07 GiB` on `dgx2..4`). At `2026-12-22T10:20:21Z`, a concurrent external SSH session (`session-17350`) allocated `6.23 GiB` on `dgx1` for 6 seconds (`8.94 -> 2.71 GiB`), tripping `spark-memguard`'s `3.0 GiB` floor by `4.2 MiB` (`/var/log/spark-memguard/spark-ds41f-20261222T102027Z`).

## Conclusion

**Promote into `candidate-88`.** Caching one high-priority `shared_experts` stream per CUDA device (`_SHARED_EXPERTS_HI_STREAMS`) eliminates the 41-layer / 32-handle stream fan-out and **recovers `c8` (`+9.2%` sampled 2-boot `Qualification passed`, `+9.9%` greedy) as well as `c16` (`+18.5%`), `c24` (`+26.2%`), and `c32` (`+32.1%`)** to parity/above `1209` while preserving 0-ULP determinism and all `1221` prefill and stall-latency gains. No bisect between `r11e` and `r13z8` is needed.
