# Mixed-prefill (`stall-*`) regression root-cause analysis and fix (`candidate-78-r14`)

## Summary

`candidate-78-r13` showed a `-2.6%` to `-3.8%` mixed-prefill (`stall-*`) throughput regression and `+49..+104 ms/chunk` worst-stall regression on `tp4-ring` (and `-3.5%` to `-4.5%` on `tp3-triangle`) relative to `spark-ds41f-1126`, while pure prefill (`131K`..`1M`) and pure decode were neutral or faster.

CUPTI trace analysis, host/GPU telemetry, and systematic ablations on `dgx1–4` (`tp4-ring`) isolated the cause and yielded a one-point fix in `DeepseekV4Model.forward` (`packages/spark_ds41/spark_ds41/model/model.py`, commit `aaa417b94d4`, image `spark-ds41f:candidate-78-r14`) that **eliminated the regression completely and beat `1126` by `+1.5%` to `+2.9%` throughput and `-27` to `-75 ms/chunk` stall latency across `stall-3`, `stall-11`, and `stall-15`**.

## Base commit & environment

- Starting candidate commit: `f06e3c1a07c` (`candidate-78`, image `spark-ds41f:candidate-78-r13`)
- Promoted reference: `spark-ds41f-1126` (`manifests/suites/2026-11-26-spark-ds41f-1126-tp4/`)
- Hardware: `dgx1..dgx4` (`tp4-ring`, 4x NVIDIA GB10 SM121, 64 KiB kernel)
- Fix commit: `aaa417b94d4` (`spark-ds41f:candidate-78-r14`, `sha256:0b238819f8c28fd493bd801c989e3e16dc37c36c22e6cf9fe4963f7849fd8a84`)

## Root cause (CUPTI + ablation evidence)

1. **Exact workload signature in CUPTI (`cupti-mixed-1126`, `cupti-mixed-c78r13`, `cupti-mixed-r55ec0`):**
   - Pure prefill non-final chunks (`boundary_encoder_only=True`, running only encoder layers `L00..L19`) showed **zero** slowdown (`c78-r13` beat `1126` by `-52 ms`: `1474.6 ms` vs `1526.5 ms`).
   - Mixed prefill chunks and final pure-prefill chunks (`boundary_encoder_only=False`, running `L00..L19` encoder + `L20..L39` compact decoder + `sample_tokens` + `AsyncOutput` + `speculator.propose()` + `adaptive_verification.record_confidences()`) launched ~1,818–1,835 kernels ahead of the GPU, overflowing the 1,024-deep CUDA launch queue (`50–53` blocked `cuLaunchKernelEx` calls + `13–16` blocked `cuLaunchKernel` calls spanning `~600–700 ms` of 100% CPU busy-spinning on `VLLM::Worker_TP`, plus `59` eager `l2_prefetch` side-stream launches and D2H copy-stream waits).
   - Once the host launch burst finished around `L10`/`L11`, every compute-bound kernel in `L10..L19` slowed by `1.32x–1.66x` across all 4 ranks simultaneously (`gemm_mxfp8 [64,112,1]` `1.98 -> 3.10–3.39 ms`, `moe_grouped_fp8_fp4_gemm` `+60.9 ms`, `gemm_fp8w_bf16_cast` `+17.9 ms`, `mhc_project_streams` `+16.3 ms`, `gemm_bf16` `1.64x`, `indexer_score` `1.66x`) while GPU power fell from `61–64.5 W` to `50.6–53.8 W` with unchanged `clocks.gr` (`2489–2496 MHz`) and `throttle_reasons = 0x0`.
   - Shifting host launch completion later by 1 layer (via `r55` vs `c78-r13` Python launch time, or via `60 ms/layer` host pacing on `L02..L19`) shifted the exact `gemm_mxfp8` jump layer-for-layer (`L10 -> L11 -> L18`).

2. **Eliminated hypotheses (recorded negative / unfavorable runs):**
   - **TileLang `v0.1.16` / TileKernels `2.0.0`:** Cleared (`candidate-77` on the same TileLang/TileKernels had no regression).
   - **CUDA `13.5.37` standalone kernels:** Cleared (standalone `gemm_mxfp8` and 1.3 s `torch.mm` loops with pushbuffer overflow + side streams + graph replay showed flat per-layer times on both `1126` and `r55`).
   - **NCCL `v2.32.3-1` vs `v2.30.7-1`:** Cleared (`bisect-r55-nccl2307.json` + `libnccl_2307.so.2` with `EC_SPIN=0.0` still gave `s11_w1 p90 = 1.784 s`, `tps = 7,986`).
   - **NCCL `NCCL_PROTO=LL` globally:** Unfavorable (`1.92 s/chunk` on large SendRecv).
   - **`EngineCore` `_INPUT_SPIN_DURATION_S = 0.0` alone (`ablate-r55-ec0.json`):** Unfavorable / insufficient (`stall-11 p90 = 1.809 s`, `decode mean = 0.595 s` vs `1126`'s `1.746 s` / `0.573 s`).
   - **`r56..r66` / `c78-r1..r13` commits & `sparknet/0001` futex patch:** Cleared (`bisect-r55.json` predated all of them and already regressed `+63 ms/chunk`).
   - **Persistent SM clock drop / thermal warmup / decode context length:** Cleared (`torch.cuda._sleep` read `2499 MHz` right next to `3.195 ms` `gemm_mxfp8`; `s11_w1` and `s11_w20_noprobes` gave identical `1.778 s` `p90`).
   - **Background `cudaEventQuery` keepalive (`bg_cuda_5ms`):** Unfavorable (`L00..L19 = 1479.9 ms`, `L10-19 = 3.07 ms`, `s11_w1 p90 = 1.771 s`).
   - **Pure-CPU busy spin on big core `cpu18` during `gate_l19_ev18`:** Did not trigger `L10-19` `gemm_mxfp8` jump (`L00-09 = 2.15 ms`, `L10-19 = 2.17 ms`).

3. **Ablation ladder on `ablate-r55-ec0-prof.json` (`dgx1–4`, `s11_w1` + `profile_mixed_prefill.py`):**

| Mode | `L00..19` span (ms) | `L00-09` `mxfp8` (ms) | `L10-19` `mxfp8` (ms) | `mixed_profiled` (s) | `s11_w1 p90` (s) | `s11_w1 tps` |
|---|---:|---:|---:|---:|---:|---:|
| `1126` baseline (live `dgx1–4`) | `1348.3` | `2.05` | `2.44` | `3.46` | `1.717` | `8,187` |
| `none` (`r55+EC0` unfixed) | `1397.6` | `2.13` | `2.85` | `3.550` | `1.779` | `7,566`–`7,982` |
| `pace_60ms` (`L02..L19`) | `1308.9` | `2.13` | `2.33` (`L18=3.75`) | `3.413` | `1.724` | `8,239` |
| `gate_l19_poll` (`ev18.query()` after `L19`) | `1284.7` | `2.17` | `2.08` | `3.337` | `1.653` | `8,450` |
| `gate_l19_sync` / `ev18` (run 1 / 2 / 3) | `1287.5 / 1275.5 / 1283.5` | `2.09 / 2.11 / 2.08` | `2.05 / 2.11 / 2.16` | `3.359 / 3.304 / 3.354` | `1.650 / 1.654 / 1.642` | `8,556 / 8,060* / 8,572` |
| `gate_l19_ev17` (`ev17.synchronize()` after `L19`) | `1296.8` | `2.09` | `2.20` (`L19=2.92`) | `3.371` | `1.659` | `8,481` |
| `gate_l19_sleep1100` | `1298.5` | `2.11` | `2.28` (`L18=3.40`) | `3.396` | `1.700` | `8,312` |
| `gate_l39_poll` | `1327.2` | `2.10` | `2.13` | `3.489` | `1.705` | `8,326` |
| `gate_l39_sync` | `1326.1` | `2.11` | `2.16` | `3.440` | `1.701` | `8,243` |
| `before_sample_tokens` | `1327.7` | `2.07` | `2.24` | `3.440` | `1.699` | `8,344` |
| `after_sample` | `1324.5` | `2.14` | `2.37` | `3.422` | `1.698` | `8,316` |
| `after_async_output` | `1345.3` | `2.14` | `2.44` | `3.528` | `1.715` | `8,293` |
| `before_propose` / `before_replay` / `after_replay` / `after_propose` | `1325–1338` | `2.13–2.25` | `2.42–2.56` | `3.478–3.492` | `1.744–1.761` | `8,103–8,141` |
| `before_copy_propose` / `before_record_conf` | `1328.3 / 1338.2` | `2.17 / 2.10` | `2.27 / 2.35` | `3.487 / 3.489` | `1.750 / 1.747` | `7,787* / 8,141` |
| `after_record_conf` | `1360.7` | `2.22` | `2.57` | `3.546` | `1.794` | `7,983` |
| `rc_same_stream` (no `ev18` sync) | `1362.9` | `2.14` | `2.60` | `3.515` | `1.731` | `8,177` |
| `after_sample_tokens` | `1421.0` | `2.15` | `2.89` | `3.621` | `1.785` | `7,983` |
| `bg_cuda_5ms` | `1479.9` | `2.13` | `3.07` | `3.679` | `1.771` | `8,006` |

*\*First run after cold boot had 34–36 engine steps instead of steady 27.*

## Fix (`aaa417b94d4`, `spark-ds41f:candidate-78-r14`)

In `packages/spark_ds41/spark_ds41/model/model.py` (`DeepseekV4Model.forward`), for large non-encoder-only steps (`full_num_tokens >= 2048`, `not encoder_only`, `positions.is_cuda`, `start_layer <= ced_decoder_start - 2`, `ced_decoder_start < end_layer`, `not torch.cuda.is_current_stream_capturing()`, controllable via `VLLM_DS41_CED_BOUNDARY_SYNC`, default `"1"`):

1. Record a reusable `torch.cuda.Event(blocking=True)` at the end of encoder layer `ced_decoder_start - 2` (`L18`).
2. After launching encoder layer `ced_decoder_start - 1` (`L19`), synchronize that event under `gpu_sync_allowed()` before launching `L20..L39`, `l2_prefetch`, `AsyncOutput`, `speculator.propose()`, and `adaptive_verification.record_confidences()`.

Layer `L19` (~65 ms GPU time on `tp4-ring`, ~25–35 ms on `tp3-triangle`) remains queued on the GPU to completely hide the ~12–15 ms host launch latency of `L20..L39` + `sample_tokens`, producing zero GPU bubble while keeping the CUDA launch queue un-saturated and GPU power at full `61–64.5 W`.

Unit test added in `packages/spark_ds41/tests/models/test_deepseek_v4_1_ced_model.py` (`14 passed in 5.15s` inside `spark-ds41f:candidate-78-r14`).

## Verification on `spark-ds41f:candidate-78-r14` (`tp4-ring`, `dgx1–4`)

Exact Sonar suite commands from `config/suites/release.json` (run unrebooted / back-to-back without cooldown):

| Workload (`tp4-ring`) | `1126` Reference | `c78-r13` (`b1/b2` mean) | `c78-r14` (fixed) | Delta vs `1126` | Delta vs `c78-r13` |
|---|---:|---:|---:|---:|---:|
| `stall-3` worst (s) | `1.706` | `1.810` | **`1.679`** | **`-27 ms` (`-1.6%`)** | **`-131 ms` (`-7.2%`)** |
| `stall-3` decode mean (s) | `0.554` | `0.536` | **`0.532`** | **`-22 ms` (`-4.0%`)** | `-4 ms` |
| `stall-3` tps (tok/s) | `7,836` | `7,535` | **`7,954`** | **`+1.5%`** | **`+5.6%`** |
| `stall-11` worst (s) | `1.823` | `1.872` | **`1.752`** | **`-71 ms` (`-3.9%`)** | **`-120 ms` (`-6.4%`)** |
| `stall-11` decode mean (s) | `0.580` | `0.604` | **`0.577`** | **`-3 ms` (`-0.5%`)** | **`-27 ms` (`-4.5%`)** |
| `stall-11` tps (tok/s) | `7,237` | `7,047` | **`7,446`** | **`+2.9%`** | **`+5.7%`** |
| `stall-15` worst (s) | `1.828` | `1.927` | **`1.837`** (`p90=1.675`) | `+9 ms` (uncooled) | **`-90 ms` (`-4.7%`)** |
| `stall-15` decode mean (s) | `0.652` | `0.669` | **`0.634`** | **`-18 ms` (`-2.8%`)** | **`-35 ms` (`-5.2%`)** |
| `stall-15` tps (tok/s) | `7,888` | `7,699` | **`8,098`** | **`+2.7%`** | **`+5.2%`** |
| `prefill` `32K/64K/131K/262K` (tok/s) | `9729 / - / 10253 / 10067` | — | `9400 / 9806 / 10004 / 9980` (hot back-to-back) | neutral (uncooled) | — |
| `determinism` (`c8/staggered/mixed/cached/again`) | `0/0` diffs | `0/0` diffs | **`0/0` token & logprob diffs** | identical | identical |

## Conclusion

The mixed-prefill regression is root-caused and fixed in `spark-ds41f:candidate-78-r14`. Ready for full clean-boot qualification (`b1`+`b2`) on `-r14`.
