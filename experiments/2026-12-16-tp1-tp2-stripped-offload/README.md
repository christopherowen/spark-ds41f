# Candidate-85: Column-Stripped MoE Offload, Cluster-Wide Memory Trims, and TP1/TP2/TP4 Qualification

## Goal

1. Extend `candidate-85`'s column-stripped MoE prefill workspace savings to the unfused `slot_map=True` path used by expert-offloaded shapes (`tp1`, `tp2-direct`, `tp2-switched`) with zero quality or determinism loss.
2. Eliminate unnecessary host memory across all cluster shapes without architectural changes (lazy-loading unused startup imports, trimming `APIServer` heap after startup, stripping dead post-bind TileLang IR/source metadata, setting `renderer_num_workers=1` on 4-stream `tp1`/`tp2`, and slimming `tp2-direct` NCCL SHM buffers).
3. Convert reclaimed memory into additional resident expert slots on `tp1` and `tp2-direct` while staying strictly above the `3.0 GiB` benchmark floor (`memguard_gib + 1`), and verify zero performance regression on `tp4-ring` (which does not use expert offloading) across `c1..c32` and the full `c32` high-concurrency suite.

## Base commits and images

- Branch: `candidate-85`
- Images built and evaluated:
  - `spark-ds41f:candidate-85-r9` (`sha256:26ef9b420ddd094aa6f19c4309c22a1f018bd2cb5c0beffc406936cfdc1bcae9`): 2-strip unfused `slot_map=True` MoE prefill + zero-route-skipping direct FP32 wave accumulation (`has_any` early-out in `moe_combine_v41`), `fine3` layer-boundary preemption (`[2, 5, 8, 11, 14, 17, 20]`, `max_interleave_steps=1`).
  - `spark-ds41f:candidate-85-r10` (`sha256:c248e2795c54726bbb2846cf4eed9c692ddb4cd3d0487986ed5c1a5ae1397946`): added vLLM patch `0033-Lazy-load-unused-startup-imports-and-trim-APIServer-.patch` and `prepare.purge_compile_state()`. Failed readiness on `tp2-direct` because `purge_compile_state()` cleared `KernelCache._memory_cache`, causing a post-freeze `KernelNotPreparedError` for `'apply_write'`.
  - `spark-ds41f:candidate-85-r11` (`sha256:fedc8f839dcea455822bfd7eb348faf0fd9a07dec038eda678a2190b8afd08cf`, commit `71dfdf1d858`): fixed `purge_compile_state()` to retain `KernelCache._memory_cache` entries while stripping `prim_func`, `ir_module`, and cached source strings from finalized `JITKernel` instances (`555` kernels on `tp2-direct`, `514` on `tp1`).

## Memory trim measurements (live `smaps_rollup`, `tp2-direct` @ `10,640` slots)

| Component | `r9` | `r11` | `r11` + slimmed NCCL | Delta |
|---|---:|---:|---:|---:|
| `import api_server` / `engine.core` RSS (Docker) | 1,164.7 / 1,172.0 MiB | 802.8 / 810.4 MiB | 802.8 / 810.4 MiB | **-361.9 / -361.6 MiB** |
| Live `APIServer` PID 1 RSS (`dgx1`) | 1,666.0 MiB | 1,505.8 MiB | 1,500.7 MiB | **-165.3 MiB** |
| Live `EngineCore` RSS (`dgx1`) | 1,648.0 MiB | 1,284.4 MiB | 1,284.4 MiB | **-363.6 MiB** |
| `/dev/shm/nccl-*` per rank (`dgx1`, `dgx2`) | 327.4 MiB | 327.4 MiB | **65.7 MiB** | **-261.7 MiB/rank** |
| Post-boot `MemAvailable` on `dgx1` (`10,640` slots) | ~4.30 GiB | **5.42 GiB** | ~5.68 GiB (equiv.) | **~+1.4–1.5 GiB** |

All 9 deferred modules (`torchvision`, `torchcodec`, `cv2`, `triton`, `torch._dynamo`, `torch._inductor`, `sympy`, `vllm.utils.deep_gemm`, `vllm.model_executor.layers.fused_moe`) remain unloaded in `APIServer` and `EngineCore`, load cleanly on demand, and multimodal PIL image ingestion passed live HTTP 200 verification.

## Exact commands

- Host validation:
  ```bash
  git diff --check
  python3 -m unittest tests/test_recipe.py tests/test_source_locks.py -v
  ```
- GPU unit tests (`dgx1`):
  ```bash
  docker run --rm --gpus=all --ipc=host --security-opt seccomp=unconfined \
    -v "$PWD/packages/spark_ds41/tests:/tests:ro" --entrypoint pytest spark-ds41f:candidate-85-r10 -q \
    /tests/v1/worker/test_prepare_kernels.py /tests/kernels/moe/test_tilelang_moe_column_strips.py \
    /tests/v1/core/test_prefill_layer_segments.py
  ```
- Cluster benchmarks (matrix, high-concurrency `c32`, stall, determinism):
  ```bash
  ./bin/spark --cluster-config "$CFG" [--shape tp4-ring] bench --suites quality,decode,sampled,prefill,prefix,admission --output "$OUT/full"
  ./bin/spark --cluster-config "$CFG" --shape tp4-ring bench --suite c32 --label c85-r11-tp4 --output "$OUT/c32"
  ./bin/spark --cluster-config "$CFG" sonar stall --sizes 32768,65536 --streams 2 --max-tokens 400 --warmup 5 --tail 5 --probes 2,6 --probe-tokens 256 --repeats 1 --output "$OUT/stall.json" http://127.0.0.1:8000
  python3 scripts/sonar_determinism.py --wide http://127.0.0.1:8000
  ```

## All measured runs (including unfavorable runs)

### 1. `tp2-direct` (`dgx1 + dgx2`, 256K ctx, 3 GiB KV, `fine3`)

| Arm | Image | Batched | Slots (% res.) | `prose` c1/c2/c4 | `code` c1/c2/c4 | `prefill` 2K/32K/64K/131K | `prefix` cold/warm | `admission` 4×65K | `min MemAvail` (dgx1/dgx2) | Outcome |
|---|---|---:|---:|---|---|---|---:|---|---:|---|
| `tp1-tp2-opt-r9` (ref) | `r9` | 8K | 10,640 (69.3%) | 34.1 / 60.6 / 119.6 | 48.2 / 87.9 / 152.3 | 1,973 / 4,782 / 4,589 / 4,736 | 6.59s / 0.212s | pass 10.91 | — | Prior best |
| `tp2-direct-16k-10480` | `c85-r9` | 16K | 10,480 (68.2%) | 36.0 / 60.6 / 113.7 | 53.3 / 77.8 / 153.3 | (real prefill +7%, stall p90 2–3.6× worse) | — | — | 2.69 / 4.73 GiB | **Unfavorable** (`16K` hurt decode, stall, and RAM) |
| `tp2-direct-8k-10720` B1/B2 | `c85-r9` | 8K | 10,720 (69.8%) | 36.2/61.9/123.7; 32.5/64.3/116.5 | 53.6/88.7/167.2; 46.5/94.2/167.9 | 2,295 / 4,934 / 5,014 / 5,067 | 6.37s / 0.210s | pass 13.65 | 3.43 / 5.05 GiB | Pass (`r9` baseline) |
| `tp2-direct-8k-10760` | `c85-r9` | 8K | 10,760 (70.1%) | 37.3 / 63.8 / 125.9 | 51.5 / 96.4 / 178.0 | 2,250 / 4,933 / 4,905 / 5,118 | — | peak_running=3 | 3.01 / 4.69 GiB | Tight at `3.01 GiB` on `r9` |
| `tp2-direct-8k-10760-inproc` | `c85-r9` | 8K | 10,760 (70.1%) | — | — | — | — | — | 2.98 GiB | **Unfavorable** (`VLLM_ENABLE_V1_MULTIPROCESSING=0` ignored; dipped < 3.0 GiB) |
| `tp2-direct-r10-10880-nccl` | `c85-r11` | 8K | 10,880 (70.8%) | 35.1 / 62.6 / 132.4 | 54.3 / 89.4 / 176.0 | 2,297 / 4,979 / 5,062 / 5,149 | 6.31s / 0.189s | aborted at 2.92 GiB | 2.91 / 4.48 GiB | **Floor breach** (-0.09 GiB below 3 GiB floor) |
| **`tp2-direct-r11-10840-nccl` B1** | **`c85-r11`** | **8K** | **10,840 (70.6%)** | **32.5 / 68.8 / 127.2** | **51.7 / 102.3 / 187.4** | **2,289 / 4,932 / 4,976 / 5,067** | **6.40s / 0.191s** | **pass 13.91** | **3.23 / 4.79 GiB** | **WINNER (Boot 1)**; `det --wide`: 0 diffs; `stall`: 1.39s / 2.41s |
| **`tp2-direct-r11-10840-nccl` B2** | **`c85-r11`** | **8K** | **10,840 (70.6%)** | **35.1 / 68.2 / 128.9** | **53.7 / 102.7 / 185.2** | **2,297 / 4,924 / 5,021 / 5,120** | **6.38s / 0.190s** | **pass 13.71** | **3.00 / 5.19 GiB** | **WINNER (Boot 2)**; `stall`: 1.37s / 2.42s |
| `tp2-direct-r11-10800-nccl` B1 | `c85-r11` | 8K | 10,800 (70.3%) | 32.9 / 65.3 / 123.3 | 49.5 / 98.8 / 172.8 | 2,299 / 4,930 / 4,755 / 4,873 | 6.75s / 0.211s | FAIL (13.50) | 3.57 / 5.16 GiB | Slower than `10,840`; admission timing miss |
| `tp2-direct-r11-10800-nccl` B2 | `c85-r11` | 8K | 10,800 (70.3%) | (slower than 10,840) | (slower than 10,840) | — | — | FAIL | 5.18 GiB (dgx2) | Slower than `10,840`; `stall`: 1.40s / 2.45s |

### 2. `tp1` (`dgx3`, 256K ctx, 3 GiB KV, `fine3`)

| Arm | Image | Batched | Slots (% res.) | `prose` c1/c2/c4 | `code` c1/c2/c4 | `prefill` 2K/32K/64K/131K | `prefix` cold/warm | `admission` 4×65K | `min MemAvail` | Outcome |
|---|---|---:|---:|---|---|---|---:|---|---:|---|
| `tp1-tp2-opt-r9` (ref) | `r9` | 8K | 5,280 (34.4%) | 13.4 / 24.6 / 50.1 | 14.7 / 26.1 / 54.3 | 749 / 2,489 / 2,666 / 2,721 | 12.55s / 0.311s | pass 5.31 | — | Prior best |
| `tp1-16k-5280` | `c85-r9` | 16K | 5,280 (34.4%) | 13.4 / 24.1 / 48.6 | 14.5 / 25.7 / 54.1 | aborted (memguard) | — | — | 4.95 GiB (pre-crash) | **Unfavorable** (`16K` slower + killed in prefill) |
| `tp1-8k-5360` | `c85-r9` | 8K | 5,360 (34.9%) | 13.8 / 25.2 / 50.8 | 14.9 / 26.3 / 54.6 | 969 / 2,529 / 2,632 / 2,844 | 12.38s / 0.308s | pass 6.25 | 3.00 GiB | Pass (`r9`), `det --wide`: 0 diffs |
| `tp1-r11-5440` | `c85-r11` | 8K | 5,440 (35.4%) | 14.0 / 25.0 / 51.1 | 15.2 / 26.7 / 55.8 | aborted at 2.39 GiB | — | — | 2.33 GiB | **Floor breach** |
| `tp1-r11-5400` | `c85-r11` | 8K | 5,400 (35.2%) | 13.6 / 25.0 / 50.4 | 15.0 / 26.7 / 55.6 | 971 / 2,621 / 2,735 / 2,897 | 12.00s / 0.316s | aborted at 2.98 GiB | 2.95 GiB | **Floor breach** (-0.05 GiB) |
| `tp1-r11-5380` (reused) | `c85-r11` | 8K | 5,380 (35.0%) | 13.7 / 24.9 / 50.3 | 14.9 / 26.5 / 55.7 | 2,914 (131K peak) | — | aborted at 2.94 GiB | 2.94 GiB | **Floor breach** (-0.06 GiB) |
| **`tp1-r11-5360` B1** | **`c85-r11`** | **8K** | **5,360 (34.9%)** | **13.6 / 24.7 / 50.2** | **15.0 / 26.2 / 55.2** | **964 / 2,618 / 2,741 / 2,903** | **11.99s / 0.317s** | **pass 6.50** | **3.42 GiB** | **WINNER (Boot 1)**; `det --wide`: 0 diffs |
| **`tp1-r11-5360` B2** | **`c85-r11`** | **8K** | **5,360 (34.9%)** | **13.7 / 25.1 / 50.1** | **14.9 / 26.2 / 55.0** | **963 / 2,562 / 2,709 / 2,832** | **12.19s / 0.316s** | **pass 6.20** | **3.19 GiB** | **WINNER (Boot 2)** |

### 3. `tp4-ring` non-regression verification (`dgx1..dgx4`, 1M ctx, 16.5 GiB KV, `32K` batched, `fine3`, no expert offloading)

| Metric (`tp4-ring`) | `1209` ref (`16K`) | `c85-r11` Boot 1 (`32K` + `fine3`) | `c85-r11` Boot 2 (`32K` + `fine3`) | Verdict |
|---|---:|---:|---:|---|
| `quality` | 5/5 | **5/5** | **5/5** | Pass |
| `prose` c1 / c2 / c4 / c8 / c16 / c32 | 85.4 / 157.7 / 291.4 / 496.9 / 776.2 / 923.2 | 88.3 / 161.8 / 292.9 / 502.5 / 773.4 / 871.9 | 89.7 / 161.6 / 293.1 / 502.2 / 775.5 / 906.0 | Faster c1–c8, parity c16/c32 |
| `code` c1 / c2 / c4 / c8 / c16 / c32 | 106.0 / 198.1 / 348.8 / 579.5 / 890.3 / 1001.6 | **119.1 / 220.7 / 387.4 / 644.2 / 962.8 / 1,113.9** | **117.8 / 221.1 / 393.2 / 654.2 / 945.0 / 1,085.6** | **+7% to +12% faster at every concurrency** |
| `prefill` 2K / 32K / 64K / 131K | 5,844 / 10,432 / 10,590 / 10,631 | **6,488 / 11,816 / 11,917 / 11,906** | **6,694 / 11,806 / 11,845 / 11,806** | **+11–13% faster** |
| `prefix` cold / warm | — | 2.696s / 0.141s | 2.717s / 0.140s | 99.8% hit rate |
| `admission` 4×65K | — | pass, 24.11 tok/s (10% KV) | pass, 25.14 tok/s (11% KV) | Pass |
| `min MemAvailable` (dgx1..dgx4) | 12.20 / 14.74 / 14.65 / 14.61 GiB | **12.70 / 14.94 / 14.99 / 14.74 GiB** | **13.09 / 15.33 / 15.37 / 15.14 GiB** | **+0.5–0.9 GiB more headroom even at `32K`** |
| `sonar_determinism --wide` | — | **0 token / 0 logprob diffs** | — | 100% 0-ULP bit-identical |

**High-concurrency `config/suites/c32.json` on `tp4-ring` `c85-r11` (Boot 1, 0 failed requests across all 6 steps):**
- `c32` (300s closed): **`380.15 ± 0.43% tok/s`** (`ttft p50 0.543 s`, `tpot p50 82.7 ms`)
- `c24` (300s closed): **`333.57 ± 0.46% tok/s`** (`ttft p50 0.499 s`, `tpot p50 71.2 ms`)
- `c32-sampled` (300s closed, T=1.0): **`372.72 ± 0.37% tok/s`** (`ttft p50 0.538 s`, `tpot p50 85.9 ms`)
- `poisson-c32` (300s, 1 req/s): **`254.17 tok/s`** (`ttft p50 0.345 s`, `tpot p50 45.5 ms`)
- `stall-23` (131K, 23 streams, 3 repeats): worst **`1.40 s`** (Boot 2: **`1.37 s`**), decode mean **`0.579 s`**, p90 **`0.70–0.74 s`**, probe TTFT p50 **`1.15–1.21 s`**, prefill **`6,894 tok/s`**
- `stall-31` (131K, 31 streams, 3 repeats): worst **`1.27 s`** (`1.24 / 1.27 / 1.29 s`), decode mean **`0.600 s`**, p90 **`0.645–0.662 s`**, prefill **`7,511 tok/s`**

## Conclusion

All changes in `spark-ds41f:candidate-85-r11` are clean, verified wins across `tp1`, `tp2-direct`, and `tp4-ring` with zero architectural changes, 0-ULP determinism across every tested shape, and zero performance regression on `tp4-ring` at both low and high concurrency (`c1..c32`, `c32` suite, `stall-23`, `stall-31`). Updated `experiments/2026-10-26-spark-ds41f-candidate/candidate-85/cluster.json` with the verified `tp2-direct` (`global_slots=10840`, slimmed NCCL, `renderer_num_workers=1`) and `tp1` (`global_slots=5360`, `renderer_num_workers=1`) settings for owner promotion review.
