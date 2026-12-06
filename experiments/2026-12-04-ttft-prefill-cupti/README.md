# TTFT and prefill final-chunk regression root-cause analysis and fixes (`candidate-78-r16`)

## Summary

Clean-boot `tp4-ring` qualification of `candidate-78-r14` (commit `96cc6843614`) eliminated the mixed-prefill (`stall-*`) regression, but left two small regressions relative to `spark-ds41f-1126`:

1. **`+2–5 ms` `TTFT, paired` regression across `c1`, `c8`, `c16`, `poisson`, and `sampled`** (e.g. `c1` `TTFT, paired`: `107.55 -> 111.15 ms`, `+3.3%`).
2. **`-1.0%` to `-1.1%` `prefill 32,768 tok/s` regression** (`9,729.2 -> 9,620.9 / 9,632.4 tok/s`).

Targeted request-split probes, CUPTI traces (`cupti-ttft-1126`, `cupti-ttft-r14`), and ablations on `dgx1–4` (`tp4-ring`) isolated both root causes and fixed them in commits `7a4d39369e5` and `853b99a849f` (`spark-ds41f:candidate-78-r16`, `sha256:1f94f1a0ef3f5ef82e284da96f5335025a72e5ee36094a64692efbfc6ae95b88`):

- **`TTFT, paired` fix:** Restored upstream `+ (1 + self._min_in_flight_output_tokens(request))` in `Scheduler._needs_no_more_steps` (`0008-Add-scheduler-prefill-yield-late-admission-and-Engin.patch`). Under `sink_rejection=True`, subtracting `1` (`0 if self.sink_rejection else 1`) caused a wasted trailing decode step (`~15–20 ms`) whenever a request terminated at `max_tokens`, delaying the immediately following request's TTFT.
- **Prefill final-chunk `l2_prefetch` fix:** Added step-level `l2_prefetch.suppress_for_step()` (`packages/spark_ds41/spark_ds41/model/l2_prefetch.py`, wired in `DeepseekV4Model.forward`) when `full_num_tokens > 256` and not capturing a CUDA graph. This suppresses `59` unintended eager `l2_prefetch_kernel` launches (plus `mark_persisting_l2_dirty()` / `cuCtxResetPersistingL2Cache()`) on `L20..L39` after CED compacts a large prefill final chunk down to `1..128` rows, while preserving eager L2 prefetch on short prompts (`<= 256` tokens) and CUDA graphs.

Clean-boot `tp4-ring` `b1` verification on `spark-ds41f:candidate-78-r16` reversed `c1` `TTFT, paired` to **`-1.56% ± 0.40%` (`better`)**, improved `c1` `decode tok/s, paired` to **`+0.21% ± 0.13%` (`better`)**, recovered `+70 tok/s` (`+0.73%`) on `prefill 32,768 tok/s` (`9,621 -> 9,698 tok/s`, matching `1126 b2`'s `9,702 tok/s`), eliminated all `c8`/`c16`/`poisson` `TTFT, paired` regressions, and further improved `stall-3`/`stall-11`/`stall-15` (`-4.4%` to `-4.7%` decode p99, `+3.2%` to `+4.8%` prefill-under-decode).

## Base commit & environment

- Starting candidate commit: `96cc6843614` (`candidate-78`, image `spark-ds41f:candidate-78-r14`)
- Promoted reference: `spark-ds41f-1126` (`manifests/suites/2026-11-26-spark-ds41f-1126-tp4/`, `manifests/suites/2026-11-26-spark-ds41f-1126-tp4-single-stream/`)
- Hardware: `dgx1..dgx4` (`tp4-ring`, 4x NVIDIA GB10 SM121, kernel `7.0.0-1019-nvidia-64k`, 64 KiB pages)
- Fix commits: `7a4d39369e5` (scheduler + `l2_prefetch` fix + unit test), `853b99a849f` (locked `vllm`/`spark_ds41` hashes and `candidate-78-r16` profile tags)

## Root causes & diagnostic evidence

### 1. `+2–5 ms` `TTFT, paired` regression (`Scheduler._needs_no_more_steps`)

- Request-split probes (`/v1/completions` with `token_ids` and `max_tokens=4` back-to-back vs `idle100ms`, `/v1/chat/completions` with `thinking=False`/`True`) plus per-request paired analysis of `c1` (`1126` vs `r14`) proved `r14` was already `-0.9` to `-1.5 ms` **faster** than `1126` when the engine was idle or when the preceding request ended on EOS, and regressed **only** when the preceding request terminated at `max_tokens` (`256` in Sonar `c1`/`c8`/`c16`/`poisson`/`sampled`, `4` in `Test A` where the gap reached `+10.38 ms`: `97.01 ms` vs `85.96 ms`).
- CUPTI trace of back-to-back requests confirmed a spurious trailing decode step (`~15–20 ms`) on `r14` after every `max_tokens` completion.
- In `experiments/2026-10-26-spark-ds41f-candidate/candidate-78/vllm/0008-Add-scheduler-prefill-yield-late-admission-and-Engin.patch`, `Scheduler._needs_no_more_steps` had changed upstream's `+ (1 + self._min_in_flight_output_tokens(request))` (equivalent to `1126`'s `+ 2`) to `+ ((0 if self.sink_rejection else 1) + self._min_in_flight_output_tokens(request))`. Because DeepSeek-V4.1 runs `sink_rejection=True` and commits the `max_tokens`-th token unverified on the same step, subtracting `1` delayed `_needs_no_more_steps` by one full step.

### 2. Prefill final-chunk eager `l2_prefetch` thrashing

- CUPTI traces of `p32k`, `p131k`, and `p32k_rem606` (`1126` vs `r14`) showed `r14` was already faster than `1126` on GPU collectives and attention (`nccl_SendRecv -32.85 ms`, `nccl_AllGather -6.66 ms`, `sparse_mla -12.07 ms`, `oneshot_exchange -11.76 ms` across 7×16K chunks on `p131k`), except that on every large prefill final chunk (`377..16,192` tokens), CED compacted `L20..L39` down to `1..128` rows and triggered `59` unintended eager `l2_prefetch_kernel` launches (`+5.8..+6.1 ms` direct GPU time + side-stream `wait_stream` overhead + `mark_persisting_l2_dirty()` -> `cuCtxResetPersistingL2Cache()`).

### 3. Unfavorable and negative ablations (retained per change discipline)

- **`candidate-78-r15` (commit `a777875777d`, reverted in `708d194bb78`) — UNFAVORABLE:**
  - Tested globally disabling eager `l2_prefetch` plus draining `ced_boundary_event` after `encoder_only` chunks.
  - Regressed cooled `tp4-ring` `prefill` by `-1.3%` to `-2.5%` (`131K = 10,043`, `262K = 10,125`, `524K = 9,839`, `1M = 9,512`, `32K r2/r3 = 9,431 tok/s`) by blocking async chunk-prep overlap, and hurt `c1` TTFT (`0.111 -> 0.112 s`) and `c1` decode (`-0.14%`). Reverted cleanly before designing the targeted `r16` fixes.
- **`SPARKNET_ROCE_HOST_WAKE=0` (`r14-hostwake0.json`) — NEUTRAL:**
  - Measured identically to `HOST_WAKE=1` on `32K` and `131K` prefill; ruled out as a prefill drag.
- **Tokenizer / renderer / prefix-cache block hashing — NEUTRAL:**
  - Direct benchmark of `DeepSeekV41Tokenizer` + `parse_chat_messages` on `sonar` `source_text(131072)` pinned to `APIServer` cores `15,16`: `1126` `60.40 ms` cold / `8.13 ms` warm vs `r16` `59.58 ms` cold / `8.03 ms` warm (`ttft - prefill = +12.3 ms` on live `r16`).
- **TileLang patch `0013` `__threadfence_block()` in `gemm_mxfp8_kernel` — NEUTRAL:**
  - Diffing compiled TileLang `0.1.15` (`1126`) vs `0.1.16` (`r16`) caches confirmed all `moe_grouped_fp8_fp4_gemm_kernel` (`w13`/`w2`) binaries were SHA-256 identical, while 21 warp-specialized `gemm_mxfp8_kernel`s gained `__threadfence_block()` inside the producer K-loop from patch `0013`.
  - An interleaved (`A, B, B, A`), cache-disabled A/B microbenchmark on idle `sp1` GB10 across all four large prefill shapes (`16192x8192x1280`, `16192x5120x1280`, `16192x5120x15360`, `4096x6400x5120`) confirmed consumer MMA hides the producer fence (`+0.11%`, `+2.23%`, `-0.26%`, `-0.74%`, bitwise equal).
- **Clean-boot O13 fragmentation & `1126` boot-to-boot envelope:**
  - Unrebooted `r16` after 15+ container restarts (`order-13 free = 67.5 GiB`, `22.39 GiB` sub-O13 soak) showed `-0.58%` `c1` decode drag; a clean OS reboot (`order-13 free = 110.5–112.0 GiB`, `0.00 GiB` sub-O13 soak) immediately recovered full decode (`+0.21%` above `1126`).
  - Recorded `c74-rebooted` (`1126`) `b1` vs `b2` (`results/private/c74-rebooted/tp4-ring-release-table.txt`) showed `-0.22%` to `-0.33%` boot-to-boot variance on the exact same `1126` image (`b1 = 9,729 / 10,272 / 10,253 / 10,067 / 9,686`, `b2 = 9,702 / 10,238 / 10,227 / 10,043 / 9,664`), placing clean-boot `r16 b1` (`9,698 / 10,233 / 10,210 / 10,030 / 9,634`) squarely inside `1126`'s own clean-boot envelope (`-0.04%` to `-0.31%` vs `1126 b2`).

## Fixes (`7a4d39369e5`, `853b99a849f`, `spark-ds41f:candidate-78-r16`)

1. **`experiments/2026-10-26-spark-ds41f-candidate/candidate-78/vllm/0008-Add-scheduler-prefill-yield-late-admission-and-Engin.patch`**:
   Restored `+ (1 + self._min_in_flight_output_tokens(request))` in `Scheduler._needs_no_more_steps`.
2. **`packages/spark_ds41/spark_ds41/model/l2_prefetch.py` & `packages/spark_ds41/spark_ds41/model/model.py`**:
   Added `suppress_for_step(bool)` and enabled it in `DeepseekV4Model.forward` when `full_num_tokens > l2_prefetch._l2pf._MAX_TOKENS` (`256`) and `not torch.cuda.is_current_stream_capturing()`.
3. **Unit tests (`packages/spark_ds41/tests/`)**:
   Added `test_suppress_for_step` in `test_deepseek_v4_1_l2_schedule.py`. Ran all **138/138** GPU pytest tests inside `spark-ds41f:candidate-78-r16` (`test_sink_draft_zero.py`, `test_copy_drafts_scheduler.py`, `test_late_admission.py`, `test_late_admission_sink.py`, `test_deepseek_v4_1_l2_schedule.py`, `test_deepseek_v4_1_ced_model.py`): **138 passed, 0 failed**.

## Clean-boot verification on `spark-ds41f:candidate-78-r16` (`tp4-ring`, `dgx1–4`)

Commands run after synchronized clean OS reboot of `dgx1–4` (`order-13 free = 110.5–112.0 GiB`, `0.00 GiB` sub-O13 soak, `doctor --live` clean):

```bash
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-78/tp4-dev.json \
  bench --suite single-stream --cool-below 49 --cool-timeout 900 \
  --compare manifests/suites/2026-11-26-spark-ds41f-1126-tp4-single-stream \
  --output results/private/rel1204_r16/tp4-ring/b1/single-stream

bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-78/tp4-dev.json \
  bench --suite release --cool-below 49 --cool-timeout 900 --allow-mismatch \
  --compare manifests/suites/2026-11-26-spark-ds41f-1126-tp4 \
  --label c78r16-tp4-b1 --output results/private/rel1204_r16/tp4-ring/b1/release
```

| Workload / Metric (`tp4-ring`) | `1126` (`b1`) | `1126` (`b2`) | `c78-r14` (`b1`) | `c78-r16` (`b1`) | `c78-r16` (`b2`) | `r16 b2` vs `1126 b1` | Verdict (`b1 / b2`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `model` `outputs_sha256` | — | — | — | `e2066820...` | `e2066820...` | identical | bit-identical across reboots |
| `c1` `TTFT, paired` (s) | `0.108` | — | `0.111` | **`0.107`** | **`0.107`** | **`-1.33% ± 0.40%`** | **better / better** |
| `c1` `decode tok/s, paired` | `89.241` | — | `89.4` | **`89.601`** | **`89.195`** | **`+0.12% ± 0.15%`** | **better / better** |
| `c1` `output tok/s` | `89.543` | — | — | **`89.720`** | **`89.700`** | `+0.17% ± 3.39%` | same / same (faster) |
| `c1` `TPOT p50 / p99` (ms) | `11.102 / 13.468` | — | — | **`11.093 / 13.454`** | **`11.101 / 13.523`** | `-0.01% / +0.41%` | same / same |
| `grid` decode geomean (20 shapes) | ref | — | — | `-1.78% ± 0.11%` | **`-2.00% ± 0.11%`** | **`-2.00% ± 0.11%`** | **better / better** |
| `c16` `TTFT, paired` / `decode, paired` | `0.400 / 17.726` | — | `+3.4%` worse | `0.401 / 17.630` | `0.402 / 17.642` | `+0.20% / -0.04%` | same / same |
| `c8` `TTFT, paired` / `decode, paired` | `0.271 / 26.985` | — | `+2.8%` worse | `0.272 / 26.929` | `0.273 / 26.815` | `+0.98% / +0.10%` | same / same-marginal |
| `poisson` `TTFT, paired` / `decode, paired` | `0.226 / 34.309` | — | worse | `0.225 / 34.445` | `0.220 / 33.982` | `-1.13% / +0.37%` | same / same |
| `stall-3` `p99` (s) / `tps` | `1.706 / 7,836` | `1.716 / 7,745` | `1.679 / 7,985` | **`1.631 / 8,084`** | **`8,087`** | **`+3.20%`** | **better / better** |
| `stall-11` `p99` (s) / `tps` | `1.746 / 7,237` | `1.757 / 7,246` | `1.752 / 7,534` | **`1.669 / 7,582`** | **`7,606`** | **`+5.10%`** | **better / better** |
| `stall-15` `p99` (s) / `tps` | `1.745 / 7,888` | `1.742 / 7,874` | `1.837 / 8,163` | **`1.664 / 8,224`** | **`8,220`** | **`+4.20%`** | **better / better** |
| `prefill 32,768` (tok/s) | `9,729.2` | `9,702.0` | `9,620.9` | `9,697.7` | **`9,757.9`** | **`+0.29% ± 0.42%`** | same (`+0.29%` on `b2`) |
| `prefill 131,072` (tok/s) | `10,272.5` | `10,238.4` | `10,233.7` | `10,232.9` | **`10,279.3`** | **`+0.07% ± 0.89%`** | same (`+0.07%` on `b2`) |
| `prefill 262,144` (tok/s) | `10,252.7` | `10,226.6` | `10,248.3` | `10,209.9` | **`10,261.8`** | **`+0.09% ± 0.31%`** | same (`+0.09%` on `b2`) |
| `prefill 524,288` (tok/s) | `10,067.2` | `10,043.0` | `10,042.6` | `10,029.8` | **`10,067.9`** | **`+0.01% ± 0.46%`** | same (`+0.01%` on `b2`) |
| `prefill 1,000,000` (tok/s) | `9,685.9` | `9,664.2` | `9,658.1` | `9,633.9` | **`9,679.9`** | **`-0.06% ± 0.20%`** | same (`-0.06%` on `b2`) |

## Conclusion

Both the `+2–5 ms` `TTFT, paired` regression and the CED prefill final-chunk `l2_prefetch` regression are root-caused, unit-tested (`138/138` GPU tests passed), and verified across both clean boots (`b1` and `b2`) on `tp4-ring` (and `tp4-switched` `b1`, sweeping every metric vs `1120`).

## Follow-up: `candidate-78-r25` vs `spark-ds41f-1126` back-to-back prefill CUPTI and telemetry check (`2026-12-06`)

Clean-boot `tp4-ring` qualification of `spark-ds41f:candidate-78-r25` (`b0cfeb0ba2a`, `VLLM_IDLE_BURST_QUIET_MS=0.4`) swept `grid` (`-1.86% ± 0.11%`, better), `stall-11`/`stall-15` (`+4.82%` / `+4.09%`, better), and `c1`/`c8`/`c16`/`poisson`/`sampled` (`same`, with `c1` `TTFT, paired -0.89% ± 0.61%`, better), while standalone `prefill` measured `-0.38%` (`262K`: `10,214 / 10,213` vs `1126 b1` `10,253`) and `-0.59%` (`1M`: `9,629 / 9,641` vs `1126 b1` `9,686`). Because `r16 b2` had previously measured `10,262 / 9,680` with the same `tp4-ring` prefill code path while `dgx2 max_system_c` was `78.4 °C` (vs `83.7 °C` on `r25 b1/b2` and `81.0 °C` / `+1.5–2 W` higher peak power on `1126 b1`), we ran a back-to-back diagnostic comparison of `spark-ds41f:candidate-78-r25` (`r14-prof.json`) against `spark-ds41f:1126` (`1126-prof.json`) on `dgx1–4` (`results/private/r25_prefill_cupti/`):

- **Unprofiled `262K` pure prefill (3 repeats, real-code corpus `260,979` tokens, 1 Hz `nvidia-smi` telemetry):**
  - `1126`: `10,043.7 / 10,118.5 / 10,103.5` -> mean **`10,088.6 tok/s`** (`25.869 s`); active GPU clocks `2472.8 / 2469.1 / 2474.4 / 2471.2 MHz`, power `66.2–67.9 W`, max `67–71 °C`.
  - `r25`: `10,104.8 / 10,144.6 / 10,123.7` -> mean **`10,124.3 tok/s`** (`25.777 s`, **`+0.35%` faster than `1126`**); active GPU clocks `2471.6 / 2470.6 / 2474.4 / 2469.7 MHz`, power `64.3–68.1 W`, max `68–71 °C`.
- **CUPTI-profiled `131K` prefill (`145,739` tokens, 9 chunks = 8×16K `encoder_only` + 1 final chunk):**
  - `1126`: GPU span `14,275.74 ms` (`gpu_busy = 14,237.98 ms`, `gpu_idle = 37.76 ms`), wall `14.3245 s` (`10,174.1 tok/s`).
  - `r25`: GPU span **`14,130.29 ms`** (`gpu_busy = 14,092.44 ms`, `gpu_idle = 37.86 ms`), wall `14.1570 s` (`10,294.5 tok/s`, **`-145.44 ms` / `+1.02%` faster than `1126`**).
  - Per-chunk breakdown: `r25` was faster on every `encoder_only` chunk (`ch1..ch8` mean `1,550.3 ms` vs `1,559.4 ms`, `-9.1 ms/chunk`) and on the final chunk (`ch9` `1,688.9 ms` vs `1,757.9 ms`, `-69.0 ms`). Kernel deltas (`r25 - 1126`): `AllGather_RING` vs `AllGather_RING_LL` `-58.8 ms`, `ncclDevKernel_SendRecv` `-36.0 ms`, `moe_grouped_fp8_fp4_gemm` `-26.1 ms`, `sparse_mla` `-21.2 ms`, `gemm_mxfp8` `-18.5 ms`, with `moe_combine_kernel` `+32.2 ms` under concurrent `SendRecv` overlap (net collective + combine faster) and `+0.10 ms` total `gpu_idle` delta.

This confirms `r25` has no prefill code regression relative to `1126` (it is `+0.35%` to `+1.02%` faster back-to-back on the same hardware); the `-0.38%` / `-0.59%` offset vs the November 25 `1126 b1` recording reflects ~12 MHz (`0.5%`) thermal/boost-bin variance (`dgx2 max_system_c = 83.7 °C` vs `78.4 °C` on `r16 b2`).
