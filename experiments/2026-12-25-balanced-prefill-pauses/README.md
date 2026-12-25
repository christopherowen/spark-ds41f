# Balanced prefill pause selection under prompt backlog

## Context

- Base commit: `d07bd9f71614c908f95f1ae7a485214bb4c020ce` (`exp/2026-12-25-vllm-0.36.0`, image `spark-ds41f:exp-vllm-0-36-0-r3` `sha256:510b3ad0f6e3d8c928c26182e4b791356aa49a778b6386aeab3998a838db5d2b` on `sp5`–`sp8`).
- Testbed: `sp5`–`sp8` (`tp4-switched`, 4x GB10 over 200 GbE switched RoCE v2, stock 4 KiB page kernel `7.0.0-1027-nvidia`).
- Causal variable: layer-boundary prefill pause selection under prompt backlog in `SparkSchedulerMixin` (`packages/spark_ds41/spark_ds41/scheduler/mixin.py`).

## Hypotheses tested

When a prompt backlog exceeds `2` or `4` step budgets (`_PREFILL_BACKLOG_BUDGETS = 2`, `max_num_batched_tokens = 16,768` -> `33,536` and `67,072` waiting prompt tokens), `_spark_prefill_pause_stride` thins the chunk's configured boundaries `(2, 5, 8, 11, 14, 17, 20)` from `stride = 1` (`7` pauses) to `stride = 2` (`[5, 11, 17]`, `3` pauses) and `stride = 4` (`[11]`, `1` pause). We tested two single-variable modifications against the `r3` control to see whether decode `ITL p99` under heavy mixed load could be lowered without losing `candidate-90`'s multi-session throughput and TTFT gains:

1. **Arm `bal` (`57a83c9561f`, min-max layer count across `(0, *chosen, final_end)`):** Select `keep = max(1, len(boundaries) // stride)` pauses minimizing `(max_segment_layers, sum(span^2))`. On `final_end = 40`, `stride = 4` shifts the single pause from `[11]` (`((0, 11), (11, 40))`) to `[20]` (`((0, 20), (20, 40))`), and `stride = 2` shifts `[5, 11, 17]` to `[8, 14, 20]`.
2. **Arm `qtr` (`8841f448531`, 4-quarter CED encoder cap at `stride = 2`):** Keep `boundaries[stride - 1 :: stride]` unchanged, and cap `_spark_prefill_pause_stride` at `stride = 2` (`[5, 11, 17]`, `3` pauses = `4` equal-cost ~25% compute quarters across the `21` full-prompt CED encoder layers `0..20`) instead of thinning further to `stride = 4` (`[11]`) above `4` step budgets.

## Exact commands

Every boot started from an empty GPU and NVMe KV cache (`--replace --empty-kv-cache --apply`), verified the active `SparkSchedulerMixin` source inside all 4 containers (`spark-0013..0016`), and ran identical seeded lanes (`--trial p2-ab --lanes prefill_stall sessions pacing`):

```bash
bin/spark --cluster-config <profile> cluster start --replace --empty-kv-cache --apply
cd ~/spark-lab/gap90/smb
python3 run.py --allow-dirty --base-url http://localhost:8000 --model deepseek-v4.1-flash \
  --metadata ../meta-g.json --out ~/spark-lab/p2-ab/<label> --trial p2-ab \
  --lanes prefill_stall sessions pacing
```

## Runs (all 6 boots)

### 1. `prefill_stall` (16 decode streams + 131K cold prefill + short probes; `backlog <= 2` budgets -> `stride = 1` on all arms)

| Boot | Arm | `decode_p99_stall_s` | `decode_max_stall_s` | `probe_ttft_p50_s` | `probe_ttft_p95_s` | `cold_prefill_ttft_s` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ctrl1` | `r3` control | `0.4158` | `0.6815` | `0.6055` | `0.7139` | `22.663` |
| `ctrl2` | `r3` control | `0.4067` | `0.6938` | `0.5800` | `0.6950` | `22.639` |
| `bal1` | `[20]` @ `stride=4` | `0.4072` | `0.6747` | `0.5600` | `0.6937` | `22.374` |
| `bal2` | `[20]` @ `stride=4` | `0.3874` | `0.6310` | `0.5665` | `0.6509` | `22.480` |
| `qtr1` | `stride<=2` (`[5,11,17]`) | `0.4102` | `0.6936` | `0.5776` | `0.6431` | `22.638` |
| `qtr2` | `stride<=2` (`[5,11,17]`) | `0.6643` | `0.6738` | `0.6251` | `0.7070` | `22.357` |

### 2. `sessions` (32 and 64 concurrent 2-turn `8,192`-token sessions, 2 rounds each)

| Boot | Arm | C32 agg tok/s | C32 TTFT p95 (s) | C32 ITL p95 / p99 (ms) | C32 max gap (s) | C64 agg tok/s | C64 TTFT p95 (s) | C64 ITL p95 / p99 (ms) | C64 max gap (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl1` | `r3` control | `249.89` | `34.140` | `581.90 / 614.28` | `0.6331` | `418.50` | `33.642` | `644.57 / 656.48` | `0.6888` |
| `ctrl2` | `r3` control | `246.34` | `34.759` | `592.42 / 624.89` | `0.6518` | `407.15` | `34.168` | `666.38 / 710.68` | `0.7463` |
| **Mean** | **`r3` control** | **`248.12`** | **`34.450`** | **`587.16 / 619.59`** | **`0.6425`** | **`412.83`** | **`33.905`** | **`655.48 / 683.58`** | **`0.7176`** |
| `bal1` | `[20]` @ `stride=4` | `250.95` | `33.950` | `868.44 / 904.65` | `0.9396` | `417.61` | `33.300` | `927.52 / 950.29` | `0.9858` |
| `bal2` | `[20]` @ `stride=4` | `248.81` | `34.238` | `874.07 / 905.07` | `0.9391` | `421.59` | `32.948` | `927.99 / 953.66` | `0.9797` |
| **Mean** | **`[20]` @ `stride=4`** | **`249.88`** | **`34.094`** | **`871.26 / 904.86`** | **`0.9394`** | **`419.60`** | **`33.124`** | **`927.76 / 951.98`** | **`0.9828`** |
| `qtr1` | `stride<=2` (`[5,11,17]`) | `228.81` | `41.797` | `405.46 / 534.11` | `0.5969` | `383.00` | `45.169` | `491.63 / 663.12` | `0.6991` |
| `qtr2` | `stride<=2` (`[5,11,17]`) | `228.57` | `41.445` | `402.04 / 510.47` | `0.5999` | `388.64` | `44.451` | `472.05 / 651.74` | `0.6991` |
| **Mean** | **`stride<=2` (`[5,11,17]`)** | **`228.69`** | **`41.621`** | **`403.75 / 522.29`** | **`0.5984`** | **`385.82`** | **`44.810`** | **`481.84 / 657.43`** | **`0.6991`** |

### 3. `pacing` (1.5 req/s Poisson arrivals, 25% ~33K-token long prompts + 75% short prompts, 169 measured requests)

| Boot | Arm | Short TTFT p95 (s) | Long TTFT p95 (s) | Overall TTFT p95 (s) | ITL p50 / p95 / p99 (ms) | Max gap (s) | Fairness | Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctrl1` | `r3` control | `1.8696` | `28.9272` | `26.7729` | `648.30 / 1042.67 / 1074.52` | `1.0869` | `0.7915` | `217.69` |
| `ctrl2` | `r3` control | `1.9568` | `30.0627` | `27.9201` | `607.64 / 1042.62 / 1096.43` | `1.1027` | `0.8005` | `219.35` |
| **Mean** | **`r3` control** | **`1.9132`** | **`29.4950`** | **`27.3465`** | **`627.97 / 1042.65 / 1085.48`** | **`1.0948`** | **`0.7960`** | **`218.52`** |
| `bal1` | `[20]` @ `stride=4` | `1.8546` | `30.5173` | `26.5089` | `614.01 / 1014.94 / 1050.86` | `1.0703` | `0.8029` | `215.56` |
| `bal2` | `[20]` @ `stride=4` | `1.9069` | `28.0620` | `24.5036` | `638.90 / 1012.18 / 1040.91` | `1.0804` | `0.8090` | `214.41` |
| **Mean** | **`[20]` @ `stride=4`** | **`1.8808`** | **`29.2897`** | **`25.5063`** | **`626.46 / 1013.56 / 1045.89`** | **`1.0754`** | **`0.8060`** | **`214.99`** |
| `qtr1` | `stride<=2` (`[5,11,17]`) | `1.2945` | `68.5277` | `62.7190` | `470.97 / 680.56 / 735.14` | `0.7851` | `0.6933` | `229.93` |
| `qtr2` | `stride<=2` (`[5,11,17]`) | `1.3212` | `74.2830` | `67.6111` | `465.62 / 680.75 / 717.48` | `0.7609` | `0.7060` | `232.25` |
| **Mean** | **`stride<=2` (`[5,11,17]`)** | **`1.3079`** | **`71.4054`** | **`65.1651`** | **`468.30 / 680.66 / 726.31`** | **`0.7730`** | **`0.6997`** | **`231.09`** |

## Memory observations

End-of-run `MemAvailable` on 4 KiB pages (`spark-0013..0016`) stayed virtually identical across all 6 boots:
- Head (`spark-0013`): `10.49–10.55 GiB` (`10,998,388`–`11,060,448 kB`), `> 7.4 GiB` above the `3 GiB` steady guard.
- Workers (`spark-0014..0016`): `11.93–12.61 GiB` (`12,509,688`–`13,227,524 kB`).

## Conclusion — Drop both arms; keep `candidate-90` / `r3` schedule

1. **CED compute-weight symmetry (`bal` rejected):** In DeepSeek-V4.1-Flash's CED architecture, only the **21 encoder layers (`0..20`)** compute over the full prompt chunk (`8,192`–`16,768` tokens), whereas the **19 decoder layers (`21..39`)** run over only the `128`-token `PromptReplay` window (`< 35 ms` total). Shifting `stride = 4`'s single pause from `[11]` to `[20]` put `20/21` (`95.2%`) of the prompt work into `(0, 20)`, raising `sessions` `ITL p99` from `620 ms` to `905 ms` (`+46%`) at C32 and from `684 ms` to `952 ms` (`+39%`) at C64. Left-slicing `(2, 5, 8, 11, 14, 17, 20)` at `[11]` was already the exact `52% / 48%` compute midpoint (`11` full-prompt encoder layers vs `10` full-prompt encoder layers + 128-token decoder tail).
2. **Single-pipeline throughput/queueing vs `ITL p99` conservation law (`qtr` rejected):** Capping pause thinning at `stride = 2` (`[5, 11, 17]`, `4` equal ~25% CED encoder compute quarters) cut `ITL p95` by `-31%..-35%` (`587 -> 404 ms` on `sessions C32`, `1,043 -> 681 ms` on `pacing`) and `pacing` short-prompt `TTFT p95` by `-32%` (`1.91 -> 1.31 s`), **but** inserting `3` interleaved decode steps per chunk instead of `1` drained active decodes at narrower batch widths (`sessions C32` `-7.8%` from `248.1` to `228.7 tok/s`; `C64` `-6.5%` from `412.8` to `385.8 tok/s`), worsened `sessions` `TTFT p95` by `+21%..+32%` (`34.5 -> 41.6 s` at C32, `33.9 -> 44.8 s` at C64), and blew up `pacing` long-prompt `TTFT p95` by **`2.42x`** (`29.5 -> 71.4 s`, fairness `0.796 -> 0.700`).
3. **`r3`'s 3-gear schedule (`[2..20]` at `<= 2` budgets -> `[5, 11, 17]` at `2..4` budgets -> `[11]` at `> 4` budgets) is Pareto-optimal on a co-hosted TP group:** It preserves `0.41 s` `decode_p99_stall_s` and `0.59 s` `probe_ttft_p50_s` under light/moderate prefill contention (`prefill_stall`), uses `4` equal CED quarters on medium bursts, and shifts to the `50% / 50%` `[11]` midpoint under heavy saturation so multi-session throughput (`248 / 413 tok/s`) and long-prompt queueing (`29.5 s` vs `71.4 s`) do not collapse. Eliminating the remaining heavy-saturation `~620 ms` gap without throughput loss requires disaggregating prefill and decode onto separate node pools rather than retuning single-pool pause boundaries.
