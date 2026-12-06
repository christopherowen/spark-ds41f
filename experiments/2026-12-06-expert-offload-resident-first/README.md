# Expert offload: resident-first decode overlap, all-dynamic LFU, and opt-in lookahead

- **Date:** 2026-12-06
- **Base commit:** `7a23adf0c3b` (`spark-ds41f:candidate-78-r26`)
- **Implementation commits:** `2cd7ff8acf9`, `acd421ef9da`, `fa39c877768` (`spark-ds41f:candidate-78-r27`)
- **Affected shapes:** `tp1`, `tp2-direct`, `tp2-switched` (`VLLM_DS41_EXPERT_SLOTS > 0`; no-op on `tp3..tp8` and `pp2-*`)

## Motivation and telemetry

On `candidate-78-r26`, `tp1` and `tp2-direct` multi-stream decode (`c2`/`c4`) beat published `spark-ds41f-1126` by `+3%` to `+9.2%`, while `code-c1` dipped `-1.50%` (`tp1`) and `-2.45%` (`tp2-direct`). Direct per-layer instrumentation of `ExpertSlotCache` and `_reader.c` on `dgx1` (`tp1`, 256 tokens `code-c1`, `34.986 s`, `7.32 tok/s`) showed:

1. **68.5% of wall time was NVMe wait:** `w13_wait = 18.28 s` (52.2%), `w2_wait = 5.70 s` (16.3%), total non-NVMe GPU/host time `11.0 s`.
2. **Unnecessary `ROLE_ALL` drain before demand misses:** `ensure_active()` called `wait_role(ROLE_ALL)` before submitting demand misses on `2,251 / 2,570` miss calls (`87.6%`), adding `2.091 s` (6.0% of wall) of pure stall.
3. **Queue-priority inversion and bandwidth waste from `k=6` cross-layer lookahead:** `ExpertSlotCache.run()` submitted speculative lookahead reads for layer `L+1` *ahead of* layer `L`'s own demand misses onto the same saturated NVMe queue. Measured precision by lookahead rank (`0..5`) was `[89.4%, 75.4%, 58.3%, 44.5%, 30.4%, 22.3%]` (`50.91%` overall), wasting `113.3 GB` (`32.8%` of all `345.8 GB` read) and causing `+15.0%` extra cache-pollution misses by evicting warm dynamic LFU experts.
4. **Resident-first overlap opportunity:** `2,570 / 2,570` (`100%`) of miss calls also had resident hit experts and the shared expert idle while `w13` DMA ran.
5. **Static slot lock-in:** Offline exact `CountDecayLFU` simulation on recorded `code`, `prose`, and 4-stream mixed (`c4`) traces showed locking `60` of `108` slots static (`st60_hl64`) increased misses by `+21.7%` (`code`), `+23.1%` (`prose`), and `+18.1%` (`c4`) compared to an all-dynamic cache (`static_slots=0`, `half_life=32`) initialized from the `multidomain` hotlist.

## Controlled in-process ablations on `dgx1` (`tp1`)

All arms verified bit-exact token output (`exact == True`, temperature `0.0`).

### Experiment 1: drain removal, lookahead top-k, and Resident-First prototype (192 tok `code` / `prose`)

| Arm | `code` tok/s | vs Base | `code` GB | `code` `w13`/`w2` s | `prose` tok/s | vs Base | `prose` GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_base_k6` (`r26`) | `7.23` | ref | `267.6` | `13.09 / 4.89` | `8.47` | ref | `211.9` |
| `02_nodrain_k6` | `7.74` | `+7.1%` | `251.4` | `13.36 / 3.30` | `8.62` | `+1.8%` | `207.6` |
| `03_nodrain_k4` | `8.91` | `+23.2%` | `203.8` | `10.54 / 3.25` | `9.67` | `+14.2%` | `164.0` |
| `04_nodrain_k3` | `9.27` | `+28.2%` | `190.5` | `9.60 / 3.45` | `10.03` | `+18.4%` | `149.5` |
| `05_nodrain_k0` | `10.21` | `+41.2%` | `164.6` | `7.49 / 4.33` | `10.81` | `+27.6%` | `130.5` |
| `06_nodrain_k6_r80` | `7.88` | `+9.0%` | `246.4` | `13.19 / 3.21` | `8.65` | `+2.1%` | `207.2` |
| `07_resfirst_k6` | `7.93` | `+9.7%` | `247.6` | `11.44 / 3.09` | `8.70` | `+2.7%` | `207.0` |
| `08_resfirst_k4` | `9.10` | `+25.9%` | `201.7` | `8.60 / 3.10` | `9.64` | `+13.8%` | `165.7` |
| `09_resfirst_k0` | `10.43` | `+44.3%` | `164.8` | `5.36 / 4.27` | `11.03` | `+30.2%` | `130.4` |

### Experiment 2: exact offline cache simulation (`num_slots = 108`) and post-FFN lookahead check

| Policy | `code` misses | vs `st60_hl64` | `prose` misses | vs `st60_hl64` | `c4` mixed misses | vs `st60_hl64` |
|---|---:|---:|---:|---:|---:|---:|
| `st60_hl64` (prior `tp1`) | `5,384` | ref | `5,597` | ref | `13,092` | ref |
| `st48_hl32` | `4,843` | `-10.0%` | `4,967` | `-11.3%` | `12,281` | `-6.2%` |
| `st32_hl32` | `4,486` | `-16.7%` | `4,616` | `-17.5%` | `11,659` | `-10.9%` |
| `st16_hl32` | `4,249` | `-21.1%` | `4,406` | `-21.3%` | `11,098` | `-15.2%` |
| `st0_hl32` | `4,215` | `-21.7%` | `4,304` | `-23.1%` | `10,720` | `-18.1%` |
| `st0_lru` | `4,170` | `-22.5%` | `4,283` | `-23.5%` | `10,732` | `-18.0%` |
| Belady OPT (`st0`) | `3,118` | `-42.1%` | `3,324` | `-40.6%` | `6,375` | `-51.3%` |

- Unfavorable arm recorded: post-FFN / pre-Attention (`x_attn_in`) lookahead had only `[26.4%, 22.9%, 20.0%, 17.4%, 14.6%, 11.7%]` precision (wrong norm space) and regressed `code` (`11.35 -> 10.28 tok/s`) and `prose` (`11.19 -> 9.95 tok/s`).
- Zero-sync Resident-First (`y0.index_select` + `torch.where`, removing `torch.nonzero` D2H syncs) gained `+2.2%` (`prose`: `10.95 -> 11.19 tok/s`) and `+2.3%` (`c4`: `10.61 -> 10.85 tok/s`).

### Experiment 3: all-dynamic LFU (`dynamic_slots=108`, `hl=32`) + zero-sync Resident-First + post-`w2` lookahead cap (clean physical resets between arms)

| Arm | `code` tok/s | `prose` tok/s | `c4` tok/s | `code` GB | `prose` GB | `c4` GB |
|---|---:|---:|---:|---:|---:|---:|
| `01_dyn108_k0` | `11.46` | `17.83` | `12.29` | `140.0` | `106.2` | `313.2` |
| **`02_dyn108_rf_k0`** | **`11.65`** | **`18.30`** | **`12.49`** | `140.1` | `106.5` | `310.5` |
| `03_dyn108_rf_postw2_cap1` | `11.60` | `18.30` | `12.40` | `141.1` | `108.0` | `312.3` |
| `04_dyn108_rf_postw2_cap2` | `11.54` | `18.18` | `12.37` | `141.8` | `108.9` | `314.6` |

`02_dyn108_rf_k0` won every workload cleanly; even `cap=1` post-`w2` lookahead paid more in per-layer D2H sync overhead than it saved on NVMe wait.

## Implementation (`spark-ds41f:candidate-78-r27`)

- `packages/spark_ds41/spark_ds41/expert_slots/cache.py`:
  - Zero-sync Resident-First decode overlap (`_run_resident_first_decode`, enabled by default via `VLLM_DS41_EXPERT_RESIDENT_FIRST=1`).
  - Non-draining `ensure_active()` (protects in-flight lookahead slots instead of unconditional `wait_role(ROLE_ALL)`).
  - Post-current-layer ordering for explicit `next_lookahead` calls.
  - All-dynamic LFU cold-boot prefill protection (`static_slots == 0`: top half of `initial_experts` starts above `hot_threshold`, and `_run_expert_centric_prefill` caps sweep batches to `max(48, dynamic_slots // 2)`).
- `packages/spark_ds41/spark_ds41/model/model.py`:
  - Opt-in `RouterLookaheadPredictor` wiring (`VLLM_DS41_EXPERT_LOOKAHEAD`, default `0`).
- `packages/spark_ds41/tests/kernels/moe/test_deepseek_v41_expert_slots.py`:
  - Added `test_resident_first_decode_and_all_dynamic_slots_bit_exact`; all 73 GPU/unit tests passed on `dgx1`.
- `experiments/2026-10-26-spark-ds41f-candidate/candidate-78/{tp1,tp2-direct,tp2-switched}.json`:
  - Set `VLLM_DS41_EXPERT_STATIC_SLOTS=0` and `VLLM_DS41_EXPERT_HALF_LIFE=32`.

## Live Sonar benchmarks (`r27` vs published `spark-ds41f-1126`)

### `tp1` (`results/private/bench/r27-tp1-check/bench.json` on `dgx1`)

- `quality`: LRU `5/5`, `min MemAvailable = 6.55 GiB`, `swap growth = 0.0 GiB`, `GPU max = 56.0 C`, `thermal slowdown = 0.0 ms`.
- `prose-c1`: `11.8 ± 6.8%` vs `9.2` (`+28.3%` faster; decode window `15.3` vs `11.3`, step `148.2` vs `202.3 ms`, `-26.7%`).
- `prose-c2`: `19.7 ± 0.5%` vs `15.8` (`+24.1%` faster; decode window `24.7` vs `20.9`, step `161.6` vs `194.5 ms`, `-16.9%`).
- `prose-c4`: `39.2 ± 7.8%` vs `30.3` (`+29.3%` faster; decode window `48.7` vs `39.6`, step `167.5` vs `201.4 ms`, `-16.8%`).
- `code-c1`: `12.0 ± 6.0%` vs `8.3` (`+44.1%` faster; decode window `15.9` vs `10.1`, step `178.3` vs `288.7 ms`, `-38.2%`).
- `code-c2`: `20.4 ± 1.0%` vs `14.3` (`+42.8%` faster; decode window `25.9` vs `18.7`, step `178.5` vs `245.5 ms`, `-27.3%`).
- `code-c4`: `40.8 ± 6.8%` vs `28.4` (`+43.6%` faster; decode window `51.6` vs `37.1`, step `182.3` vs `262.8 ms`, `-30.6%`).
- `prefill 32K`: `2,385.5 tok/s` (r2/r3 `2,492 / 2,528 tok/s`).

### `tp2-direct` (`results/private/bench/r27-tp2-check/bench.json` on `dgx1+dgx2`)

- `quality`: LRU `5/5`, `min MemAvailable = 7.45 / 9.61 GiB`, `swap growth = 0.0 GiB`, `GPU max = 58.0 / 57.0 C`, `thermal slowdown = 0.0 ms`.
- `prose-c1`: `35.3 ± 12.9%` vs `28.3` (`+24.6%` faster; decode window `38.3` vs `31.4`, step `61.6` vs `75.8 ms`, `-18.8%`).
- `prose-c2`: `59.1 ± 2.9%` vs `49.6` (`+19.3%` faster; decode window `63.6` vs `55.1`, step `62.5` vs `72.3 ms`, `-13.6%`).
- `prose-c4`: `118.4 ± 13.1%` vs `92.7` (`+27.7%` faster; decode window `128.1` vs `103.1`, step `67.5` vs `82.9 ms`, `-18.7%`).
- `code-c1`: `42.7 ± 12.3%` vs `31.8` (`+34.3%` faster; decode window `46.9` vs `35.9`, step `56.3` vs `74.8 ms`, `-24.7%`).
- `code-c2`: `65.0 ± 4.4%` vs `52.9` (`+22.9%` faster; decode window `70.4` vs `59.4`, step `60.8` vs `71.6 ms`, `-15.1%`).
- `code-c4`: `127.8 ± 14.1%` vs `93.5` (`+36.8%` faster; decode window `139.6` vs `104.0`, step `60.3` vs `84.2 ms`, `-28.5%`).
- `prefill 32K`: `4,589.2 ± 11.4%` vs `4,667.9` (`-1.7%`, `same`; steady r2/r3 `4,704 / 4,717 tok/s`).
- `prefix 32K`: cold `6.58 s` (vs `6.83 s`, `-3.7%` faster), warm `0.343 s`, hit rate `0.99`.

## Follow-up: recalculated `adaptive_verification_row_cost` A/B (`tp1-rc25.json`, `tp2-rc12.json`)

Derived directly from the measured marginal step-time slope on `r27`:

### `tp1` (`row_cost=0.25, DEAD_ROWS_TAU=0.45` vs `r27` `0.50/0.60`, `results/private/bench/r27-tp1-rc25/bench.json`)

- `prose-c1`: `11.6 ± 7.7%` vs `11.8` (`-1.3%`, `same`; decode `15.1`, `+26.2%` vs `1126`)
- `prose-c2`: `20.9 ± 1.2%` vs `19.7` (`+6.4%` faster; decode `26.6`, `+31.9%` vs `1126`)
- `prose-c4`: `41.7 ± 8.9%` vs `39.2` (`+6.2%`, `same`; decode `52.5`, `+37.5%` vs `1126`)
- `code-c1`: `12.1 ± 7.0%` vs `12.0` (`+0.3%`, `same`; decode `16.0`, `+45.1%` vs `1126`)
- `code-c2`: `21.3 ± 1.4%` vs `20.4` (`+4.6%` faster; decode `27.4`, `+49.1%` vs `1126`)
- `code-c4`: `42.8 ± 8.1%` vs `40.8` (`+5.0%`, `same`; decode `55.1`, `+50.7%` vs `1126`)

### `tp2-direct` (`row_cost=0.12, DEAD_ROWS_TAU=0.30` vs `r27` `0.25/0.45`, `results/private/bench/r27-tp2-rc12/bench.json`)

- `prose-c1`: `36.1 ± 11.8%` vs `35.3` (`+2.4%`, `same`; decode `39.4`, `+27.4%` vs `1126`)
- `prose-c2`: `63.5 ± 1.6%` vs `59.1` (`+7.4%` faster; decode `69.1`, `+28.1%` vs `1126`)
- `prose-c4`: `123.7 ± 14.4%` vs `118.4` (`+4.5%`, `same`; decode `134.8`, `+33.5%` vs `1126`)
- `code-c1`: `43.5 ± 11.3%` vs `42.7` (`+1.8%`, `same`; decode `48.2`, `+36.9%` vs `1126`)
- `code-c2`: `70.8 ± 6.3%` vs `65.0` (`+8.9%` faster; decode `77.6`, `+33.8%` vs `1126`)
- `code-c4`: `140.9 ± 14.9%` vs `127.8` (`+10.2%`, `same`; decode `156.1`, `+50.7%` vs `1126`)

Both recalculated `(row_cost, DEAD_ROWS_TAU)` settings adopted into `tp1.json`, `tp2-direct.json`, and `tp2-switched.json` alongside `spark-ds41f:candidate-78-r28`.
