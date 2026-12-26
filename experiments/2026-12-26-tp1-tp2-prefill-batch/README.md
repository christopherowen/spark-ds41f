# `tp1` `16K` and `tp2` `32K` Prefill Batch Sizing (`2026-12-26-tp1-tp2-prefill-batch`)

## Base & Image

- **Base deployment commit:** `4a931a407323242df3b20d749a490745ae3e10a1` (`exp/2026-12-25-vllm-0.36.0`)
- **Qualified image:** `spark-ds41f:exp-vllm-0-36-0-r6` (`spark_ds41.tree` `d1e5c348e624dc9eceb913ac7d6bcbb7325a2be96979cd45e0b60f6055d16d14`)
- **Quality:** Lossless (`0-ULP` target numerics; pure chunk-budget and memory-sizing recipe overlay, zero code or weight change).

## Motivation & Single Intended Variable per Shape

On expert-offloaded shapes (`tp1` and `tp2-*`), cold prefill is dominated by streaming non-resident MoE weights from NVMe (`~67 GiB`/pass on `tp1`, `~10.0 GiB/s` p50 `nvme0n1` read throughput during live 1-hour `AgentX` `c=4`).

1. **`tp1`: `4K` (`max_num_batched_tokens = 4120`, `lptt = 4096`) -> `16K` (`max_num_batched_tokens = 16408`, `lptt = 16384`):**
   - Cuts full-model NVMe expert streaming passes per cold prompt by up to `4x` (`128 -> 32` chunks at `512K`, `8 -> 2` chunks at `32K`) and fits multi-turn agent deltas (`AgentX` `uncached_tokens.p90 = 6,209`) in a single prefill pass instead of two.
   - **Coupled sizing invariants (required for `1M` context and `memory_gib = 118`):**
     - `sizing.kv_cache_memory_bytes`: `1,610,612,736` (`1.50 GiB`) -> `2,013,265,920` (`1.875 GiB`), because two `16,384`-token in-flight SWA prefill chunks require `3,840` transient blocks on top of `4,142` resident blocks for a `1,048,576`-token context (`7,982` blocks > `7,069` at `1.50 GiB`; `1.875 GiB` provides `8,836` blocks = `1.21x` full `1M` contexts).
     - `expert_offload.global_slots`: `5,480 -> 5,200` (`-280` slots = `-4.65 GiB`, `-5.11%` of pool). Hardware screening at `5,340` slots (`-140` slots) on a 4 KiB-page host (`spark-0013`) booted cleanly (`4.85 GiB` `MemAvailable`) but tripped `steady memguard` (`1.53 GiB < 2.00 GiB`) on the first `16,408`-row mixed prefill+decode step due to lazy `3.32 GiB` `_PausedPrefillCarry` and CUDA caching-allocator expansion; `5,200` slots adds `+2.33 GiB` headroom (`>= 3.7 GiB` min `MemAvailable` on 4 KiB pages, `>= 5.8 GiB` on 64 KiB `memory-saver`).
     - `scheduler.prefill_layer_segments.min_tokens`: `2,048 -> 4,096` (matching `tp2-*` so `>= 4,096`-token chunks interleave 1 decode step between each of the 8 layer segments).

2. **`tp2-direct` & `tp2-switched`: `16K` (`max_num_batched_tokens = 16432`, `lptt = 16384`) -> `32K` (`max_num_batched_tokens = 32816`, `lptt = 32768`):**
   - Halves NVMe expert streaming passes on 2-node offloaded shapes while keeping `16,384` SP rows/rank (`extend` attention remains query-tiled at `<= 8,192` rows).
   - **Coupled sizing invariants:**
     - `environment.SPARKNET_ROCE_DIRECT_MESH_MB`: `"320"` -> `"704"` so `DirectMesh` (`allgather_arena_bytes = 352 MiB`, `exchange_arena_bytes = 352 MiB`) satisfies both `total_zc_bytes (168.75 MiB) <= allgather_arena_bytes // 2 (176.0 MiB)` (`use_zero_copy_ag = True` in `run_ab_ffn_sp`) and `can_banded_exchange` (`320.47 MiB <= 352.0 MiB`) across the full `32,816`-row mixed-step envelope.
     - `sizing.kv_cache_memory_bytes`: unchanged at `3,221,225,472` (`3.00 GiB`/rank = `14,138` blocks = `1.56x` full `1M` contexts including `7,680` transient `2 × 32K` blocks).
     - `expert_offload.global_slots`: `10,240 -> 9,760` (`-480` slots = `-3.99 GiB`/rank, `-4.69%` of pool) to accommodate `+384 MiB` DirectMesh and the `3.32 GiB`/rank `16,408`-SP-row mixed-step workspace/carry expansion across both 64 KiB and 4 KiB-page hosts.

## Arms & Commands

```bash
# Preflight validation
for p in tp1-4k tp1-4k-dev tp1-16k tp1-16k-dev tp2-direct-32k tp2-direct-32k-dev tp2-switched-32k tp2-switched-32k-dev; do
  bin/spark --cluster-config "experiments/2026-12-26-tp1-tp2-prefill-batch/${p}.json" doctor
done

# 2-boot tp1 A/B (4K control vs 16K candidate, empty KV cache every boot)
bin/spark --cluster-config experiments/2026-12-26-tp1-tp2-prefill-batch/tp1-4k-dev.json cluster start --replace --empty-kv-cache --apply
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config experiments/2026-12-26-tp1-tp2-prefill-batch/tp1-4k-dev.json bench --full --output results/private/bench/tp1-4k-b1

bin/spark --cluster-config experiments/2026-12-26-tp1-tp2-prefill-batch/tp1-16k-dev.json cluster start --replace --empty-kv-cache --apply
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config experiments/2026-12-26-tp1-tp2-prefill-batch/tp1-16k-dev.json bench --full --output results/private/bench/tp1-16k-b1

# 2-boot tp2-direct / tp2-switched 32K qualification
bin/spark --cluster-config experiments/2026-12-26-tp1-tp2-prefill-batch/tp2-direct-32k-dev.json cluster start --replace --empty-kv-cache --apply
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config experiments/2026-12-26-tp1-tp2-prefill-batch/tp2-direct-32k-dev.json bench --full --output results/private/bench/tp2-direct-32k-b1
```

## Results

*(Measurement runs in progress; every boot and unfavorable or favorable point will be recorded below.)*
