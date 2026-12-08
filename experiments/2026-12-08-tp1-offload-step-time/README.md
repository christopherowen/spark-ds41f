# TP1 / TP2 Expert-Offload Decode Step-Time Decomposition and Optimization

- **Date:** 2026-12-08
- **Base commit:** `2eefcbfd043` (`candidate-81` initial offload startup baseline)
- **Measured commit / image:** `spark-ds41f:candidate-81-r5` (`sha256:f392e02b393269e807906c937409b72e4d4af17d84017105192f0ff174f13212`)
- **Node:** `dgx4` (`TP1`, `VLLM_DS41_EXPERT_GLOBAL_SLOTS=5400`, `VLLM_DS41_OFFLOAD_DSPARK=1`, `VLLM_USE_BREAKABLE_CUDAGRAPH=1`)

## Hypotheses & Isolated Levers

1. **`VLLM_DS41_EXPERT_FAST_HOST_ROUTE` (`arm-100-fast-host.json` vs `arm-000-baseline.json`):**
   Replace the 40x/step `topk_ids.detach().cpu().numpy()` pageable host copy + NumPy hit/miss masking + `O(slots)` NumPy `partition`/`argpartition` victim search with pre-allocated zero-copy pinned `topk_ids` staging, single-pass C99 `decode_split_routes`, and zero-allocation C99 `pool_select_victims` (`nth_element_i64` + bounded max-heap). Instrument per-step `host_sync_ns` and `host_route_evict_ns`.

2. **`VLLM_DS41_EXPERT_DEFER_SHARED_PASS0` (`arm-110-shared-pass0.json` vs `arm-100-fast-host.json`):**
   With `VLLM_USE_BREAKABLE_CUDAGRAPH=1`, `SharedFusedMoE._stream` is disabled and `shared()` previously executed inside the captured preamble *before* the eager break and *before* `submit_pool_reads`, preventing `shared_experts` from overlapping demand `w13` NVMe DMA. Defer `shared_experts` execution into `Pass 0` *after* `submit_pool_reads` on both mixed and 100%-miss decode layers.

3. **`VLLM_DS41_EXPERT_PRIORITY_IO` (`arm-111-priority-io.json` vs `arm-110-shared-pass0.json`):**
   Prevent `nowait_decode` draft background misses (up to 18 whole experts) and behind-demand lookahead (up to 6 whole experts) from head-of-line blocking subsequent target demand `w13` reads in the single FIFO `io_uring`. Queue captured draft misses in software and drain at most 2 in flight only when no demand read or cold lookahead is active; cap behind-demand lookahead to 1 expert (`max_bg_inflight=2`) on single-miss layers and 0 when `>= 2` demand `w2` reads are already queued. Instrument `w13_wait_bg_busy_ns` vs `w13_wait_bg_idle_ns`.

## Screening Commands

```bash
for ARM in arm-000-baseline arm-100-fast-host arm-110-shared-pass0 arm-111-priority-io; do
  CFG="experiments/2026-12-08-tp1-offload-step-time/${ARM}.json"
  bin/spark --cluster-config "$CFG" cluster start --replace --apply
  bin/spark --cluster-config "$CFG" bench --suites quality,decode \
    --concurrency 1 --decode-cases prose,code,precision \
    --min-samples 3 --max-samples 3 --cool-below 49 --compare none \
    --output "results/private/bench/exp-tp1-${ARM}"
  docker logs spark-ds41f 2>&1 | grep '\[expert_pool_timing\]' | tail -n 12
  bin/spark --cluster-config "$CFG" cluster stop --apply
done
```

## Results

*(Pending live run on `dgx4`.)*
