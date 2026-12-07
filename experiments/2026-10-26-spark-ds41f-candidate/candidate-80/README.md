# candidate-79

Consolidated release-candidate build unifying all verified `candidate-78` (through `r28`) and post-`r28` cross-shape A/B improvements across all 16 shapes (`tp4-ring`, `pp2-tp2-ring`, `tp3-triangle`, `tp3-triangle-4k`, `tp2-direct`, `tp1`, `tp2..tp8-switched`, `pp2-tp2/3/4-switched`) under one clean image (`spark-ds41f:candidate-79`) and consistent per-fabric configuration.

## Changes Over `spark-ds41f-1126` / `candidate-78-r28`

1. **Runtime & kernel stack (`candidate-78-r28` tree):**
   - Canonical vLLM `de7cf7f8cb5d` + 10 seam patches + `packages/spark_ds41` (`99c4580ac208...`), TileLang `v0.1.16` (`0013` ws mbarrier fix + UMA memory-aware JIT prepare), `sparknet v0.6.0` (event-driven futex RoCE proxy), NCCL `v2.32.3-1`.
   - Expert offload resident-first decode overlap (`VLLM_DS41_EXPERT_RESIDENT_FIRST=1`), non-draining `ensure_active()`, opt-in cross-layer lookahead (`VLLM_DS41_EXPERT_LOOKAHEAD=0` default), all-dynamic LFU (`VLLM_DS41_EXPERT_STATIC_SLOTS=0`, `VLLM_DS41_EXPERT_HALF_LIFE=32`), and data-calibrated adaptive verification (`tp1`: `row_cost=0.25`, `DEAD_ROWS_TAU=0.45`; `tp2-direct`/`tp2-switched`: `row_cost=0.12`, `DEAD_ROWS_TAU=0.30`).
   - `APIServer` / detokenizer / renderer CPU affinity fix (`efd4a34cac0`): excludes `NCCL_PROXY_CPUSET=0-4` efficiency cores from `api_server_cpus`, pinning `APIServer` strictly to Cortex-X925 (`15-16`) while keeping NCCL proxy threads isolated on A725 (`0-4`).
2. **Universal GB10 L2 NCCL buffer law (`MAX_NCHANNELS × NCCL_BUFFSIZE ≤ 24 MiB`):**
   - Switched (`≤8 ch`, all 10 shapes): `NCCL_BUFFSIZE=2097152` (`16 MiB` total, `CUMEM=0`).
   - Switchless ring (`4 ch`, `tp4-ring`, `pp2-tp2-ring`): `NCCL_BUFFSIZE=4194304` (`16 MiB` total).
   - Switchless direct / triangle (`6 ch`, `tp3-triangle`, `tp3-triangle-4k`, `tp2-direct`): `NCCL_BUFFSIZE=4194304` (`24 MiB` total, `CUMEM=0`), dropping stale `v2.30` overrides (`NCCL_P2P_NET_CHUNKSIZE`, `NCCL_THREAD_THRESHOLDS`, `NCCL_MIN_TRAFFIC_PER_CHANNEL`). Verified via same-`O13` ABBA on `tp3-triangle` (`+0.60%` prefill at `32K`/`262K`, `-24 MiB` GPU RAM, `c8` `170.01` vs `169.45 tok/s` at matched `O13`) and `tp2-direct` prefill parity (`2,166` vs `2,167 tok/s`).
3. **Unified allocator across all 16 shapes (`tp3-triangle-4k`):**
   - Drops `expandable_segments:True` from `PYTORCH_CUDA_ALLOC_CONF` on `tp3-triangle-4k` (all 16 shapes now use `garbage_collection_threshold:0.6`), activating the contiguous CUDA pool on 4 KiB pages. Verified on `7.0.0-1019-nvidia`: `97.5 GiB` contiguous pool pre-allocated in `3.41 s` (`front_clean=True`), `8.23 GiB` free, `8x24@4K = 21.630 ms`, `8x48@4K = 26.850 ms`, `32K` prefill `6,586 tok/s`, zero failures.
4. **Dead-knob cleanups:**
   - Unsets `NCCL_LL128_BUFFSIZE` on all 15 multi-node shapes (unused with `NCCL_PROTO=^LL128`).
   - Unsets redundant `VLLM_DS41_EXPERT_DYNAMIC_SLOTS` and unused `VLLM_DS41_EXPERT_FAST_LOOKAHEAD` on `tp1`, `tp2-direct`, and `tp2-switched`.
   - Keeps `VLLM_DS41_L2_PREFETCH_WO_BANDS=17-32=10` on `pp2-*` (A/B showed `+0.08%` on `pp2-tp2-switched` and `-0.17%` on `pp2-tp3-switched`, neutral) and `tp1` at `108` slots (`7.09 GiB` free, `4.09 GiB` margin above 3 GiB memguard).

## Image & Lock

- Image: `spark-ds41f:candidate-79-r2` (adds PR `#1362` `prompt_token_ids` slice fix for Issue `#1356` and PR `#1338` Anthropic streaming `message_start` usage guard as `vllm/0016`)
- Lock: `experiments/2026-10-26-spark-ds41f-candidate/candidate-79/upstreams.lock.json`
- Branch: `candidate-79`
