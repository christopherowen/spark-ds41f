# vLLM v0.36.0 + One-Spark 8-Seat & Device-Slot Expert Offload (`r7`, `2026-12-26`)

## Base & Image

- Base merge: `00dec7987c3` (`exp/2026-12-25-vllm-0.36.0`, `r6`) + `d1f446b3c8f` (`exp/2026-12-26-one-spark-seats`).
- Image: `spark-ds41f:exp-vllm-0-36-0-r7` (`local.spark-ds41f.spark_ds41.tree = a761b6c443388d066c7039262d9c2a6727b8ee7e6554e6eafe5b31c8381f3a2f`, `_expert_slots_reader` ABI 9 baked into `/opt/spark-ds41f/native`, zero runtime source mounts).

## Shape Updates Over `r6`

1. **`tp1` (`tp1.json` / `tp1-dev.json`):**
   - `sizing`: `max_num_seqs = 8` (`1–48` PIECEWISE CUDA graphs), `max_num_batched_tokens = 32816` (`long_prefill_token_threshold = 32768`, 256-token block-aligned), `kv_cache_memory_bytes = 2,751,463,424` (`2.5625 GiB` GPU KV + `128 GiB` NVMe KV ring).
   - `expert_offload`: `global_slots = 5346`, `slot_memory = "device"`, `prefill_next_use = true`, `prefill_scratch_in_slots = true`, `prefill_memory_slots = 400`, `pair_eviction = true`.
   - `scheduler.prefill_layer_segments`: `min_tokens = 4096`, `max_tokens = 8192`.
   - `speculative.adaptive_verification_row_cost = 0.38` (with live-row `OnlineStepCostModel` across all stream counts and uncapped NVMe break-even cutoff).
2. **`tp2-direct` & `tp2-switched` (`tp2-direct.json`, `tp2-switched.json`):**
   - `expert_offload.slot_memory = "device"` (L2-cached `cudaMalloc` resident expert slots with 192 MiB pinned staging ring + async copy stream in `_reader.c`).
3. **`tp3-*` & `tp4..tp8`:**
   - Unchanged runtime settings (all new expert-offload options are opt-in and off when `expert_offload` is disabled).
