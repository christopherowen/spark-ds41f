# candidate-81 (`spark-ds41f-1209`)

Promoted on `2026-12-09` as `spark-ds41f-1209` ([manifests/baselines/2026-12-09-spark-ds41f-1209.json](../../../manifests/baselines/2026-12-09-spark-ds41f-1209.json), [releases/spark-ds41f-1209/](../../../releases/spark-ds41f-1209/), [release-notes.md](../release-notes.md)). Built as `spark-ds41f:candidate-81-r11` (retagged `spark-ds41f:1209`) across all 16 configured shapes (`15` qualified: `tp4-ring`, `pp2-tp2-ring`, `tp3-triangle`, `tp3-triangle-4k`, `tp2-direct`, `tp1`, `tp2..tp8-switched`, `pp2-tp2-switched`, and `pp2-tp3-switched`; 8-node `pp2-tp4-switched` remains `--unqualified-shape` because `spark-0014` hit a warm-reboot EC clock latch) with pure-TileLang runtime kernels, coalesced V2 per-step decode overhead, bank-conflict-free `indexer_score_v41` (`REG:144 STACK:0`), pre-sized post-compaction contiguous CUDA pools, `GlobalExpertSlotPool` + graphed DSpark offload on `tp1`/`tp2-*`, uneven-TP (`tp5..tp8-switched`) zero-shard/zero-tail elimination and water-filling shard placement, opt-in Cluster-0 efficiency-core parking (`tp6..tp8-switched`), and numerical blast-radius containment.

## Changes Over `candidate-79`

1. **Cross-shape PyTorch / workspace / allocator memory reclamation (all 16 shapes, `0-ULP`):**
   - Stages MoE prefill routes inside `WorkspaceManager` with single-pass pooled prefill up to `48` cold experts (`2.50 -> 1.05 GiB` workspace on `tp1`, `-1.45 GiB`).
   - Streams offloaded target and DSpark expert packs via bounded meta-device staging (`-0.74 GiB`).
   - Trims RoPE `cos_sin_cache` tables to `max(4096, max_model_len + 1024)` (`-0.41 GiB` on `262K`-context shapes).
   - Tightens post-evacuation contiguous CUDA pool sizing (`torch_allocator_slack = 0.26 GiB`, `-0.35 GiB`).
2. **Unified `GlobalExpertSlotPool`, graphed DSpark offload, and `TP1` / `TP2` tuning (`tp1`, `tp2-direct`, `tp2-switched`):**
   - `GlobalExpertSlotPool` across all `40` target MoE layers (+ `3` DSpark MoE layers with `96` slots on single-rank `tp1`): `5,120` target slots on `tp1`, `10,120` target slots/rank on `tp2-direct`, and `9,600` target slots/rank on `tp2-switched` (`+ 100%` resident `384` DSpark experts in cross-rank lockstep on TP2) under `memguard_gib = 2`, `--memory=118g`, `--renderer-num-workers = 2`, and `3.00 GiB` KV (`2,992,620` tokens = `11.42x` `256K` context), with LRU-windowed decayed-LFU eviction (`LRU_WINDOW_FRAC=0.50`, `HALF_LIFE=32`, `STATIC_SLOTS=0`) and current-chunk prefill recency protection (`24` rows).
   - Breakable PIECEWISE target CUDA graphs + FULL DSpark draft and 33-shape context KV CUDA graphs + `nowait_decode` draft background promotion + overlapped behind-demand TileLang router lookahead (`LOOKAHEAD=1`, `CAP=2`, `TOPK=6`, `drafts = 5`).
   - Verified 2-boot `tp1` (`dgx3`): `c-hashtable` `24.65 tok/s`, `py-lru` `19.96 tok/s`, `en-story` `14.63 tok/s`, `zh-essay` `15.56 tok/s`, `code-c4-same` `84.60 tok/s`, `prose-c4-same` `52.75 tok/s`, `262K` prefill `2,707.5 tok/s`, `min_mem_avail_gib = 3.23 / 3.06 GiB` (`> 3.00 GiB` `MemoryWatch` floor).
3. **Uneven-TP zero-shard / zero-tail elimination, `0`-head attention skip, and water-filling shard placement (`tp5..tp8-switched`, `0-ULP`):**
   - Fast-skips `0`-column MoE shards (`TP7`: `-3.9 GiB` weights/workspace and zero FFN kernel launches on that shard) and trims partial zero-padded MoE tails (`TP5`: `512 -> 256` `-50%` routed & shared; `TP8`: `320 -> 128` `-60%` routed and `320 -> 64` `-80%` shared).
   - Skips dead `0`-head attention `_front`, SWA KV DRAM writes (non-SP and SP prefill), local-only `fused_wqa_wkv` (DSpark draft layers and `rows > 64`), `DSpark` `precompute_and_store_context_kv`, and dead L2 prefetch segments on `TP5`, `TP6`, and `TP7`.
   - Rotates `0`-head attention (`o_groups`) and uneven MoE logical shards across physical TP ranks via deterministic per-layer water-filling (`packages/spark_ds41/spark_ds41/model/placement.py`), flattening thermal duty and reducing peak per-rank weight RAM by `-1.02 GiB` (`tp7-switched`), `-0.72 GiB` (`tp5-switched`), `-0.38 GiB` (`tp6-switched`), and `-0.29 GiB` (`tp8-switched`), while keeping `TP1..TP4` at identity placement for `0-ULP` rank-order reduction parity and single-shape per-rank attention I-cache.
4. **GB10 Cluster-0 Cortex-X925 thermal core parking (`tp6..tp8-switched`):**
   - When `VLLM_ROCE_AUX_EFFICIENCY_CORES=1` is set (`tp6/7/8-switched.json`), parks non-IO auxiliary worker polling threads on `A725 (0..4)` (`5/5` Cluster-0 X925 cores `5..9` parked), while keeping `0..4` dedicated exclusively to `NCCL_PROXY_CPUSET` and `5..9` dedicated to worker auxiliary / `engram-reader` threads on `tp3/4/5` and `pp2-*`.
5. **Pure-TileLang runtime, coalesced V2 per-step decode overhead, `indexer_score_v41` spill/conflict elimination, and pre-sized contiguous CUDA pools (`0-ULP`):**
   - Replaces all remaining active runtime `@triton.jit` kernels (`OnlineAcceptanceEstimator`, `expert_slots/cache.py`) with pre-declared `@tilelang.jit` kernels (`tilelang/acceptance.py`, `tilelang/expert_offload.py`), coalesces per-step RoCE `"spin"` leases into a single GPU-stream-ordered tail release across all TP ranks, pools `AsyncOutputRing` / `SinkSampler` / `AdaptiveVerificationManager` rings, and stamps `idle_burst_size` for zero-wait `EngineCore` burst drain completion.
   - Eliminates all `contrib_bf16` SMEM bank conflicts (`40`-`bf16` stride + `((p_row >> 3) & 3)` swizzle) and lowers SM121 register footprint (`REG:156 -> 144 STACK:0` on `R=3`, `REG:164 -> 160 STACK:0` on `R=4` blockmax) in `indexer_score_v41` and `indexer_score_blockmax_v41`.
   - Pre-sizes `_preallocate_contiguous_cuda_pool` upfront from `hf_text_config` / `parallel_config` / `engram_config` (plus 4 KiB `_try_thp_buddy_defrag`) so all 16 shapes retain their post-compaction contiguous pool without a second in-container evacuation/resize.
6. **Numerical blast-radius containment and sticky-CUDA-error teardown hardening:**
   - Replaces device-wide `T.device_assert` in `route_partials` and `moe_topk_gate_forward` with warp-wide non-finite row quarantine (`topk_idx = -1, topk_weights = 0.0`) so a single corrupted request row never triggers sticky `CUDA_ERROR_ASSERT` across concurrent requests.
   - Adds `quarantine_corrupt_requests` + `SinkOutcome.CORRUPTED` (`runner/mixin.py`, `tilelang_sampling.py`, `scheduler/mixin.py`) to detect non-finite active `sample_hidden_states` or runaway residual overflow (`>= 1e8`), suppress uncommitted tokens/KV prefix-cache publication, and terminate only the offending request with `FINISHED_ERROR`.
   - Guards `LayerProgress` against non-final recurrent loop passes (`_skip_late_admission_record`) and hardens `_release_contiguous_cuda_pool` against sticky CUDA context errors during `Worker.shutdown()`.

## Image & Lock

- Image: `spark-ds41f:candidate-81-r11`
- Lock: `experiments/2026-10-26-spark-ds41f-candidate/candidate-81/upstreams.lock.json`
- Experiment records:
  - `experiments/2026-12-07-c80-tp1-offload-ab/README.md`
  - `experiments/2026-12-07-c80-fixed-step-overhead/README.md`
  - `experiments/2026-12-07-c80-real-rows-decode/README.md`
- Branch: `candidate-81`

### Release-candidate additions carried from `candidate-80-r35`
- Retired legacy kernel backend completely removed (`0` active Triton/CuTe kernels, `0` eager `cutlass`/`flashinfer`/`triton` startup imports).
- SM-wave MoE decode fusion/PDL threshold (`LATE_TRIGGER_WAVES = 28`), `1M` unified-page `sonar engine --real-rows` KV pool layout, and all-rank `collective_rpc` queue draining (`vllm/0019`).
- Session-held RoCE `"spin"` lease (`_RoceBusyLeaseController`) and Order-13 hot-tier / domino-repack contiguous pool placement (`2 MiB` sub-`512 MiB` `Unmovable` soak + masked `large_pool` tail holes).
