# Address `real_rows=True` decode slowdown, TP3 `0-ULP` parity, and non-driver RoCE spin-lease lifetime in `candidate-80`

- **Date:** 2026-12-07
- **Base commit:** `49a45af08eb36b71ef27bd92a6ec289063cc3431` (`origin/candidate-80`, `spark-ds41f:candidate-80-r27`)
- **Reference baselines:**
  - `manifests/suites/2026-11-26-spark-ds41f-1126-tp3` (`spark-ds41f:1126` on `tp3-triangle`)
  - `manifests/baselines/2026-11-20-spark-ds41f-1120.json` (`spark-ds41f:1120` on switched 4 KiB hosts)
  - `results/private/suites/c79-tp3-triangle/c79-b2` (same-session `candidate-79` on `dgx1..dgx3`)
- **Cluster:** `dgx1`, `dgx2`, `dgx3` (`tp3-triangle` / `tp3-dev.json`, `64 KiB` kernel `7.0.0-1019-nvidia-64k`)

## Recorded `candidate-80-r27` Boot 1 (`c80-r27-b1`) results and diagnosed findings

Commands executed on `dgx1`:
```bash
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite release-tp3 \
  --output results/private/suites/c80-r27-tp3-triangle/c80-r27-b1 \
  --label c80-r27-b1 \
  --against manifests/suites/2026-11-26-spark-ds41f-1126-tp3
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite single-stream \
  --output results/private/suites/c80-r27-tp3-triangle-single-stream/c80-r27-b1 \
  --label c80-r27-b1
bin/spark --cluster-config experiments/2026-10-26-spark-ds41f-candidate/candidate-80/tp3-dev.json bench \
  --suite sampled \
  --output results/private/suites/c80-r27-tp3-triangle-sampled/c80-r27-b1 \
  --label c80-r27-b1
```

### `c80-r27-b1` summary (`c79-b2 -> c80-r27-b1` on same-session hosts, and vs `1126-tp3`)

- **`single-stream` (`c1`, `c79-b2 -> c80-r27-b1`):** `output tok/s` `70.443 -> 70.750` (`+0.44%`), `decode tok/s, paired` `69.902 -> 70.442` (`+0.48% ± 0.24%`, `better`).
- **`grid` (`real_rows=False`, 15 shapes):** `-0.41% ± 0.07%` `better` vs `c79-b2`, and `-2.59% ± 0.06%` `better` vs `1126-tp3` (`15/15` shapes `better`).
- **`poisson` (`c79-b2 -> c80-r27-b1`):** `decode tok/s, paired` `+0.48% ± 0.46%` `better`, `TTFT p99` `-6.83%` `better`.
- **`stall-3 / stall-6 / stall-7` (vs `1126-tp3`):** `decode step p90` `-5.37% / -5.26% / -5.19%` `better`; `prefill 131K under decode` `+1.43% / +3.99% / +3.84%` `better`.
- **Unfavorable / failing findings in `c80-r27-b1`:**
  1. **`model` parity vs `c79-b2`:** `237/256` greedy identical (`94.87%` exact `0.000000` logprob across 65,536 tokens, `perplexity 1.31373 -> 1.31427`) — caused by `placement.py` rotating non-zero `(3, 3, 2)` attention shards on `TP3`, permuting BF16 `all_reduce` summation order while doubling per-rank MLA/WO kernel shapes.
  2. **`c8` (`169.77 -> 169.30 tok/s`, `-0.33%`) and `prefill 1,000,000` (`7,074.2 -> 7,052.3 tok/s`, `-0.31%`):**
     - `cpu_affinity.py` treated unset `VLLM_ROCE_AUX_EFFICIENCY_CORES` as enabled, pinning 50+ worker auxiliary/OpenMP/CUDA-event threads onto `CPUs 0-4` on top of `NCCL_PROXY_CPUSET="0-4"`.
     - `indexer_score_v41<3>` (active only when `real_rows=True`, since `real_rows=False` sets `Lengths=0` and exits at `cta * 64 >= max_ext`) spilled `B_reg[3][2][16]` to LMEM DRAM under CUDA 13.5 (`3,372` LMEM sectors/layer at `4K` up to `37.24 MB/layer` = `298 MB/step` across 8 source layers at `256K`) and incurred 4-way write / 2-way read SMEM bank conflicts on `contrib_bf16`.
     - Across multi-TP shapes (`TP4..TP8`, `PP2-*`, `TP1..TP2`) and 4 KiB kernels, `_preallocate_contiguous_cuda_pool` allocated an oversized initial segment and then destroyed/reallocated it inside the unprivileged container (`_resize_contiguous_cuda_pool_for_model`), undoing host-side `nr_hugepages` compaction and fragmenting high-order physical contiguity on random routed-MoE reads (`real_rows=True`).
  3. **`sampled` `c8` timeout (`sequence 6230167`):** `c16` completed (`214.63 tok/s`), and `c8` hit a simultaneous 3-rank RoCE collective timeout (`10.000 s`) at window 10 (`RoCE collective on rank 0 saw nothing from rank 1, HCA 0 ... at sequence 6230167`). Root cause: `WorkerProc` only calls `handle_output` on `output_rank == 0`, so non-driver TP ranks (`rank 1..2`) immediately discarded `_RoceCheckedAsyncOutput`, firing `weakref.finalize(..., spin_exit)` on the CPU while `> 25 ms` (`SPARKNET_ROCE_IDLE_SPIN_MS=25`) of GPU prefill + pipelined graphed decode/drafter collectives were still queued on `main_stream`, allowing `sparknet-proxy` on `rank 1` to park on `futex_wait_private(..., NULL)` ahead of graphed `sequence 6230167`.

## Changes in `candidate-80-r28`

1. **`tilelang/indexer.py` (`0-ULP` bit-exact `real_rows=True` bank-conflict & register reduction):**
   - Widen `contrib` SMEM stride from `32` to `40` `bf16` (`20` 32-bit words, `[64, 40]` `float32`) with `((p_row >> 3) & 3)` swizzle across `__tl_score_rows_dense_fast`, `__tl_score_row_candidates_fast`, and `_build_score_blockmax_header`, and vectorize `__tl_score_row_candidates_fast` reduction with 32-bit `c_pair` loads + remove dead `float2 w_reg[2]`.
   - `cuobjdump --dump-resource-usage` on SM121 (`dgx3`): keeping compile-time `B_reg[R][2][16]` with the `40`-`bf16` swizzle reduces `indexer_score_v41<3>` from `REG:156 STACK:0` to `REG:144 STACK:0` (`-12` regs/thread, zero LMEM stack, `1-way` bank-conflict-free SMEM writes and reads, `0-ULP` `torch.equal` verified at `4K / 64K / 256K`) and `indexer_score_blockmax_v41<4>` from `REG:164 STACK:0` to `REG:160 STACK:0` (whereas runtime-pointer `Q_shared` staging in `-r28` forced `REG:175 STACK:80` and measured `+30%..+35%` slower in standalone SM121 microbenchmark, so `-r29` retains `B_reg[R][2][16]` with the `40`-stride swizzle).
2. **`worker/mixin.py`, `sampling/gpu_sink.py`, `vllm/0018`:**
   - Release the coalesced per-step `"spin"` RoCE busy lease strictly in GPU stream order via one tail `_roce_busy_exit_on_stream` at the end of `sample_tokens` (after `speculator.propose()`) across all TP ranks (`64`-event ring), removing host/GC `spin_exit` from `_RoceCheckedAsyncOutput` and bumping `AsyncOutputRing` and `SinkSampler` ring sizes to `8`.
   - Pre-size `_preallocate_contiguous_cuda_pool` upfront from `hf_text_config` / `parallel_config` / `engram_config` so `TP1..TP8` and `PP2-*` allocate their target post-compaction contiguous pool once without destructive in-container evacuation/resize, and run `_try_thp_buddy_defrag` on 4 KiB kernels when `>= 2 MiB` buddy blocks fall short of `pool_bytes`.
3. **`worker/cpu_affinity.py`:**
   - Require explicit `VLLM_ROCE_AUX_EFFICIENCY_CORES=1` before parking worker auxiliary threads onto `NCCL_PROXY_CPUSET` (`0-4`), keeping `0-4` dedicated to NCCL RoCE proxy threads and `5-9` dedicated to worker auxiliary / `engram-reader` threads on `tp3/4/5` and `pp2-*` while preserving `tp6/7/8-switched` efficiency-core parking.
4. **`model/placement.py`:**
   - Return identity placement whenever no rank has a `0`-head attention shard and MoE shards are uniform (`TP1..TP4`), restoring `100%` `0-ULP` bit-exact `TP3` parity (`256/256` greedy, `perplexity = 1.31373`) and single-shape per-rank attention I-cache while keeping full water-filling placement on `TP5..TP8`.
5. **`scheduler/burst.py`, `vllm/0014`:**
   - Stamp `idle_burst_size` on `EngineCoreRequest` frames in `IdleBurstCoalescer.flush()` so `drain_idle_burst_queue` exits with `0.000 ms` trailing wait once `idle_admitted >= expected_burst_size`.
6. **`spec_decode/acceptance_estimator.py`:**
   - Back `[slope, intercepts]` with a 32-byte contiguous FP32 buffer and synchronize rank 0's refitted parameters across `get_tp_group()` once every `REFIT_INTERVAL = 100` steps.
