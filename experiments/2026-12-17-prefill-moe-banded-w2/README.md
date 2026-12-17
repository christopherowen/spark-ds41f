# Experiment: Column-banded MoE `W2` + overlapped TP exchange (`moe-banded-w2`)

- **Date:** 2026-12-17
- **Base commit:** `2c10976dd4e` (Arm 1 `sp_full_heads` over `origin/main` `759419e964f`)
- **Candidate commit:** `056ba080a0c` (`exp/2026-12-17-prefill-moe-banded-w2`)
- **Shape:** `tp4-ring` (4x DGX Spark GB10, switchless RoCE ring)
- **Profile:** `experiments/2026-12-17-prefill-moe-banded-w2/tp4.json`
- **Image:** `spark-ds41f:exp-prefill-moe-banded-w2`

## Causal variable

For tall sequence-parallel prefill MoE steps (`rows >= 8192`, `unreduced=True`):

1. Slice `tall_down` (`W2`) into `B = 5` column bands (`band_blocks = 8`, `band_cols = 1024`, zero weight repacking), writing each band into a disjoint slice of `y`.
2. Combine each band (`tall_combine_band`, adding the corresponding `[col0 : col0 + band_cols]` slice of the shared expert output in canonical ascending-slot FP32 order) directly into a double-buffered `(world, local_rows, band_cols)` send buffer.
3. Launch `sp_rows.exchange_into` for band `b` asynchronously on `_side_stream` while the main stream computes `tall_down_band` + `tall_combine_band` for band `b + 1`.
4. Reduce each completed band in canonical rank order (`0 -> 1 -> 2 -> 3`, FP32 accumulation, single BF16 round) directly into a 2D `[local_rows, hidden]` BF16 output via `rank_order_sum_band_kernel`, allowing post-FFN `mHC` to run with `world = 1`.

## Results (Boot 1, cooled `< 49 C`)

| Run | 32K (tok/s) | 131K (tok/s) | 262K (tok/s) | Min MemAvailable (dgx1..4) | Notes |
|---|---:|---:|---:|---|---|
| Arm 1 `r3` (2-boot mean) | 11,160 | 11,245 | 11,368 | 13.06–15.41 GiB | Base for Arm 2 |
| Arm 2 `boot1` (`056ba080a0c`) | **10,706.7 ± 2.5%** | **10,911.6 ± 2.5%** | **11,011.1 ± 0.3%** | 13.53 / 15.55 / 15.61 / 15.43 GiB | **Unfavorable (`-3.1%` to `-4.1%` vs Arm 1)** |

### Correctness, JIT, memory, and RDMA
- `pytest` on GB10 (`test_deepseek_v41_tilelang_moe.py`, `test_deepseek_v4_1_sp_prefill.py`, `test_deepseek_v41_tilelang_pdl.py`): **all passed**, including 0-ULP bit-exact banded tall down+combine+exchange test.
- `scripts/sonar_determinism.py --wide`: **0 token diffs, 0 logprob diffs**, exact bit-match to `1214` (`reference_sha256=2567aa0de3e2a3c380c2bcd67c6f7828e3497ef91af02ed213d1a1280750f4af`, `long_sha256=c79510cd817685b83ff5009f84e5b5cad11dca0f04df54eabc240d0e099ce043`).
- Post-readiness JIT compilations: **0**. RDMA `packet_seq_err` delta: **0** across all 16 ports.
- `MemAvailable` improved by `+0.47 GiB` on `dgx1` (`13.53 GiB` vs `13.06 GiB`).

## Conclusion

**Reject (not promoted).** Column-banding `tall_down` into `B = 5` bands with PyNCCL `exchange_into` regressed prefill throughput by `3.0–4.1%` vs Arm 1: re-reading `hq` (`56 MB`) 5x, launching 5x `tall_down_band` + 5x `tall_combine_band`, and running GPU-SM-resident PyNCCL `SendRecv` concurrently with `W2` cost more than the exposed tail it hid. Keep this record as negative evidence and investigate:
1. Offloading large prefill collectives from PyNCCL to CPU/NIC-driven RDMA (`sparknet` `ring4`) so overlapped transfers do not steal GPU SMs or DRAM bandwidth from compute.
2. Compute and memory-hierarchy kernels (`sparse_mla` 64-head single-KV-read, `mhc` multi-tile `Fn` reuse, and `W13`/`W2` tile/pipeline tuning).
