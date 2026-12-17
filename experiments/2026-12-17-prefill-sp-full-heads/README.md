# Experiment: Complete-query SP prefill on encoder layers (`sp_full_heads`)

- **Date:** 2026-12-17
- **Base commit:** `759419e964f` (`origin/main`, promoted `2026-12-14-spark-ds41f-1214`)
- **Final commit:** `2c10976dd4e` (`exp/2026-12-17-prefill-sp-full-heads`)
- **Shape:** `tp4-ring` (4x DGX Spark GB10, switchless RoCE ring)
- **Profile:** `experiments/2026-12-17-prefill-sp-full-heads/tp4.json`
- **Image:** `spark-ds41f:exp-prefill-sp-full-heads-r3`

## Causal variable

On even-sharded encoder layers (`L0..L19`, `tp_size >= 4`, unpadded heads/groups) during pure-prefill sequence-parallel steps (`not swa.is_decode` and `num_decode_tokens == 0`):

1. Replicate `wq_b`, `attn_sink`, `wo_a`, and full rank-ordered `wo_b` once at bind time on encoder layers (TP2/TP3 and mixed/decode steps remain untouched).
2. Drop `q_cast` from the front all-gather: asynchronously gather only the 528 B/row SWA records (plus compressor projections on `L2, L8, L14`) while local 64-head `wq_b` (`swizzle_panel=4`), `q` RoPE, and index query projection run on the main stream.
3. Keep encoder `topk` strictly rank-local on `L2, L8, L14` (no `topk` all-gather; encoder reuse groups `{2..7}`, `{8..13}`, `{14..19}` are self-contained and no CED decoder layer reads encoder `topk_indices_buffer`).
4. Write sliding-window and main-page metadata only for each rank's local `[start, start + real)` slice and run `sparse_mla` with an extend-only 64-head `block_H=32` plan (`2x` fewer KV dequantizations per chunk).
5. Run local 8-group `WO-A` (`128x64x64, swizzle_panel=8`) and single-pass `WO-B` (`128x128x128, threads=256, swizzle_panel=8, shards=world, round_shards=True`, rounding each rank shard to BF16 before FP32 rank-order accumulation), eliminating the `o_lora` exchange and returning a 2D `[local, hidden]` BF16 tensor so post-attention `mHC` runs with `world=1`.

## All runs (including intermediate / unfavorable runs)

Workload: `bin/spark bench --suites prefill --prefill-text source --prefill-sizes 32768,131072,262144 --prefill-repeats 3` (cooled `< 49 C` between every sample, `tp4-ring`, `DeepSeek-V4.1-Flash-1214`).
Reference (`base-1214`, cooled `screen` prefill on `dgx1..dgx4`): `32K = 9,933.1 ± 0.9% tok/s`, `262K = 10,369.1 ± 2.1% tok/s`.

| Run | Image / Commit | 32K (tok/s) | 131K (tok/s) | 262K (tok/s) | Min MemAvailable (dgx1..4) | Notes |
|---|---|---:|---:|---:|---|---|
| `base-1214` (ref) | `spark-ds41f:1214` | 9,933.1 ± 0.9% | — | 10,369.1 ± 2.1% | — | Recorded `base-1214` cooled reference |
| `r1-boot1` | `exp-prefill-sp-full-heads` (`b08e5419fc5`) | 10,039.4 ± 5.7% | 10,326.9 ± 1.9% | 10,365.2 ± 0.6% | 15.26 / 17.36 / 17.45 / 17.27 GiB | Unfavorable: `DeepseekV4Attention.__init__` lacked `self.n_heads`, so `_sp_full_heads_count()` failed closed to `0` (verified fallback parity) |
| `r2-boot1` | `exp-prefill-sp-full-heads-r2` (`c9fb2fc5720`) | 10,175.3 ± 0.8% | 10,329.7 ± 0.5% | 10,311.3 ± 2.2% | 13.03 / 15.16 / 15.24 / 15.06 GiB | Unfavorable: `sp_full_heads` active (`sparse_mla` `-122 ms/chunk`), but unswizzled 8-group `WO-A` (`33.6 MB > 24 MB` L2) thrashed L2 (`3.59 -> 11.08 ms/layer`, `+150 ms/chunk`) |
| `r3-boot1` | `exp-prefill-sp-full-heads-r3` (`2c10976dd4e`) | **11,157.3 ± 0.7%** | **11,294.7 ± 3.2%** | **11,376.2 ± 2.4%** | 13.06 / 15.15 / 15.24 / 15.07 GiB | `WO-A` `128x64x64 swizzle_panel=8` (`3.41 ms`), `WO-B` `128x128x128 th=256 sw=8` (`2.26 ms`), `wq_b` `sw=4` (`2.82 ms`) |
| `r3-boot2` | `exp-prefill-sp-full-heads-r3` (`2c10976dd4e`) | **11,161.9 ± 1.1%** | **11,194.7 ± 2.3%** | **11,359.6 ± 1.4%** | 13.30 / 15.35 / 15.41 / 15.22 GiB | Repeat boot (`70.6 s` warm boot) + C1/C16 decode check |

### Decode check (`r3-boot2`, `prose`, n=3)
- `prose-c1`: `90.9 ± 1.4% tok/s` (`25.25 ± 1.6% ms/step`, `96.4 tok/s` decode window)
- `prose-c16`: `795.2 ± 0.9% tok/s` (`38.78 ± 4.0% ms/step`, `859.2 tok/s` decode window)

### Correctness, JIT, memory, and RDMA
- `pytest` on GB10 (`test_deepseek_v4_1_attention.py`, `test_deepseek_v4_1_sp_prefill.py`, `test_deepseek_v41_tilelang_pdl.py`, `test_worker_and_cudagraph_seams.py`): **389 passed, 0 failed**, including 0-ULP bit-exact `project_sp_full_heads` across 2..2048 tokens.
- `scripts/sonar_determinism.py --wide`: **0 token diffs, 0 logprob diffs** across all 6 scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`), matching baseline `1214` bit-for-bit (`reference_sha256=2567aa0de3e2a3c380c2bcd67c6f7828e3497ef91af02ed213d1a1280750f4af`, `long_sha256=c79510cd817685b83ff5009f84e5b5cad11dca0f04df54eabc240d0e099ce043`).
- Post-readiness JIT compilations: **0**.
- RDMA `packet_seq_err` delta across all 16 ports (`dgx1..dgx4`): **0**.
- Swap growth: **0.0 GiB** on all 4 nodes; peak GPU temperature `62.0 C` (`0.0 ms` thermal slowdown).

## Conclusion

**Keep.** Across 2 cooled boots, `sp_full_heads` (`r3`) improves cold prefill by **`+12.3%`** at 32K (`9,933 -> 11,160 tok/s`), **`+8.9%`** at 131K (`10,327 -> 11,245 tok/s`), and **`+9.6%`** at 262K (`10,369 -> 11,368 tok/s`) with 0-ULP bit-exact determinism, zero decode regression, zero RDMA errors, and `>13 GiB` free RAM on every node.
