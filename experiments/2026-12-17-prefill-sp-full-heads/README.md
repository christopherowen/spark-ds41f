# Experiment: Complete-query SP prefill on encoder layers (`sp_full_heads`)

- **Date:** 2026-12-17
- **Base commit:** `759419e964f` (`origin/main`, promoted `2026-12-14-spark-ds41f-1214`)
- **Shape:** `tp4-ring` (4x DGX Spark GB10, switchless RoCE ring)
- **Profile:** `experiments/2026-12-17-prefill-sp-full-heads/tp4.json`
- **Image:** `spark-ds41f:exp-prefill-sp-full-heads`

## Causal variable

On even-sharded encoder layers (`L0..L19`, `tp_size >= 4`, unpadded heads/groups) during pure-prefill sequence-parallel steps (`not swa.is_decode` and `num_decode_tokens == 0`):

1. Replicate `wq_b`, `attn_sink`, `wo_a`, and full rank-ordered `wo_b` once at bind time on encoder layers (TP2/TP3 and mixed/decode steps remain untouched).
2. Drop `q_cast` from the front all-gather: asynchronously gather only the 528 B/row SWA records (plus compressor projections on `L2, L8, L14`) while local 64-head `wq_b`, `q` RoPE, and index query projection run on the main stream.
3. Keep encoder `topk` strictly rank-local on `L2, L8, L14` (no `topk` all-gather; encoder reuse groups `{2..7}`, `{8..13}`, `{14..19}` are self-contained and no CED decoder layer reads encoder `topk_indices_buffer`).
4. Write sliding-window and main-page metadata only for each rank's local `[start, start + real)` slice and run `sparse_mla` with an extend-only 64-head `block_H=32` plan (`2x` fewer KV dequantizations per chunk).
5. Run local 8-group `WO-A` and single-pass `WO-B` (`shards=world, round_shards=True`, rounding each rank shard to BF16 before FP32 rank-order accumulation), eliminating the `o_lora` exchange and returning a 2D `[local, hidden]` BF16 tensor so post-attention `mHC` runs with `world=1`.

## Exact commands

Run on `dgx1` inside a held cluster window:

```bash
# Build
bin/spark --cluster-config experiments/2026-12-17-prefill-sp-full-heads/tp4.json build --apply

# Unit tests inside candidate container
docker run --rm --gpus=all --ipc=host --shm-size=16g \
  -v "$PWD/packages/spark_ds41:/work/spark_ds41:ro" \
  spark-ds41f:exp-prefill-sp-full-heads \
  pytest -q /work/spark_ds41/tests/models/test_deepseek_v4_1_attention.py \
            /work/spark_ds41/tests/models/test_deepseek_v4_1_sp_prefill.py \
            /work/spark_ds41/tests/kernels/test_deepseek_v41_tilelang_pdl.py

# Sync, start, live doctor, determinism, and 2-boot benchmarks
bin/spark --cluster-config experiments/2026-12-17-prefill-sp-full-heads/tp4.json cluster sync --apply
bin/spark --cluster-config experiments/2026-12-17-prefill-sp-full-heads/tp4.json cluster start --apply
bin/spark --cluster-config experiments/2026-12-17-prefill-sp-full-heads/tp4.json doctor --live
```

## Results

Pending 2-boot measurements on `dgx1..dgx4`.
