# SP local shared_experts and async prefill mHC finalize (tp4-ring)

- **Base commit:** `812e95e95f8` (`exp/2026-12-17-prefill-sp-full-heads`)
- **Causal variable:** Replicate full-width `shared_experts` (`inter=2304`, FP8) on encoder layers (`L0..L19`) at `tp_size >= 4` so each rank runs `shared_experts` on its local `real_rows` (`<= 4,048` rows) overlapped with `AllGather(x_q)`, folds `shared_out` only into its own `moe_combine` block (skipping `shared` DRAM reads on the 3 peer blocks), and extends split async mHC Sinkhorn (`_finalize_norm` + `_finalize_sinkhorn`, with `write_bf16=False` on compressor/indexer-free SP attention entries) to prefill local row counts (`<= 8,192`).
- **Precision & determinism:** Full FP32 accumulation (`K=2304` single-pass in `shared_experts` instead of 4× BF16 TP partial sums; bit-identical mHC async Sinkhorn); 100% batch-invariant.

## Status

Build and verification in progress.
