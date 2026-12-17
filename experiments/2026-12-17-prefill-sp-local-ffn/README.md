# SP local shared_experts and async prefill mHC finalize (tp4-ring)

- **Date:** 2026-12-17
- **Base commit:** `812e95e95f8` (`exp/2026-12-17-prefill-sp-full-heads`)
- **Candidate branch:** `exp/2026-12-17-prefill-sp-local-ffn` (`d9963c0ea3b`)
- **Shape:** `tp4-ring` (4x DGX Spark GB10, switchless RoCE ring)
- **Profile:** `experiments/2026-12-17-prefill-sp-local-ffn/tp4.json`

## Causal variable

Replicate full-width `shared_experts` (`inter=2304`, FP8) on encoder layers (`L0..L19`) at `tp_size >= 4` so each rank runs `shared_experts` on its local `real_rows` (`<= 4,048` rows) overlapped with `AllGather(x_q)`, folds `shared_out` only into its own `moe_combine` block (or passes it as a `RankOrderParts.addend` to `mHC`), and sets `separate_shared_reduce = True` on the 20 encoder MoE layers so non-SP / decode steps reduce routed and shared partials separately (`torch.stack((routed, shared_bf16))` -> all-reduce -> `reduced[0] + reduced[1]`) to remain 0-ULP bit-exact with SP prefill.

## Measured findings

1. **0-ULP determinism (`r7`):** Using `round_shards=True` in `_sp_shared_dn_kernel` (`64x128`, `threads=256`, `shards=4`) + `separate_shared_reduce = True` achieved **0 token diffs, 0 logprob diffs** across all 6 `scripts/sonar_determinism.py --wide` scenarios.
2. **Decode regression (blocking):** Setting `separate_shared_reduce = True` on the 20 encoder MoE layers regressed decode throughput on both `tp4-ring` and `tp4-switched`:
   - `single-stream` (`c1`, `tp4-switched`): `86.40 ± 2.31% tok/s` (`35.92 steps/s`) vs `1209-tp4-switched` `90.13 ± 2.30% tok/s` (`37.31 steps/s`, **`-3.7%` `steps/s`**).
   - `c16` (`tp4-switched`): `275.47 ± 0.96% tok/s` (`7.79 steps/s`) vs `1209-tp4-switched` `281.38 ± 0.73% tok/s` (`7.93 steps/s`, **`-2.1%` tok/s**).
   - `single-stream` (`c1`, `tp4-ring`, pre-fault windows 1–6): `36.48 steps/s` vs `1209-tp4` `37.27 steps/s` (**`-2.1%` `steps/s`**), plus an intermittent `Xid 13` (`Out Of Range Address`) during non-SP short-prompt prefill (`d050`, 20 tokens) on `dgx2`.
   - Extra `~1 GiB` memory overhead from replicating 20 encoder layers of full-width `shared_experts` weights.

## Conclusion

**Reject (not promoted).** Separating the routed and shared all-reduces on decode (`separate_shared_reduce = True`) imposes an unacceptable `-2.1%` to `-3.7%` decode regression and extra weight memory. Folding the normal TP-sharded `shared_experts` output directly into banded `moe_combine_v41` (`n_bands=4`, `shared=True`) in `experiments/2026-12-17-prefill-direct-mesh` achieves 0-ULP bit-exactness with stock `1214` decode, requires zero decode-path changes, enables 4-band overlapped `W2` + `BandedExchange` across all 58 MoE layers (not just 20 encoder layers), and avoids duplicating shared-expert weights.
