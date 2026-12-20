# Turbo Model Selector (`2026-12-20-turbo-model-selector`)

## Summary

Adds a typed `"turbo"` model selector configuration block to the cluster recipe and
overlay system (`scripts/recipe.py`, `spark_ds41f/config.py`, `spark_ds41f/doctor.py`)
that serves an opt-in high-throughput alias (default `deepseek-v4.1-flash-turbo`)
beside the bit-exact stock model (`deepseek-v4.1-flash`) and optional steered model
(`deepseek-v4.1-flash-weightless`) on a single engine without disrupting non-turbo
requests.

- **Base deployment commit:** `62d97ed74d6` (`exp/2026-12-18-tilelang-prefill`, `r13j`).
- **Causal variable:** Addition of the `"turbo"` model selector (`--served-model-name`
  and `--additional-config["turbo"]`), request authentication and KV-cache block-hash
  isolation (`0041`), reduced default reasoning effort with zero-overhead host-gated
  `</think>` budget wrap-up, CUDA-graph-specialized decode MoE tail-expert pruning,
  per-request speculative `dead_rows_tau` elevation, guarded near-tie greedy
  speculative verification, and `CERT=2` Cauchy-Schwarz screened Coupled Gumbel-Max
  verification with `gcouple_scale` drafter temperature coupling for `T > 0` and
  mixed `T == 0` / `T > 0` batches.

## Non-Disruption & Isolation Guarantees for Stock and Steered Models

1. **Server-owned request authentication:** `BaseServing._mark_steering` sets
   `extra_args["spark_turbo"] = True` exclusively on requests whose resolved model
   matches `turbo.served_model_name`, and strips any caller-supplied `"spark_turbo"`
   key on non-turbo requests.
2. **Prefix-cache / KV-cache hash isolation:** `generate_block_hash_extra_keys`
   salts block `0` of marked turbo requests with `("spark_turbo",)`, isolating the
   entire chained KV block-hash sequence from stock, steered, LoRA, and string
   `cache_salt` entries.
3. **Zero-overhead stock CUDA graphs (Case 0):** `DeepseekV41ModelState` captures
   Case-0 CUDA graphs with `turbo_moe.capture_enabled = False` (0 extra kernel
   launches on pure stock batches) and shares the compact Case-1 ladder (`1..192`
   tokens) with GLP steering when both are enabled. Even inside mixed Case-1 steps,
   `mark_turbo_rows` sets `row_mode = 0` on every stock row, every prefill chunk,
   and every image/special/DSML token (`>= 128800`), leaving non-turbo rows 0-ULP
   untouched.
4. **Zero-overhead stock sampling & verification:** Pure stock greedy batches take
   the unmodified `vocab_parallel_pairs_from_head` + `greedy_rejection_sample_fused`
   path. In mixed stock + turbo batches, `turbo_greedy_rejection_kernel` enforces
   strict `draft == target_argmax` on all rows with `turbo_marks[slot] == 0`, and
   `AdaptiveVerificationManager` keeps the stock device `dead_rows_tau` cutoff on
   mixed batches.

## Turbo Fast Paths & Quality Guards

- **Reduced default reasoning without per-step full-vocab gather:**
  - Defaults `reasoning_effort` to `"low"` (or `"none"` -> `thinking=False` when
    configured) on chat and responses requests whenever the caller omitted explicit
    `reasoning_effort`, `thinking`, or template thinking flags.
  - Enforces `thinking_token_budget` (default `512`) only when reasoning is active via
    host-gated `max(2, len(reasoning_end_token_ids))`-step pulsing of
    `Sampler.set_forced_thinking_end` once generated tokens reach budget, keeping
    `needs_logits_processing = False` (`0.0 us` sampler overhead) before budget, on
    `reasoning_effort = "none"` requests, and immediately after `</think>` wrap-up.
- **Decode MoE tail-expert pruning (`tilelang/turbo_moe.py`):**
  - Preserves all prefill chunks, early layers (`0..2`), and the final layer (`39`)
    at full top-6 routing.
  - On covered intermediate MoE layers (`3..38`), sorts selected experts by
    descending unbiased routing weight, caps decode anchor rows (`row 0`) to
    `anchor_top_k = 4` and speculative draft rows (`rows 1..K`) to `draft_top_k = 3`
    (floor `min_top_k = 2`), drops tail experts carrying `< 8%` weight share, and
    renormalizes kept weights to preserve exact total routed scale.
- **Guarded near-tie greedy verification (`sampling/turbo_greedy.py`):**
  - Defaults `turbo.generation_defaults` to `{"temperature": 0.0}` for `n == 1`
    requests while honoring explicit caller sampling parameters.
  - Uses certified `vocab_parallel_topk_from_head` (`top_k = 4`, single 128 B/row
    all-gather on TP4) and accepts a non-argmax draft only when it ranks within the
    exact global top-`4`, lies within `think_relax_max_gap = 0.35` logit units inside
    `<think>` or `relax_max_gap = 0.75` in answer text, is neither EOS nor inside a
    DSML tool call, and passes device-side 32-token bigram and 512-token trigram
    anti-repetition checks.
- **Certified `CERT=2` Coupled Gumbel-Max screening & drafter coupling (`T > 0` & mixed batches):**
  - Scales coupled drafter temperature on `turbo` `T > 0` slots by `1 / gcouple_scale`
    (`gcouple_scale = 0.8`, leaving stock slots at `1.0`) so the 1-layer drafter's
    coupled Philox Gumbel draws align with the 40-layer target while keeping exact
    `KL = 0` target verification.
  - Verifies mixed `T == 0` and `T > 0` batches containing `turbo` requests via
    `CERT=2` Cauchy-Schwarz `W_q` vocabulary screening (`cert_sampled = true`,
    `cert_max_rows = 16`), avoiding full-vocabulary 12-bit packed-BF16 target
    `lm_head` materialization (`0` mismatches vs exact Coupled Gumbel-Max) and
    preserving guarded near-tie relaxation on `T == 0` turbo rows in mixed batches.

## Configuration Schema (`scripts/recipe.py`)

```json
"turbo": {
  "enabled": true,
  "served_model_name": "deepseek-v4.1-flash-turbo",
  "reasoning_effort": "low",
  "thinking_token_budget": 512,
  "generation_defaults": {"temperature": 0.0},
  "speculative": {
    "relax_acceptance": true,
    "relax_top_k": 4,
    "relax_max_gap": 0.75,
    "think_relax_max_gap": 0.35,
    "anti_repeat_window": 512,
    "dead_rows_tau": 0.3,
    "gcouple_scale": 0.8,
    "cert_sampled": true,
    "cert_max_rows": 16
  },
  "moe": {
    "enabled": true,
    "anchor_top_k": 4,
    "draft_top_k": 3,
    "min_top_k": 2,
    "min_weight_share": 0.08,
    "preserve_first_layers": 3,
    "preserve_last_layers": 1
  }
}
```

`"turbo": true` enables all defaults above; `"turbo": false` or `"turbo": null`
disables the selector. Legacy `VLLM_DS41_TURBO*`, `SPARK_DS41F_TURBO*`,
`SPARK_DS41F_GCOUPLE*`, and `SPARK_DS41F_CERT_*` environment variables are rejected
fail-closed.

## Qualification Commands (When Cluster Window Is Available)

```bash
bin/spark doctor --cluster-config experiments/2026-12-20-turbo-model-selector/tp4.json
bin/spark build --cluster-config experiments/2026-12-20-turbo-model-selector/tp4.json
# Inside an authorized lab window (scripts/lab.py):
# 1. Verify stock determinism (--wide, 6/6 scenarios, 0/0) while turbo is co-served.
# 2. Measure stock vs deepseek-v4.1-flash-turbo end-to-end latency, tok/s, and quality gate across 2 boots.
```
