# Ultra Model Selector (`2026-12-20-ultra-model-selector`)

## Summary

Adds an opt-in `"ultra"` served-model endpoint (`deepseek-v4.1-flash-ultra`) to the
pure-TileLang serving stack (`2026-12-18-tilelang-prefill`, `r13w`), backed by Jordi
Posthumus's `TinyERC2` late-layer LoRA adapter (`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2`,
layers `L30–37`, `r = 32`, `alpha = 64`), and strictly isolated from the co-served
stock (`deepseek-v4.1-flash`), steered (`deepseek-v4.1-flash-weightless`), and fast
(`deepseek-v4.1-flash-turbo`) endpoints on a single engine.

- **Base deployment commit:** `f660522e154dd50e5c13cb99a87651692ced0747`
  (`exp/2026-12-18-tilelang-prefill`, `r13w`).
- **Causal variable:** Addition of the `"ultra"` preset and `"lora"` model-selector
  plumbing (`scripts/recipe.py`, `spark_ds41f/config.py`, `spark_ds41f/doctor.py`,
  `spark_ds41f/cluster.py`), per-request TileLang LoRA kernels (`spark_ds41/model/lora.py`,
  `spark_ds41/tilelang/lora.py`) with frozen-layer SP-prefill preservation (`L0–29`),
  4-way CUDA-graph specialization (`stock`, `steered/turbo`, `ultra`, `mixed`), and
  endpoint authentication + block-0 KV-cache / NVMe-offload hash isolation (`0042`).

## Pinned Adapter Identity (`TinyERC2`)

- **Repository:** `JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2`
- **Revision:** `51d564197d509291d07c404eba56d9143664ee7b`
- **Weights SHA-256 (`adapter_model.safetensors`, 68,428,088 B):**
  `7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1`
- **Adapted projections (`L30–37` only; `L0–29` and `L38–39` frozen):**
  `wq_a`, `wq_b`, `wkv`, `wo_b`, and `shexp_w2` (`r = 32`, `lora_alpha = 64.0`,
  `scale = 2.0`, `80` BF16 tensors, `17.10M` active parameters).
- **Default reasoning & sampling:** Inherits the stock DeepSeek-V4.1-Flash-1214
  defaults (`effort = 75` / `"high"`, `T = 1.0`, `top_p = 0.95`) matching the
  `TinyERC2` training and evaluation regime, with no forced `reasoning_effort` or
  `thinking_token_budget` overrides unless explicitly passed by the caller or set via
  `ultra.generation_defaults`.

## Endpoint Isolation Guarantees (`stock` vs `weightless` vs `turbo` vs `ultra`)

1. **Mutually exclusive server-owned request authentication (`0042`):**
   `BaseServing._mark_steering` authenticates `extra_args["ds41_lora"] = True`
   exclusively when the requested model resolves to `VLLM_DS41_LORA_MODEL`
   (`deepseek-v4.1-flash-ultra`), clears `"spark_turbo"` and `"weightless_steer"` on
   `ultra` requests, and strips any caller-supplied `"ds41_lora"` mark on `stock`,
   `weightless`, and `turbo` requests.
2. **Sampling & reasoning parameter isolation:**
   - `BaseServing._default_sampling_params_for` short-circuits on `ultra` requests to
     `lora_endpoint.sampling_defaults(...)`, never passing through `weightless` or
     `turbo` (`temperature = 0.0`) defaults.
   - `turbo.apply_chat_reasoning_defaults` matches `turbo.served_model_name` only, so
     `ultra` requests never inherit `turbo`'s `reasoning_effort = "low"` or 512-token
     `</think>` budget cap.
   - Speculative verification (`turbo_greedy.py`, `CERT=2` screening, `gcouple_scale`,
     and `turbo_moe` tail-expert pruning) keys strictly off `turbo.is_marked`, keeping
     `ultra` requests on exact 0-ULP verification and full top-6 MoE routing.
3. **GPU prefix-cache & 64 GiB NVMe KV-offload hash isolation (`0042`):**
   `generate_block_hash_extra_keys` appends `lora_endpoint.BLOCK_HASH_KEY`
   (`("ds41_lora",)`) on block `0` of marked `ultra` requests. Because block hashes
   chain forward from block `0` and `SparkNVMeKVConnector` indexes blocks by vLLM's
   `block_hash` bytes, `ultra` KV blocks never alias `stock`, `weightless`, or `turbo`
   blocks in either GPU HBM or NVMe ring storage.
4. **4-way CUDA-graph specialization & row-masked mixed batches (`model_state.py`):**
   `DeepseekV41ModelState` specializes CUDA graphs across a 2-bit key
   (`0 = stock`, `1 = weightless / turbo`, `2 = ultra`, `3 = mixed`):
   - Pure `stock` (`0`) and pure `turbo` / `weightless` (`1`) steps capture with
     `lora_runtime.capture_enabled = False`, launching **zero** LoRA kernels.
   - Pure `ultra` (`2`) steps capture with `turbo_moe.capture_enabled = False` and
     `steer_State.capture_enabled = False`, launching **zero** `turbo` or `GLP` kernels.
   - Inside mixed batches (`3`), every TileLang LoRA kernel (`tilelang/lora.py`)
     checks `row_mask[row] == 0` first and exits immediately on non-`ultra` rows
     without reading activations or touching outputs (0-ULP exact on non-`ultra` rows).

## Stack Integration (`r13w` Pure-TileLang & SP Prefill)

- **SP prefill preserved on frozen layers `L0–29` (`model.py`):**
  Because `TinyERC2` adapts `L30–37` (`first_adapted_layer = 30`), SP prefill remains
  active across all frozen layers `L0..29` even on `ultra` prefills:
  - On CED prefills (`ced_decoder_start = 20 <= 30`), `L0–19` already gather at the
    CED boundary with zero extra collective.
  - On non-CED prefills, `L0–29` execute under SP prefill and perform a single
    `sp.gather` at `L30`.
- **DirectRoCE guard on adapted `wo_b` (`attention.py`):**
  `_o_proj` guards the fused `gemm_mxfp8_decode_roce` fast-path behind `not has_wo_lora`
  so `L30–37` execute `TileLangWOProjection.project_with_lora` (accepting `(o_q, o_sf)`
  MXFP8 attention outputs directly) + TP `all_reduce`, while `L0–29` and `L38–39` (and
  all non-`ultra` batches on `L30–37`) keep fused DirectRoCE `wo_b`. FFN DirectRoCE
  remains active on all 40 layers including `L30–37` because `DeepseekV4MLP._forward_with_lora`
  folds the TP-sharded `shexp_w2` LoRA partial into `shared_out` prior to the fused
  MoE combine + DirectRoCE reduce.
- **Optional artifact fallback & SHA-256 preflight (`doctor.py`, `cluster.py`):**
  - `bin/spark doctor --download` downloads and verifies `TinyERC2` against its pinned
    64-hex `sha256` on every rank, refusing to silently overwrite a corrupted digest.
  - When a site has not yet downloaded the adapter directory on every rank,
    `without_missing_lora` degrades gracefully with a single warning to serve
    `deepseek-v4.1-flash` (+ `weightless` / `turbo`) rather than blocking cluster boot;
    an installed file with a mismatched `sha256` remains a hard error.

## Configuration Schema (`scripts/recipe.py`)

Preset shorthand (recommended):

```json
"ultra": true
```

Optional overrides on the preset (`"ultra": false` or `null` disables):

```json
"ultra": {
  "enabled": true,
  "served_model_name": "deepseek-v4.1-flash-ultra",
  "generation_defaults": {"temperature": 1.0, "top_p": 0.95}
}
```

Or explicit `"lora"` block for custom checkpoints:

```json
"lora": {
  "served_model_name": "deepseek-v4.1-flash-ultra",
  "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2",
  "revision": "51d564197d509291d07c404eba56d9143664ee7b",
  "sha256": "7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1"
}
```

Canonical `--served-model-name` order when all four endpoints are enabled:
`deepseek-v4.1-flash`, `deepseek-v4.1-flash-weightless`, `deepseek-v4.1-flash-turbo`,
`deepseek-v4.1-flash-ultra`.

## Qualification Commands (When Cluster Window Is Available)

```bash
bin/spark doctor --cluster-config experiments/2026-12-20-ultra-model-selector/tp4.json
bin/spark doctor --download --cluster-config experiments/2026-12-20-ultra-model-selector/tp4.json
bin/spark --cluster-config experiments/2026-12-20-ultra-model-selector/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-20-ultra-model-selector/tp4.json build image --apply
# Inside an authorized lab window (scripts/lab.py):
# 1. Verify stock determinism (--wide, 6/6 scenarios, 0/0) while ultra and turbo are co-served.
# 2. Verify KV-cache / NVMe-offload isolation on identical prompts across stock, turbo, and ultra.
# 3. Measure stock, turbo, and ultra throughput and quality across 2 boots.
```
