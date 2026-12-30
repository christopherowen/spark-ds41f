# Combined `weightless-lite` (GLP + `lite`) Served Alias (`2026-12-30-weightless-lite`)

## Summary

Allows operators who serve both GLP steering (`WEIGHTLESS_STEER_MODEL`, e.g.
`deepseek-v4.1-flash-weightless`) and `lite` decode acceleration
(`deepseek-v4.1-flash-lite`) to expose a combined alias
`f"{WEIGHTLESS_STEER_MODEL}-lite"` (`deepseek-v4.1-flash-weightless-lite`) that
applies both GLP steering and `lite` decode acceleration on the same request at
zero extra VRAM and zero extra CUDA graphs.

- **Base deployment commit:** `eb3c5c4cc` (`main`, `candidate-90`).
- **vLLM base revision:** `f07ca06331e194be6b7ef56504f38a0f258535ee`
  with `experiments/2026-12-18-tilelang-prefill/vllm/series` (`0001..0044`,
  `patch_head` `1d2eabf5f387a5524505feb0e0aca2fde49d378e`,
  tree `93a72cf82b90f0e4df0abf4dd8ec16af661f3008`).
- **Staged vLLM patch:**
  `0045-Allow-combined-weightless-lite-model-marking.patch` (modifies only
  `vllm/entrypoints/serve/engine/serving.py`).
- **Runtime package changes:**
  `packages/spark_ds41/spark_ds41/direct_io/weightless.py` and
  `packages/spark_ds41/spark_ds41/lite.py`.
- **Immutable locks untouched:** `upstreams.lock.json`, `config/cluster.json`,
  and `experiments/2026-12-18-tilelang-prefill/`.

## Why Lower Layers Already Compose Cleanly

1. **Secondary CUDA graphs (`packages/spark_ds41/spark_ds41/model/model_state.py:1228-1252`):**
   `_decode_cudagraph_case(case_id)` already maps
   `has_st = self._has_local_steering() or self._has_local_lite_moe()` onto the
   same secondary CUDA graph slot (`case_id = 1`). Pure stock batches continue
   to run on `case_id = 0` with zero steering/pruning overhead, and LoRA aliases
   remain strictly isolated (`not is_lora`).
2. **KV prefix-cache isolation (`vllm/v1/core/kv_cache_utils.py:710-715`):**
   `generate_block_hash_extra_keys()` already appends
   `weightless.BLOCK_HASH_KEY` and `lite.BLOCK_HASH_KEY` via two independent
   `if` statements on block 0, automatically yielding four disjoint prefix-cache
   namespaces:
   - `stock`: `()`
   - `weightless`: `(("weightless_steer",),)`
   - `lite`: `(("spark_lite",),)`
   - `weightless-lite`: `(("weightless_steer",), ("spark_lite",))`
3. **Serving seam (`vllm/entrypoints/serve/engine/serving.py:139-143`):**
   Patch `0042` introduced `not is_lite` on `is_steered` alongside `not is_lora`.
   Removing only `not is_lite` allows both marks when the requested alias is
   `f"{WEIGHTLESS_STEER_MODEL}-lite"`, while leaving `stock`, pure `weightless`,
   pure `lite`, and `LoRA` (`ultra`) completely unchanged.
4. **Disabled-feature safety:**
   - When `lite` is disabled (`lite.lite_model() is None`),
     `weightless.is_steered_model(f"{name}-lite")` and
     `lite.is_lite_model(f"{name}-lite")` both return `False`.
   - When GLP steering is disabled (`WEIGHTLESS_STEER_MODEL` unset), both return
     `False` for any `*-weightless-lite` name.

## Activation & Patch `0045` Prerequisite

Because `0045-Allow-combined-weightless-lite-model-marking.patch` is staged here
(leaving the immutable `experiments/2026-12-18-tilelang-prefill/vllm/series`
ending at `0044` untouched), `scripts/recipe.py` intentionally does **not**
auto-append `deepseek-v4.1-flash-weightless-lite` to `--served-model-name` yet:
without patch `0045`, patch `0042`'s `is_steered = not is_lora and not is_lite ...`
would mark the combined alias lite-only without GLP steering.

To serve the combined alias:
1. Apply `0045-Allow-combined-weightless-lite-model-marking.patch` on top of the
   `0001..0044` vLLM patch stack (or promote it into the next candidate series
   and rebuild the image).
2. Add `f"{WEIGHTLESS_STEER_MODEL}-lite"` (e.g.
   `deepseek-v4.1-flash-weightless-lite`) to `--served-model-name` alongside
   `deepseek-v4.1-flash`, `deepseek-v4.1-flash-weightless`, and
   `deepseek-v4.1-flash-lite` (once `0045` is promoted into the default series,
   `scripts/recipe.py` can emit and strip the combined name automatically when
   both `glp` and `lite` are configured).

## Verification Commands & Field Evidence (`4x DGX Spark GB10`, `tp4-ring`, `spark-ds41f:1221`)

- **Host & container verification commands:**
  - `python3 -m unittest -v tests/test_weightless_lite.py` (`3/3` OK)
  - `python3 -m unittest tests/test_source_locks.py tests/test_vllm_canonical_seams.py tests/test_recipe.py` (`67/67` OK)
  - `patch --dry-run -p1 -d <vllm-source> < experiments/2026-12-30-weightless-lite/0045-Allow-combined-weightless-lite-model-marking.patch` (clean against tree `93a72cf82b90`)
  - `pytest -v packages/spark_ds41/tests/test_weightless.py` inside the patched `spark-ds41f:1221` container (`13/13` passed)
- **Mixed-batch & KV isolation check (2 boots on 4× GB10 `tp4-ring`):**
  Co-scheduled 4-way batch (`weightless-lite` greedy + stochastic + `weightless`
  + `lite`) with physical block-hash verification: turn 2 achieves 100% cache
  hit inside each namespace and 0% cross-namespace leakage across `weightless`,
  `lite`, and `weightless-lite`.
- **Field production soak (live multi-agent coding workload, `1,549` requests,
  `117.9M` prompt tokens, `98.8%` mean KV cache hit, `0` errors, `77,077` 1-Hz
  samples across `2026-12-29..30` vs pre-change `spark-ds41f:1221` baseline):**
  *(Note: field production soak telemetry, not a formal controlled 2-boot
  `bench-client` qualification sweep — formal candidate qualification should
  re-run the standard 2-boot harness after promoting `0045`.)*
  - Pure decode (`prefill_steps_s == 0`, `waiting == 0`):
    - `c = 4`: `193.5 -> 230.5 tok/s` (`+19.1%`), ITL `71 -> 56 ms` (`-20%`)
    - `c = 5`: `212.4 -> 254.9 tok/s` (`+20.0%`), ITL `80 -> 62 ms` (`-22%`)
    - `c = 6`: `224.5 -> 269.0 tok/s` (`+19.8%`), ITL `91 -> 67 ms` (`-26%`)
    - `c = 7`: `233.4 -> 280.5 tok/s` (`+20.2%`), ITL `104 -> 75 ms` (`-28%`)
    - `c = 8`: `251.4 -> 292.0 tok/s` (`+16.1%`), ITL `109 -> 81 ms` (`-26%`)
  - KV-matched heavy context (`c = 6..8`, `kv_pct 15-26%`, `n = 469 -> 2,308`):
    `32.2 -> 39.8 tok/s` per stream (`+23.6%`), ITL `109 -> 75 ms` (`-31.2%`).
  - Zero extra CUDA graph VRAM (`3.21 GiB`, `10,217,495` GPU KV tokens unchanged).
