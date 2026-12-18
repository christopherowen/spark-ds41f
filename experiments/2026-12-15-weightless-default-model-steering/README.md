# Resolve Default Served Model in `BaseServing` Weightless Hooks

- **Base commit:** `759419e964` (`spark-ds41f-1214`)
- **vLLM series base:** `experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm` (`patch_head` `596a7f5a16e8`, `vllm-project/vllm` `f07ca06331e1` + `0001..0024`)

Promoted `releases/spark-ds41f-1214/`, `config/cluster.json`, `upstreams.lock.json`, `config/release-tests.json`, and `candidate-83/vllm/` are left untouched. The `git am`-ready vLLM patch on top of `596a7f5a16e8` (`vllm/entrypoints/serve/engine/serving.py` blob `600f7497`) is staged here as [`0025-Resolve-default-served-model-in-weightless-BaseServi.patch`](0025-Resolve-default-served-model-in-weightless-BaseServi.patch), paired with regression tests in `packages/spark_ds41/tests/test_weightless.py`.

## Root Cause

`ChatCompletionRequest.model`, `CompletionRequest.model`, and `ResponsesRequest.model` all default to `None`, and `BaseServing._is_model_supported(model_name)` accepts both `None` and `""` as selecting the default served model (`self.models.model_name(None)`).

In `0009-Add-GLP-steered-and-loop-alias-serving-SSE-keep-aliv.patch`, `BaseServing._check_model`, `_default_sampling_params_for`, `_mark_steering`, and `_served_model_name` passed raw `request.model` directly to `weightless.is_steered_model(...)` and `weightless.sampling_defaults(...)` without resolving omitted or empty model names:

1. Whenever `WEIGHTLESS_STEER_MODEL` is the default served model (single-alias `--served-model-name <steered>` or steered-first `--served-model-name <steered> <stock>`), a request with `model=None` or `model=""` is accepted by `_check_model` and reported in the response as `<steered>`, yet:
   - `_check_model` does not enforce `serves_steered_model` or reject `use_beam_search=True`;
   - `_default_sampling_params_for` skips `WEIGHTLESS_STEER_GENERATION_DEFAULTS`;
   - `_mark_steering` evaluates `is_steered = False`, omits `extra_args["weightless_steer"] = True` (and strips any existing mark), so the request runs unsteered and uses the unsteered prefix-cache namespace while claiming `"model": "<steered>"`.
2. In steered-first dual-alias deployments (`--served-model-name <steered> <stock>`), an explicit request for `<stock>` fell through `_served_model_name` to `self.models.model_name(None)` and misreported `<steered>` on an unsteered response.

## Fix

Add `BaseServing._requested_model_name(request)` in `vllm/entrypoints/serve/engine/serving.py` returning `request.model` when truthy and `self.models.model_name(None)` otherwise:

- Use `_requested_model_name` in `_check_model` (also formatting the refusal error with `effective_model` instead of `None`), `_default_sampling_params_for`, `_mark_steering`, and `_served_model_name`.
- In `_served_model_name`, when `lora_request is None` and the default served model is steered, preserve an explicit base-model alias (`<stock>`) so unsteered responses report `<stock>` rather than `<steered>`.
- Behavior when a non-steered alias is listed first (`--served-model-name <stock> <steered>`) or when `WEIGHTLESS_STEER_MODEL` is unset is unchanged.

## Verification

1. **Patch cleanliness:** Applied `0025-Resolve-default-served-model-in-weightless-BaseServi.patch` via `git am --3way --keep-cr` onto exact `candidate-83` `serving.py` blob `600f7497e0680446a28c4a040c6576bc3cf3c524` (`git diff --check HEAD~1 HEAD` clean).
2. **Failing-first & passing unit tests (`packages/spark_ds41/tests/test_weightless.py`):**
   - Against unpatched `serving.py`: `2 failed, 10 passed` (new omitted-model tests fail on `_mark_steering` and `_default_sampling_params_for`).
   - Against `0025`-patched `serving.py`: `12 passed`.
3. **Repository validation gates (`.github/workflows/validate.yml`):** Verified `scripts/example_site.py`, `bin/spark --shape <shape> doctor` across all 16 shapes in `config/cluster.json`, `python3 -m py_compile bin/spark`, `python3 -m unittest discover -s tests` (`1028` tests OK, `1` skipped), `scripts/` syntax checks, `python3 scripts/render_docs.py --check`, and `git diff --check HEAD^1 HEAD` (no `.json` files modified).
