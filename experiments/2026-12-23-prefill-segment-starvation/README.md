# Prefill Layer-Segment Starvation Fix (`2026-12-23-prefill-segment-starvation`)

## Summary

Fixes indefinite starvation of long prefills (`>= min_tokens`, default `4096`)
under layer-boundary prefill preemption (`prefill_layer_segments`) when
concurrent multi-turn traffic continuously supplies short prompts
(`< min_tokens`).

- **Base deployment commit:** `af2733651b553389363f8aa4529af178d81a9862` (`main`).
- **vLLM base revision:** `f07ca06331e194be6b7ef56504f38a0f258535ee`
  with `experiments/2026-12-18-tilelang-prefill/vllm/series` (`0001..0044`,
  `patch_head` `1d2eabf5f387a5524505feb0e0aca2fde49d378e`,
  tree `93a72cf82b90f0e4df0abf4dd8ec16af661f3008`).
- **Staged vLLM patch:**
  `0045-Prevent-prefill-layer-segment-starvation.patch` (modifies only
  `vllm/v1/core/sched/scheduler.py`).
- **Runtime package change:**
  `packages/spark_ds41/spark_ds41/scheduler/mixin.py`.
- **Immutable locks untouched:** `releases/spark-ds41f-1221/upstreams.lock.json`,
  `manifests/frozen/candidate-87.json`, `upstreams.lock.json`,
  `config/cluster.json`, and `experiments/2026-12-18-tilelang-prefill/`.

## Field Symptom (`tp4-ring`)

Under concurrent multi-turn serving on `tp4-ring` with a high prefix-cache hit
rate and a steady stream of short prompts (`< 4096` uncached tokens), enabling
`prefill_layer_segments` deferred `>= 4096`-token prefills for 2–8 minutes,
accumulating `Waiting = 16–20` and an average queue wait of `20.0s`.

## Root Cause (5 Code Anchors)

1. **`packages/spark_ds41/spark_ds41/scheduler/mixin.py:480-481`**
   (`_spark_should_force_start_prefill_segment`): returned `False`
   unconditionally whenever `_spark_has_waiting_short_for_segments()` was
   `True`, so a continuous stream of short prompts prevented `force_start`
   from ever triggering.
2. **`packages/spark_ds41/spark_ds41/scheduler/mixin.py:382-397`**
   (`_spark_has_long_prefill_candidate`): stopped scanning waiting queues at
   `checked >= 16` (missing long prefills queued behind 16+ short prompts) and
   did not skip `req.num_tokens < min_tokens` before calling
   `kv_cache_manager.get_computed_blocks(req)`.
3. **`vllm/v1/core/sched/scheduler.py:927-929` and `1907-1922`**
   (patch `0037` running/waiting admission): when `_spark_seg_force_start` was
   `True`, a short request sitting ahead of a long request was admitted first,
   flipping `has_other_scheduled=bool(num_scheduled_tokens)` to `True` so
   `_spark_plan_prefill_segment` returned `"defer"` for the long request even
   under `force_start=True`.
4. **`vllm/v1/core/sched/scheduler.py:2160-2167` and `2191-2195`**
   (patch `0037` force-start fallback & defer counter update): temporary
   `max_num_active_reqs` saturation (`_spark_seg_deferred_long == False`) and
   temporary KV allocation fallback under `force_start` both wiped
   `self._prefill_segment_defer_steps = 0`, discarding accumulated wait credit.
5. **`vllm/v1/core/sched/scheduler.py:2183-2190`** (patch `0037` interleave
   accounting, interacting with `mixin.py:424-429`): in `"interleave"` mode
   when `total_num_scheduled_tokens == 0` and `preempted_reqs` was non-empty,
   `self._paused_prefill.interleaved_steps` was not incremented. Combined with
   the one-step grace branch at `paused.interleaved_steps == max_interleave`, a
   paused long prefill could repeat `"interleave"` without advancing to
   `"resume"`.

## Fix Summary (S1–S6)

- **S1 (bounded short-prompt deferral):** Keep short-prompt priority when
  waiting shorts exist, but cap deferral at
  `max(max_interleave * 2, max_interleave + 4)` steps when
  `max_interleave > 0` (and `0` when `max_interleave == 0`).
  (`mixin.py`: `_PREFILL_SEGMENT_SHORT_DEFER_MULTIPLIER`,
  `_spark_should_force_start_prefill_segment`.)
- **S2 (defer short prompts ahead of a forced long prefill):** When
  `_spark_seg_force_start` is active and nothing is scheduled yet, skip short
  running prefill chunks and waiting requests with `< min_tokens` uncapped
  uncached tokens (`request.num_tokens - num_computed_tokens`, so chunk-limited
  long requests are not misclassified as short) while releasing any pinned
  encoder cache hits on deferred waiting multimodal requests via
  `encoder_cache_manager.free(request)` so `has_other_scheduled` stays `False`
  and queue head ordering is preserved.
  (`mixin.py`: `_spark_should_defer_short_for_force_start`; `0045`
  `scheduler.py`.)
- **S3 (preserve/back off defer counter across saturation and KV fallback):**
  Add `_spark_has_any_long_prefill(scan=64)` (ignores temporary
  `max_num_active_reqs` saturation). Reset `defer_steps = 0` when an
  unsegmented long **prefill** actually ran in the step
  (`_ran_unsegmented_long`, explicitly checking `req.is_prefill_chunk` for
  running requests and excluding `scheduled_spec_decode_tokens` / 1-token rows
  for new requests so decode steps with `min_tokens=1` never clear defer
  credit while solo multi-chunk prefills stay at `0`). On a `force_start` KV
  allocation fallback, fall back to running decodes and decrement `defer_steps`
  by 1 instead of resetting to 0. Under slot saturation, preserve `defer_steps`
  while a long prefill remains queued.
  (`mixin.py`, `0045` `scheduler.py`.)
- **S4 (wider scan & skip guaranteed-short prompts):** Raise waiting queue scan
  limit in `_spark_has_long_prefill_candidate` from `16` to `64`, and skip
  `req.num_tokens < min_tokens` before probing prefix cache blocks (shared via
  `_spark_has_queued_long_prefill`).
- **S5 (guarantee paused prefill resume progress):** Increment
  `self._paused_prefill.interleaved_steps` when `"interleave"` produces zero
  scheduled tokens with non-empty `preempted_reqs`, ensuring the grace branch
  at `interleaved_steps == max_interleave` executes at most once.
- **S6 (non-regression boundaries):** Decode-only + long still force-starts at
  `max_interleave` steps; short-only traffic never triggers `force_start`;
  disabled (`enabled=False`) and `pipeline_parallel_size > 1` are unchanged.

## Verification

Offline CPU unit tests (no GPU or installed `vllm` required):

```bash
pytest -q tests/test_prefill_segment_starvation.py
python -m unittest discover -s tests -p 'test_prefill_segment_starvation.py' -v
```

- On unpatched `af273365` `mixin.py`: **6 failed, 4 passed** (RED on S1, S1
  floor, S2, S3, S4, S6 `max_interleave=0`).
- On `fix/prefill-segment-starvation`: **10 passed** (GREEN, including patch
  guard regressions for decode exclusion in `_ran_unsegmented_long` and
  uncapped waiting-loop classification).

Full end-to-end offline scheduler harness against real `mixin.py` + real
`vllm/v1/core/sched/scheduler.py` (`0001..0044` tree `93a72cf82b90` vs
previous `0045` `e708a6f0` vs updated `+0045` tree `4c1f68a012f2`):

- **Unpatched (`af273365` + tree `93a72cf8`):**
  - S1 continuous short stream: `finished=False`, `start_step=-1`, `shorts_admitted=120`
  - S2 short ahead of long: `long_started=False`, `short_kept_at_head=False`
  - S3a slot saturation: `defer_after_sat=0`, `started_on_release=False`
  - S3b KV fallback: `decode_ran=1`, `defer_after_kv_fail=0`, `started_after_recovery=False`
  - S4 waiting depth > 16: `detected=False`
  - S5 preempted zero-token interleave edge: `edge_preempt_zero_tok_next=interleave`
- **Previous `0045` (`e708a6f0`):**
  - `min_tokens=1` decode-only + queued long prefill: `started=False`, `start_step=-1`, `defer_history=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`
  - Chunk-limited waiting long prompt (`1024` tokens capped to `256`, `min_tokens=512`) under `force_start`: `scheduled=False`, `tokens=0`
- **Patched (PR `mixin.py` + updated `0045` `scheduler.py`):**
  - S1 continuous short stream: `finished=True`, `start_step=8`, `finish_step=32`, `shorts_admitted_first=24`
  - S2 short ahead of long: `long_started=True`, `short_kept_at_head=True`
  - S3a slot saturation: `defer_after_sat=8`, `started_on_release=True`
  - S3b KV fallback: `decode_ran=1`, `defer_after_kv_fail=7`, `started_after_recovery=True`
  - S4 waiting depth > 16: `detected=True`
  - S5 paused interleave grace bound: `modes=['interleave', 'interleave', 'interleave', 'interleave', 'interleave', 'resume']`, `edge_preempt_zero_tok_next=resume`
  - S6 non-regression boundaries: PASS (decode-only starts at step 4, short-only never forces, disabled untouched)
  - Solo multi-chunk unsegmented long prefill: `defer_history=[0, 0, 0, 0]` (was `[0, 1, 2, 3]` before `_ran_unsegmented_long` reset)
  - `min_tokens=1` decode-only + queued long prefill: `started=True`, `start_step=4`, `defer_history=[1, 2, 3, 4, 0]`
  - Chunk-limited waiting long prompt (`1024` tokens capped to `256`, `min_tokens=512`) under `force_start`: `scheduled=True`, `tokens=256`

Container-side `vllm` scheduler regression tests are provided in
`packages/spark_ds41/tests/v1/core/test_prefill_segment_starvation.py`
(`pytestmark = pytest.mark.cpu_test`).

Patch check on `experiments/2026-12-18-tilelang-prefill/vllm/series` (`0001..0044`,
tree `93a72cf82b90f0e4df0abf4dd8ec16af661f3008`):

- `git am` applied `0045-Prevent-prefill-layer-segment-starvation.patch` with
  0 fuzz and produced exact tree `4c1f68a012f2e9449205cc99df3a14091134a563`.

## Upstream Status

- `packages/spark_ds41/spark_ds41/scheduler/mixin.py`: proposed directly for
  `christopherowen/spark-ds41f`.
- `0045-Prevent-prefill-layer-segment-starvation.patch`: staged for the
  `vllm` patch stack on top of `patch_head` `1d2eabf5f387` (`0001..0044`).
  Not yet benchmarked in a live release image build; no GPU benchmark numbers
  are claimed here.
