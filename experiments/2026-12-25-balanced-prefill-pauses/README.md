# Balanced prefill pause selection under prompt backlog

## Context

- Base commit: `d07bd9f71614c908f95f1ae7a485214bb4c020ce` (`exp/2026-12-25-vllm-0.36.0`, image `spark-ds41f:exp-vllm-0-36-0-r3` `sha256:510b3ad0f6e3d8c928c26182e4b791356aa49a778b6386aeab3998a838db5d2b`).
- Testbed: `sp5`–`sp8` (`tp4-switched`, 4x GB10 over 200 GbE switched RoCE v2).
- Causal variable: `SparkSchedulerMixin._compute_prefill_segments` (`packages/spark_ds41/spark_ds41/scheduler/mixin.py`).

## Hypothesis

When a prompt backlog exceeds 2 or 4 step budgets (`_PREFILL_BACKLOG_BUDGETS = 2`), `_spark_prefill_pause_stride` thins the chunk's pauses (`stride = 2` or `stride = 4`) so queued prompts do not pay 7 interleave pauses per chunk. Because no pause boundary exists past layer `20` (`candidate_source_layer_id = 20`, `boundaries = (2, 5, 8, 11, 14, 17, 20)`), every full 40-layer chunk (`final_end = 40` — all single-chunk prompts and final chunks) already carries an irreducible 20-layer tail `(20, 40)`.

Left-slicing `boundaries[stride - 1 :: stride]` drops boundary `20`:
- At `stride = 4` (`1` pause), `[2, 5, 8, 11, 14, 17, 20][3::4]` selects `[11]`, splitting `40` layers into `(0, 11)` (`11` layers) and `(11, 40)` (`29` layers in one uninterrupted step, `+45%` longer than `(20, 40)`).
- At `stride = 2` (`3` pauses), `[2, 5, 8, 11, 14, 17, 20][1::2]` selects `[5, 11, 17]`, leaving `(17, 40)` (`23` layers).

Choosing the same number of pauses `keep = max(1, len(boundaries) // stride)` to minimize `(max_segment_layers, sum(span^2))` across `(0, *chosen, final_end)` selects:
- On `final_end = 40`: `(20,)` at `stride = 4` (`((0, 20), (20, 40))`, max `20` layers instead of `29`) and `(8, 14, 20)` at `stride = 2` (`8, 6, 6, 20`, max `20` layers instead of `23`), matching the 20-layer worst-case span of `stride = 1` with zero additional pauses.
- On `final_end = 21` (encoder-only chunks): `(11,)` at `stride = 4` (`11, 10`) and `(5, 11, 17)` at `stride = 2` (`5, 6, 6, 4`), unchanged from the control.

## Method

Interleaved 2-boot `--empty-kv-cache` A/B comparison (`ctrl1` -> `bal1` -> `ctrl2` -> `bal2`) over `spark-ds41f:exp-vllm-0-36-0-r3`, mounting `overlay/mixin.py` in the treatment profile and running identical seeded lanes (`--trial p2-ab --lanes prefill_stall sessions pacing`).

## Runs

(In progress)
