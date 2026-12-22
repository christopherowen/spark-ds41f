# Keep the prefill overlap when a loaded vector steers nothing

**Status: not built, not measured on a GPU.** Base commit: `ae48823b1e3` (candidate-88 performance).

**One variable:** what decides that a sequence-parallel prefill layer may run its two halves overlapped (`run_ab_ffn_sp`). It was "no GLP vector is loaded". It is now "this step steers no request".

## Why

1221 loads the weightless vector for its second served name, so `self.glp` is never `None` and the overlap is off for every prompt. The overlap logs `[ab_ffn] active` once per boot. Of seven recorded boots since 2026-12-19, the four without a vector logged it and the three with one did not.

On an unsteered step, `GLPSteering.steer` also waited for the last W2 band and summed every rank's parts before it checked whether to launch. The sum was then dropped.

Seconds to first token, `bin/spark bench` prefill, same prompts:

| Build | Vector | 16K | 32K | 131K |
|---|---|---:|---:|---:|
| r9, r10b, r10d, r11b, r11c, r11d (one run each, mean) | none | 1.031 | 1.954 | 7.449 |
| r13z8 (3 runs) | loaded | 1.132 | 2.044 | 7.842 |
| r13z12 = 1221 (3 runs) | loaded | - | 2.060 | 7.865 |

Many kernels changed between these builds, so the table does not prove the cause. `1221-no-vector.json` does: it is the released image without the vector.

## Change

- `DeepseekV4DecoderLayer.forward`: the overlap asks `_glp_should_launch`, and the attention write goes to `steer_attn` only on a layer the step steers.
- `DeepseekV4Model.forward`: the layer's write goes to `steer` only on a layer the step steers.

A step with a steered request runs as before, without the overlap.

## Checks

`test_a_loaded_vector_costs_an_unsteered_prefill_nothing` runs the real model forward on three simulated ranks. It fails on the base commit. It ran here with stand-ins for vLLM and TileLang; the package's own suite has not run.

## To measure

`prefill.json`: the released image without the vector, then this image twice. Pass: 131K at or under 7.5 s with the vector loaded, and `[ab_ffn] active` in every rank's log.

1221 was qualified with the overlap off, so determinism and output drift need a fresh run.
