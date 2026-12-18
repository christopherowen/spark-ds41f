# Fix Empty `batch_queue` Crash on Structured Outputs with Sink Rejection

- **Base commit:** `759419e964` (`main`)
- **vLLM series base:** `experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm` (`patch_head` `596a7f5a16e8`, `vllm-project/vllm` `f07ca06331e1` + `0001..0024`, `vllm/v1/engine/core.py` blob `234752b71eeb`)

Promoted `releases/spark-ds41f-1214/`, `config/cluster.json`, `upstreams.lock.json`, `config/release-tests.json`, and `candidate-83/vllm/` are left untouched. The `git am`-ready vLLM patch on top of `596a7f5a16e8` is staged here as [`0025-Fix-empty-batch-queue-crash-on-structured-outputs-wi.patch`](0025-Fix-empty-batch-queue-crash-on-structured-outputs-wi.patch), paired with a regression test in `packages/spark_ds41/tests/v1/engine/test_late_admission_sink.py`.

> **Note for `candidate-86`+ rebase:** Patch `0032-Add-layer-boundary-prefill-preemption-seams.patch` wraps this block in an `else:` branch (adding 4 spaces of indentation); the same 2-line condition (`not scheduler_output.pending_structured_output_tokens or not batch_queue`) applies identically inside that branch.

## Root Cause

In patch `0008-Add-scheduler-prefill-yield-late-admission-and-Engin.patch`:

1. `AsyncScheduler._update_after_schedule` (`vllm/v1/core/sched/async_scheduler.py`) sets:
   ```python
   pending_structured_output_tokens |= (
       request.num_output_placeholders > 0
       or (self.sink_rejection and cur_num_spec_tokens > 0)
   )
   ```
   Under `sink_rejection`, the prefill step holds its sampled token as `sink_provisional` without incrementing `request.num_output_placeholders`, so `self.sink_rejection and cur_num_spec_tokens > 0` ensures a decode step scheduled *while the prior step is still in `batch_queue`* waits for that prior step before building the grammar bitmask.
2. However, when `batch_queue` is **empty** (e.g., the prior step has already drained from `batch_queue`, or after a non-final prefill segment / single-slot step drains the queue), `AsyncScheduler` still marks `pending_structured_output_tokens = True`.
3. `EngineCore.step_with_batch_queue` (`vllm/v1/engine/core.py`) then takes the `else:` branch, assigns `self.deferred_step = (scheduler_output, exec_future)` without appending to `batch_queue`, skips `elif not batch_queue:`, and immediately executes `batch_queue.pop()` on an empty deque:
   ```
   File ".../vllm/v1/engine/core.py", line 998, in step_with_batch_queue
     future, scheduler_output, exec_model_fut = batch_queue.pop()
   IndexError: pop from an empty deque
   ```

## Fix

In `EngineCore.step_with_batch_queue`:
- Guard deferral with `or not batch_queue` (`if not scheduler_output.pending_structured_output_tokens or not batch_queue:`). Because `AsyncScheduler` already sets `has_structured_output_spec_decode = True` whenever `cur_num_spec_tokens > 0`, the existing immediate branch backfills draft token IDs, builds the grammar bitmask, and samples without crashing.
- When `batch_queue` is non-empty, behavior is unchanged — `self.deferred_step` still waits for the prior in-flight batch to drain before updating the grammar and sampling.

## Verification

- **Unit test (`packages/spark_ds41/tests/v1/engine/test_late_admission_sink.py`):**
  - `test_structured_step_with_empty_batch_queue_samples_immediately`: reproduces the exact `IndexError: pop from an empty deque` on unpatched `candidate-86-r1` (`core.py` without the guard) and passes with the fix, confirming exact committed tokens, grammar acceptance, and `sink_rejection` draft-zero rejection (`CAN` excluded).
- **Live 2× DGX Spark (`tp2-direct`, `dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED`, `sink_rejection=1`):**
  - Solo strict `json_schema` request (empty `batch_queue`) and 2× concurrent strict `json_schema` requests both return valid schema-conforming JSON with zero errors.
