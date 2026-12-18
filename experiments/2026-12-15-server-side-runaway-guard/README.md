# Server-Side Runaway Generation Guard

- **Base commit:** `585cf27ce4` (`spark-ds41f-1214`)
- **Scope:** `packages/spark_ds41/spark_ds41/scheduler/runaway_guard.py`, `packages/spark_ds41/spark_ds41/scheduler/mixin.py`, `packages/spark_ds41/tests/v1/core/test_runaway_guard.py`

Promoted `releases/spark-ds41f-1214/`, `config/cluster.json`, `upstreams.lock.json`, `config/release-tests.json`, and `candidate-83/vllm/` are left untouched.

## Motivation & Live Incident Evidence (2026-12-14)

During live serving on `spark-ds41f:1214` on 2026-12-14, no server-side guard stopped a single looping request from pinning a decode slot indefinitely:

- One runaway stream (`20:59–21:20 MT`) ran for **1,253 seconds** (~20 minutes, 1,367,337 bytes across 2,965 chunks in tool-call arguments with `finish_reason_seen=False`) before the API wedged at `21:16 MT` with `1 request running` and required container replacement.
- Two post-restart requests (`21:37–21:52 MT` and `21:53–22:08 MT`) stayed locked at **`Mean acceptance length: 31.00`** (`30/30` full-length copy-draft acceptance, 400–430 tok/s) for **900 seconds each** (~360k tokens per request) until the client stale-stream timer cut the socket.

vLLM's optional `SamplingParams.repetition_detection` is unset by default and only checks contiguous tail patterns up to a small `max_pattern_size`; longer repeating cycles inside tool arguments or locked onto `copy_drafts` (`MAX_LEVEL=256`) run unbounded until `max_tokens` or client disconnect.

## Fix

Adds `RunawayGuard` in `packages/spark_ds41/spark_ds41/scheduler/runaway_guard.py` and wires it into `SparkSchedulerMixin` (`update_from_output`, `_update_request_with_output`, `_spark_init_scheduler`, and `_spark_forget_request`):

1. **Sustained full-length copy-draft lock-in (`RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS = 100`):** tracks per-request consecutive verification steps achieving 100% acceptance at the full copy-draft lookahead width (zero rejections). Any rejection or non-full step resets the streak. At `copy_drafts.max_drafts=30`, 100 consecutive steps represents 3,100 identically copied tokens without a single divergence.
2. **Repeated identical n-grams inside tool arguments (`RUNAWAY_TOOL_NGRAM_SIZE = 16`, `RUNAWAY_TOOL_NGRAM_MAX_REPEATS = 64`, `RUNAWAY_TOOL_NGRAM_WINDOW_TOKENS = 8192`):** once a request enters a DSML tool block (`DEEPSEEK_V41_DSML_ATOM_TOKEN_ID = 128825`) or is actively constrained to tool-call output (`is_structured_tool_output_request`: DeepSeek V4.1 tool `structural_tag` or `tool_choice="required"` tool-array JSON schema after `reasoning_ended`), tracks non-overlapping occurrences of identical 16-token n-grams in an O(1)-per-token bounded rolling window. Ordinary `response_format` JSON schemas, `json_object`, `regex`, `OrFormat` auto-tool+schema responses, and `<think>` reasoning prose are excluded from the tool-argument detector so non-tool structured output never false-positives. Requiring 64 non-overlapping occurrences (>=1,024 tokens of repeated argument sequence) prevents false positives on short divider lines or normal code while cutting looping tool arguments in seconds.
3. **Clean per-request termination:** when either guard trips, only the offending request is marked `RequestStatus.FINISHED_LENGTH_CAPPED` (`FinishReason.LENGTH` / `finish_reason="length"`), its KV blocks and decode slot are freed via the normal scheduler stop path, and concurrent healthy requests continue unaffected.

## Verification

- `pytest -v packages/spark_ds41/tests/v1/core/test_runaway_guard.py`: `20 passed`.
- `pytest -q packages/spark_ds41/tests/v1/core/test_repetition_detection_seams.py`: `4 passed`.
- Repository gates: `bin/spark --shape <shape> doctor` across all 16 shapes, `python3 -m py_compile bin/spark`, `python3 scripts/render_docs.py --check`, `python3 -m unittest tests/test_vllm_canonical_seams.py tests/test_source_locks.py tests/test_releases.py`, `git diff --check`.
