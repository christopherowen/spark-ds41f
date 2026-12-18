# Bound Silent DSML Parser Buffering in DeepSeek V4.1 Tool-Call States

- **Base commit:** `585cf27ce4` (`spark-ds41f-1214`)
- **vLLM series base:** `experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm` (`patch_head` `596a7f5a16e8`, `vllm-project/vllm` `f07ca06331e1` + `0001..0024`, `vllm/parser/deepseek_v41.py` blob `53727c9`)

Promoted `releases/spark-ds41f-1214/`, `config/cluster.json`, `upstreams.lock.json`, `config/release-tests.json`, and `candidate-83/vllm/` are left untouched. The `git am`-ready vLLM patch on top of `596a7f5a16e8` is staged here as [`0025-Bound-silent-DSML-parser-buffering-in-tool-states.patch`](0025-Bound-silent-DSML-parser-buffering-in-tool-states.patch), paired with regression tests beside it in [`test_deepseek_v41_silent_buffer_bounds.py`](test_deepseek_v41_silent_buffer_bounds.py) (matching the repository convention for unpromoted experiment suites so `scripts/release_tests.py check` stays clean until `0025` is promoted).

## Motivation & Live Incident Evidence (2026-12-14)

During live serving on `spark-ds41f:1214` on 2026-12-14 (alongside a 1,253-second runaway stream prior to the 21:16 MT API wedge), two post-restart requests stalled silently for **900 seconds each** (`21:37–21:52 MT` and `21:53–22:08 MT`), generating ~360k tokens per request at 400–430 tok/s while emitting **zero SSE chunks** to the client until the client's 900s stale-stream timer cut the socket.

In `vllm/parser/deepseek_v41.py` (`_V41StructuralEngine` and `DeepSeekV41Parser`), several DSML tool-call states buffer incoming tokens without emitting SSE deltas while waiting for a closing delimiter:

- `_v41_headless_active` (`_v41_headless_raw` + `_v41_headless_held_ws`)
- `ParserState.TOOL_NAME` (between `<｜DSML｜ invoke name="` and `">`)
- `ParserState.TOOL_PREAMBLE` (whitespace before `<｜DSML｜ invoke name="`)
- `ParserState.TOOL_BETWEEN` (silent whitespace/text between invocations)
- `PARAM_HEAD` inside `ParserState.TOOL_ARGS` (after `<｜DSML｜ parameter` before `>` outside quoted attributes)
- `_v41_held_ws` (whitespace buffered behind a held `INVOKE_END`/`TOOL_END`)
- Unstreamed `TOOL_ARGS` deltas (e.g., an unclosed bare or `string="false"` parameter that holds back deltas until the closing tag arrives)

When a model enters a repetition loop inside any of these states without emitting the expected closing delimiter, the parser swallows tokens indefinitely with zero SSE output.

## Fix

- Defines three named caps in `vllm/parser/deepseek_v41.py`:
  - `MAX_SILENT_TOOL_BUFFER_CHARS = 8192`: bounds silent structural buffering in `_V41StructuralEngine` (`TOOL_NAME`, `TOOL_PREAMBLE`, `TOOL_BETWEEN`, unclosed `PARAM_HEAD`, and `_v41_headless_active`). `PARAM_HEAD` tracks quote state so `>` inside an unclosed quoted attribute (e.g., `name="x>`) keeps counting until `>` closes outside quotes. For `_v41_held_ws` (held closer lookahead), exceeding `MAX_SILENT_TOOL_BUFFER_CHARS` releases the held closer as literal text via `_v41_release_literal()`, bounding unresolved lookahead while preserving literal closer recovery in long string arguments across chunk boundaries.
  - `MAX_SILENT_TOOL_ARGS_CHARS = 16384`: bounds silent streaming buffering in `DeepSeekV41Parser.parse_delta` and `extract_tool_calls_streaming` when the parser remains inside `TOOL_ARGS` returning `None` for non-JSON or malformed arguments (or text outside valid parameter boundaries).
  - `MAX_SILENT_HELD_ARG_CHARS = 262144`: hard outer bound for syntactically valid held arguments that cannot stream incrementally (such as a large `string="false"` JSON array/object verified incrementally in O(len(delta)) by `_JsonPrefixValidator`, or a schema-held parameter). Legitimate large JSON arguments > 16,384 chars complete cleanly while runaway valid-looking JSON loops still terminate well below the 900s / ~360k-token incident.
- On overflow, resets the silent buffer state and raises `GenerationError` (with no raw model output included in the message), which vLLM's streaming entrypoints convert into a structured SSE error response and cleanly close the stream.
- Legitimate large `string="true"` tool arguments emit SSE deltas on every chunk and remain unaffected.

## Verification

- `git am --3way --keep-cr` of `0025-Bound-silent-DSML-parser-buffering-in-tool-states.patch` onto `candidate-83` vLLM tree + `git diff --check`: clean.
- `pytest -v experiments/2026-12-15-bound-dsml-silent-parser-buffer/test_deepseek_v41_silent_buffer_bounds.py`: `19 passed` (covering all silent structural states, quoted `>` in `PARAM_HEAD`, chunk-boundary-invariant held-closer literal recovery, malformed/pathological JSON at 16,384, valid large `string="false"` JSON array & object > 16,384 chars in both `parse_delta` and `extract_tool_calls_streaming`, runaway valid JSON at `MAX_SILENT_HELD_ARG_CHARS`, large streaming `string="true"`, and bounded headless recovery).
- `pytest -q packages/spark_ds41/tests/parser/engine/test_deepseek_v41_dsml_provenance.py packages/spark_ds41/tests/parser/engine/test_token_id_scanner_provenance.py packages/spark_ds41/tests/tool_parsers/test_deepseekv41_tool_parser.py`: `292 passed`.
- `pytest -q tests/parser/engine/test_deepseek_v41.py tests/parser/engine/test_deepseek_v4.py` (in patched vLLM tree): `152 passed`.
- `scripts/release_tests.py check`: zero new unclassified files introduced by this PR.
- Repository gates: `bin/spark --shape <shape> doctor` across all 16 shapes, `python3 -m py_compile bin/spark`, `python3 scripts/render_docs.py --check`, `python3 -m unittest tests/test_vllm_canonical_seams.py tests/test_source_locks.py tests/test_releases.py`, `git diff --check`.
