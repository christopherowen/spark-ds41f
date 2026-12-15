# Bound Silent DSML Parser Buffering in DeepSeek V4.1 Tool-Call States

- **Base commit:** `585cf27ce4` (`spark-ds41f-1214`)
- **vLLM series base:** `experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm` (`patch_head` `596a7f5a16e8`, `vllm-project/vllm` `f07ca06331e1` + `0001..0024`, `vllm/parser/deepseek_v41.py` blob `53727c9`)

Promoted `releases/spark-ds41f-1214/`, `config/cluster.json`, `upstreams.lock.json`, `config/release-tests.json`, and `candidate-83/vllm/` are left untouched. The `git am`-ready vLLM patch on top of `596a7f5a16e8` is staged here as [`0025-Bound-silent-DSML-parser-buffering-in-tool-states.patch`](0025-Bound-silent-DSML-parser-buffering-in-tool-states.patch), paired with regression tests in `packages/spark_ds41/tests/parser/engine/test_deepseek_v41_silent_buffer_bounds.py`.

## Motivation & Live Incident Evidence (2026-12-14)

During live serving on `spark-ds41f:1214` on 2026-12-14 (alongside a 1,253-second runaway stream prior to the 21:16 MT API wedge), two post-restart requests stalled silently for **900 seconds each** (`21:37–21:52 MT` and `21:53–22:08 MT`), generating ~360k tokens per request at 400–430 tok/s while emitting **zero SSE chunks** to the client until the client's 900s stale-stream timer cut the socket.

In `vllm/parser/deepseek_v41.py` (`_V41StructuralEngine` and `DeepSeekV41Parser`), several DSML tool-call states buffer incoming tokens without emitting SSE deltas while waiting for a closing delimiter:

- `_v41_headless_active` (`_v41_headless_raw` + `_v41_headless_held_ws`)
- `ParserState.TOOL_NAME` (between `<｜DSML｜ invoke name="` and `">`)
- `ParserState.TOOL_PREAMBLE` (whitespace before `<｜DSML｜ invoke name="`)
- `ParserState.TOOL_BETWEEN` (silent whitespace/text between invocations)
- `PARAM_HEAD` inside `ParserState.TOOL_ARGS` (after `<｜DSML｜ parameter` before `>`)
- `_v41_held_ws` (whitespace buffered behind a held `INVOKE_END`/`TOOL_END`)
- Unstreamed `TOOL_ARGS` deltas (e.g., an unclosed bare or `string="false"` parameter that holds back deltas until the closing tag arrives)

When a model enters a repetition loop inside any of these states without emitting the expected closing delimiter, the parser swallows tokens indefinitely with zero SSE output.

## Fix

- Defines two named caps in `vllm/parser/deepseek_v41.py`:
  - `MAX_SILENT_TOOL_BUFFER_CHARS = 8192`: bounds silent structural buffering in `_V41StructuralEngine` (`TOOL_NAME`, `TOOL_PREAMBLE`, `TOOL_BETWEEN`, unclosed `PARAM_HEAD`, `_v41_held_ws`, and `_v41_headless_active`).
  - `MAX_SILENT_TOOL_ARGS_CHARS = 16384`: bounds silent streaming buffering in `DeepSeekV41Parser.parse_delta` and `extract_tool_calls_streaming` when the parser remains inside a tool-call state while returning `None` (zero SSE deltas).
- On overflow, resets the silent buffer state and raises `GenerationError` (with no raw model output included in the message), which vLLM's streaming entrypoints convert into a structured SSE error response and cleanly close the stream.
- Legitimate large `string="true"` tool arguments emit SSE deltas on every chunk and remain unaffected.

## Verification

- `git am --3way --keep-cr` of `0025-Bound-silent-DSML-parser-buffering-in-tool-states.patch` onto `candidate-83` vLLM tree (`4b234236702c`) + `git diff --check`: clean.
- `pytest -v packages/spark_ds41/tests/parser/engine/test_deepseek_v41_silent_buffer_bounds.py`:
  - Before `0025`: `11 failed, 1 passed`.
  - After `0025`: `12 passed`.
- `pytest -q packages/spark_ds41/tests/parser/engine/test_deepseek_v41_dsml_provenance.py`: `88 passed`.
- `pytest -q tests/parser/engine/test_deepseek_v41.py tests/parser/engine/test_deepseek_v4.py` (in patched vLLM tree): `152 passed`.
- Repository gates: `bin/spark doctor` across all shapes, `python3 -m py_compile bin/spark`, `python3 scripts/render_docs.py --check`, `python3 -m unittest discover -s tests`, `git diff --check`.
