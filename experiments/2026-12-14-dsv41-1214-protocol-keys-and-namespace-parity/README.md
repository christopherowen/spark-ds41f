# DeepSeek-V4.1-Flash-1214 Tokenizer Protocol-Key Subtree / Namespace Parity and `verify_and_finish_shard_kernel` Greedy `stop_pos == steps` Guard

- **Base commit:** `759419e96` (`spark-ds41f-1214`)
- **vLLM series base:** `experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm` (`patch_head` `596a7f5a16e8`, upstream `vllm-project/vllm` `f07ca06331e1` + `0001..0024`)
- **Reference checkpoint & encoder:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`, `tokenizer.json` + `encoding/encoding.py`)

Promoted `releases/spark-ds41f-1214/`, `config/cluster.json`, `upstreams.lock.json`, and `candidate-83/vllm/` are left untouched. The vLLM tokenizer patch is staged here as [`0025-Fix-DeepSeek-V4.1-protocol-key-subtrees-and-tool-nam.patch`](0025-Fix-DeepSeek-V4.1-protocol-key-subtrees-and-tool-nam.patch) (`git am`-clean on top of `596a7f5a16e8`), and the `packages/spark_ds41` kernel guard fix is applied directly in `packages/spark_ds41/spark_ds41/sampling/tilelang_rejection.py`.

---

## 1. Root Causes & Fixes

### 1.1 `vllm/tokenizers/deepseek_v41.py` — `_PROTOCOL_KEYS = {"role", "type"}` skips nested schema and decoded-argument subtrees (`#1031` regression & `1214/encoding/encoding.py` parity break)
- **Root cause:** `_ControlSpellings._protect()` and `_escape_image_token_literal()` skipped any mapping entry whose key was in `_PROTOCOL_KEYS = frozenset({"role", "type"})`, even when `item` was a nested `Mapping`/`Sequence` (such as JSON Schema `"properties": {"role": {"type": "string", "description": "..."}, "type": {"type": "string", "enum": [...]}}` in `tools` or `response_format`) or a string inside a JSON-decoded `assistant.tool_calls[].function.arguments` `dict`.
- **Effect:**
  1. Added control tokens (`<think>`, `</think>`, `<｜User｜>`, `<｜end▁of▁sentence｜>`, `｜DSML｜`, etc.) inside `"role"` or `"type"` subtrees tokenized as real control token IDs instead of plain BPE text, diverging from `1214/encoding/encoding.py` (`tokenize_prompt()`).
  2. `<｜deepseek_image｜>` inside `"role"` or `"type"` schema subtrees or JSON-escaped `"\u003c\uff5cdeepseek_image\uff5c\u003e"` under `"role"`/`"type"` in `arguments` bypassed `_escape_image_token_literal()` and emitted raw image placeholder token `129264` on 0-image requests (`#1031`).
- **Fix:** Only treat `"role"` and `"type"` as protocol keys when `isinstance(item, str)` at message, content-block, or tool-wrapper level; protect and escape all keys and values inside tool function definitions/parameter schemas, `response_format` schemas, and decoded `arguments` mappings.

### 1.2 `vllm/tokenizers/deepseek_v41_encoding.py` — tool `namespace` parity with `1214/encoding/encoding.py`
- **Root cause:** Compared against `1214/encoding/encoding.py` (`tools_from_openai_format`, lines `220–235`):
  1. `_qualify_function_dict()` gated `ns_desc` fallback on `elif "description" in fn or "parameters" in fn:`, dropping `"description"` completely on parameterless tools without their own `"description"` (`{"type": "function", "namespace": {"name": "fs", "description": "Filesystem tools"}, "function": {"name": "pwd"}}`), and wrote `ns_desc` without the trailing `"\n"` (`f"{ns_desc}\n"`) when `fn` had empty or omitted `"description"`, diverging from `ns_desc + "\n" + (fn_desc or "")` and breaking `fn_desc.startswith(f"{ns_desc}\n")` idempotency on repeated normalization.
  2. `_normalize_tool_entry()` skipped `normalize_tool_namespace(tool)` on the flat-dict `else:` branch (`"function" not in tool`), leaving `"name"` unqualified and leaking `"namespace"` into `to_json()`.
- **Fix:** Write `f"{ns_desc}\n"` whenever a tool schema lacks a non-empty `"description"` (while keeping tool-call dicts with `"arguments"` untouched) and pass flat tool dicts through `normalize_tool_namespace(tool)` in `_normalize_tool_entry()`.

### 1.3 `packages/spark_ds41/spark_ds41/sampling/tilelang_rejection.py` — `verify_and_finish_shard_kernel` greedy `stop_pos == steps` guard
- **Root cause:** In `verify_and_finish_shard_kernel` (`line 2912`), when `steps < end - start - 1` (`kernel_steps < num_drafts`, e.g. `_spark_dummy_sampler_run` or any caller invoking `verify_and_resample_from_shards` / `verify_resample_and_alternates_from_shards` with `kernel_steps < num_drafts`), a greedy (`temp == 0`) request that accepted all `steps` verified drafts finished the draft loop with `stop_pos == steps`, `num_sampled[req] == steps + 1`, and `stop_row == start + steps < end - 1`. Because `(temp != T.float32(0)) | (stop_row == end - 1)` evaluated to `False`, `sampled[req, stop_pos]` was never written (retaining a stale `_ShardSamplingBuffers.sampled_rings` value from 8 steps earlier), which was then copied into `last_tok_s[0]`, corrupting without-replacement alternate masking when `num_alternates > 0`.
- **Fix:** `prepare_shard_packet_kernel` already populates candidate slot 0 at `stop_row` with the exact unmasked greedy argmax for every live row (`local_pos <= dead_row_cut`, which holds whenever `stop_pos == steps` under `temp == 0`), and `_block_best` has already reduced `best[0]` / `best_index[0]` across `gathered_packet[stop_row, ...]` immediately above `if tx == 0:`. Extending the guard to `(temp != T.float32(0)) | (stop_row == end - 1) | (stop_pos == steps)` commits the exact bonus token in 1 line with zero extra memory traffic or synchronization.

---

## 2. Verification

### Executed locally
- Applied `0025-Fix-DeepSeek-V4.1-protocol-key-subtrees-and-tool-nam.patch` via `git am` onto the exact `candidate-83` `596a7f5a16e8` files (`deepseek_v41.py` blob `ab990ccc`, `deepseek_v41_encoding.py` blob `935f842c`, `test_deepseek_v41.py` blob `35d58fdf`).
- Ran `pytest` on `tests/tokenizers_/test_deepseek_v41.py` (`64 passed`), all 15 `packages/spark_ds41/tests/tokenizers_/fixtures/deepseek_v41/encoding.json` reference fixtures, and direct token-ID parity + `#1031` 0-image tests against `DeepSeek-V4.1-Flash-1214` (`tokenizer.json` + `encoding/encoding.py`): 100% token-ID match in both `chat` (`588` tokens) and `thinking` (`619` tokens) modes, and `0` raw `129264` image tokens emitted across all `"role"`/`"type"` schema subtrees and JSON-escaped `arguments`.
- Ran `pytest` on `packages/spark_ds41/tests/v1/spec_decode/test_verify_and_finish_shard_guard.py` (verifying negative failure `-999` under the old guard and exact bonus commit under the updated AST guard across `stop_pos == steps < num_drafts`, early rejection, `dead_row_cut`, and `stop_row == end - 1`).
- Ran repository validation gates (`scripts/example_site.py` + `bin/spark --shape ... doctor` across all shapes, `python3 -m py_compile bin/spark`, `python3 -m unittest discover -s tests`, `scripts/` syntax checks, JSON validation, `python3 scripts/render_docs.py --check`, and `git diff --check`).

### Not executed in this PR
- No live container rebuild or GPU TileLang kernel execution on a DGX Spark ring was run for this PR (the CUDA kernel test in `test_verify_and_finish_shard_guard.py` is registered in `config/release-tests.json` `gate` for in-image execution on the next candidate build).
