# Stream DSML object and array tool arguments while they are written

A `git am`-ready vLLM patch on top of `candidate-83` (`patch_head` `596a7f5a16e8`):
[0025-Stream-DSML-object-and-array-arguments-while-written.patch](0025-Stream-DSML-object-and-array-arguments-while-written.patch).
The promoted recipe, `config/cluster.json`, `upstreams.lock.json` and `candidate-83/vllm/` are not
touched. The number 0025 is provisional (PR #1421 also stages a 0025).

## The fault

`vllm/parser/deepseek_v41.py` streams `string="true"` values as they are written. A
`string="false"` value is `json.loads`-ed, which fails until the value is complete, and the engine
re-converts the arguments only on deltas that contain `>`. So a value that is a JSON object or array
(a document with parts, a list of edit operations) arrives in one piece when its parameter closes.
A client that renders streamed tool arguments shows nothing until then.

## The change

- An open `string="false"` value that starts with `{` or `[` is parsed with `partial_json_parser`
  (already in the image) in `_structural_dsml_arg_converter` and `_args_from_boundaries`.
- `DeepSeekV41Parser._safe_arg_prefix` (override) streams the serialised value only up to the part
  that later text can extend and not change: it drops the closers the partial parse added, the last
  number or literal, and the closing quote of the last string. The last string streams only when the
  tool schema at its path has exactly the `string` type, or no schema there; otherwise the whole string
  is held back, because `_fix_arg_types` / `coerce_to_schema_type` could still turn it into another
  value (`"True"`, `" 12 "`, `"[1]"`, ...).
- **Duplicate members:** while object and array values stream, a duplicate member in such a value
  keeps its first value (`json.loads(..., object_pairs_hook=...)` in the final conversion). Plain
  JSON keeps the last one; here a later duplicate would replace text the client already received.
  Partial parsing follows the same policy: once an object repeats a complete key, the value stops
  streaming (the text already sent agrees with the first member).
- The last string streams only when the converter produced a JSON string there before coercion; a
  number under a `string` schema is coerced to text whose digits can still change.
- No structure streams when a container on the path to the last value was made by coercion (a string
  leaf such as `"{}"` under an `object` schema can still become `"{}garbage"`): every container on
  that path must exist in the converter's output before `_fix_arg_types`.
- Safety net at the end of a call: if an object or array value has streamed and the final conversion
  does not start with the streamed text (for example valid JSON followed by stray text, which the final
  conversion keeps as a raw string), `_flush_arg_converter` raises `GenerationError` (as 0022 does for
  an incomplete parameter) instead of closing the streamed text into other arguments.
- The open-value extenders return a forcing extender for such a value: a re-conversion runs on a JSON
  delimiter, `<`, `>`, or after 32 characters, which bounds the cost of re-parsing long arguments.
- Before parsing, a trailing partial DSML tag, an incomplete `\u` escape and a lone high surrogate
  are cut, so no text is streamed that the final value does not have. The escape check is a bounded
  suffix scan plus one walk over the backslash run (linear; no regex backtracking).
- Kill switch: `VLLM_DSV41_STREAM_JSON_VALUES=0`.

Joined argument pieces always equal the final arguments; `string="true"` and scalar values behave as
before.

## Evidence

Unit tests (in the patch): `tests/parser/engine/test_deepseek_v41_json_values.py`, 196 cases — object
and array values at chunk sizes 1/3/32, an object value followed by more parameters, nested strings
coerced to integer/boolean by the schema (incl. `"True"`, `" FALSE"`, `" 12 "`, `"+7"`, `"1"`), a
string-typed nested field that must still stream, prefix-related duplicate members (`"he"` then `"hello"`, nested and in arrays), a long number under a string schema, a 20,000-backslash run, and 80
random JSON values (escapes, unicode, emoji, indented
and compact forms), each with and without a DSML atom token. Every case checks that the joined pieces
parse to the call's arguments; the streaming cases also check the piece count.

| Run (in `spark-ds41f:1214`, `--noconftest` because the image lacks `tblib`) | Result |
|---|---|
| New tests, stock `deepseek_v41.py` | 14 failed (piece counts), 82 passed |
| New tests, first version of this PR (`ca8fbf9`) | 14 of the 29 first-round review cases fail |
| New tests, second version (round-1 fixes) | 18 of the 29 second-round review cases fail |
| New tests, third version (round-2 fixes) | 7 of the 24 third-round review cases fail |
| New tests, fourth version (round-3 fixes) | 18 of the 18 fourth-round cases deliver other arguments |
| New tests, patched | 196 passed (the 18 stray-text cases all fail the call) |
| `tests/parser/engine/test_deepseek_v41.py`, `test_deepseek_v4.py`, `test_parser_engine.py`, `tests/tool_parsers/test_deepseekv4_tool_parser.py`, and `packages/spark_ds41/tests/` parser + tool-parser suites, stock vs patched | identical: 431 passed, 7 failed, 248 errors in both (the failures and errors come from the missing conftest, not from this change) |

Live, tp3-triangle on 1214 (`spark-ds41f:1214` + this patch), one streamed call of about 1,000
characters, `temperature 0`, thinking off:

| Arguments | Stock | Patched |
|---|---|---|
| two strings | 99 pieces | 102 pieces |
| text inside an object | 4 pieces, largest 1,041 characters | 39 pieces, largest 46, longest gap 0.19 s |
| list of objects | 1 piece after 3.5 s | 37 pieces, first after 0.5 s |

Not run: the full repository test setup (with conftest) and a release benchmark; the change is
parser-only and does not touch the model, kernels or scheduler.
