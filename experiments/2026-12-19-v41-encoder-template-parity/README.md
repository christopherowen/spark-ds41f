# DeepSeek V4.1 encoder parity with the 2026-11-10 template

The 1017 model repository's `chat_template.jinja` changed at revision
`08c8657f02291e11b6f6b63e0e16014f8e748518` (2026-11-10, template only, no
weights) after our `1bae0e10` snapshot. This experiment measures whether our
Python encoder renders the same prompts and token IDs as that template on the
reported changes and a wider matrix. It is a host-side correctness record: no
model weights, GPU, image, serving configuration or promoted runtime state is
changed.

## Pinned identity

- Repository base: `cba3ceef871fff45c754eecf157fbbf11ce24943` (`2026-12-14-spark-ds41f-1214`).
- vLLM: `f07ca06331e194be6b7ef56504f38a0f258535ee` plus the candidate-83 24-patch
  series (`patchset_sha256` `e862c22ae7aaa674f041b6a8824a808dd3a7f935778cbac3f8061fc7cee74318`,
  patch head `596a7f5a16e8106e23e978ea86c2fafc021f5857`, expected tree
  `4b234236702cb607293b7613234dc31927a754f3`).
- Baseline encoder files copied under `overlay/vllm/tokenizers/`:
  - `deepseek_v41.py` — git blob `ab990ccc5fd0e7a1cc0e84961e092c2befb99b4f`,
    SHA-256 `9581791f885df191a1b6aad488c3c55da4e93570fc26b7afd262479da61d2c35`
  - `deepseek_v41_encoding.py` — git blob `935f842c63596d10ef9aea5f95c5a734f3f3fbff`,
    SHA-256 `679a296c1a2742d1275dd9da5dae50be73e79452493a47f34b6ea0d78ab41714`
- Template: `deepseek-ai/DeepSeek-V4.1-Flash-1017` @
  `08c8657f02291e11b6f6b63e0e16014f8e748518`, 16,722 bytes, SHA-256
  `95b7033a693b321ceaefb6f89ad07d1e0cf2b095305711f934a4ac649456739d`, MIT.
  `fixtures/chat_template.jinja` is an unmodified copy; `fixtures/LICENSE` is the
  model repository's MIT license (`Copyright (c) 2023 DeepSeek`).
- Tokenizer: `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170`
  and `08c8657f02291e11b6f6b63e0e16014f8e748518` are byte-identical
  `tokenizer.json` (`6,367,257` bytes, SHA-256
  `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`). The
  tokenizer is fetched from the pinned Hub revision and not committed because of
  its size.
- Run environment: Python 3.12.10, transformers 5.8.1, tokenizers 0.22.2.

## Methodology

`probe_encoder_template_parity.py` renders 57 cases through the pinned template
(`fixtures/chat_template.jinja`, using the tokenizer's chat-template engine) and
through the baseline `get_deepseek_v41_tokenizer(...).apply_chat_template` path
with the overlay files. For each case it compares rendered text, token IDs and
error behavior. Cases are grouped as:

- `control`: ordinary requests and error controls;
- `claim_*`: the four reported template changes;
- `mode_baseline`: explicit `thinking_mode` behavior on baseline main (separate
  from open PR #1457, which adds it);
- `extension`: documented DS4.1 extensions that intentionally differ from the
  template (see `config/release-tests.json` deselections and
  `packages/spark_ds41/tests/tokenizers_/test_deepseek_v41_extensions.py`,
  `test_deepseek_v41_effort.py`);
- `other`: additional divergences observed on baseline main.

No runtime source was changed in this experiment. The baseline overlay is an
exact copy of the candidate-83 files, not a patched encoder.

## Results

`results.json` holds the normalized per-case records and summary;
`runs/cases.jsonl` holds every input, full rendered text and error for both
sides; `runs/host-parity.txt` is the console summary. Counts over 57 cases:

| Outcome | Count |
| --- | ---: |
| `MATCH` (text and token IDs identical) | 30 |
| `DIFF` (both render, text differs) | 17 |
| `ONE_ERROR_REFERENCE` (template raises, encoder accepts) | 8 |
| `BOTH_ERROR` (both reject; error classes differ) | 2 |

### The four reported changes

1. **`reasoning_effort="none"` turns thinking off unless set explicitly.**
   Bare `none` matches (chat); `thinking=False` and `thinking_mode="chat"` with
   `none` match. Explicit `thinking=True`, `enable_thinking=True` or
   `thinking_mode="thinking"` with `none` diverge: the template keeps thinking
   on (budget 75), while baseline main forces chat. See `none_alone`,
   `none_with_thinking_true`, `none_with_enable_thinking_true`,
   `none_with_thinking_mode_thinking`.
2. **`thinking` and `enable_thinking` are aliases.**
   Each boolean alone matches. Conflicts and `None` diverge: the template lets
   `thinking` win over `enable_thinking` (so `thinking=False, enable_thinking=True`
   is chat), while baseline treats them with `bool(thinking or enable_thinking)`;
   `thinking=None` / `enable_thinking=None` fall through to default thinking in
   the template but count as present-and-false in baseline. See
   `alias_thinking_false_enable_true`, `alias_thinking_none`,
   `alias_enable_thinking_none`, `alias_both_none`.
3. **A user message holding only tool results does not start a turn.**
   All five tool-turn cases match, including `drop_thinking` true/false, a
   following assistant answer, a tool result followed by a user turn and a
   mid-conversation system message. The direct client `content_blocks` form is
   an internal wrapper input and differs separately (`other_tool_result_in_user_content_blocks`).
4. **Tool-call arguments must be dicts.**
   Dict, empty-dict, non-object list and non-object number arguments match
   (both wrap non-mapping values under `arguments`). JSON/plain string
   arguments raise in the template but are accepted and decoded by the encoder
   (`tool_args_string_json_object`, `tool_args_string_empty_object`,
   `tool_args_string_plain`). Missing arguments fail on both sides with
   different error classes (`tool_args_missing`).

### Other observed differences

- `mode_baseline`: baseline main ignores `thinking_mode` and does not validate
  it (`mode_chat`, `mode_invalid_auto`, `mode_null`,
  `mode_chat_overrides_thinking_true`, `mode_thinking_overrides_thinking_false`).
  Open PR #1457 adds explicit `thinking_mode` handling and validation; this
  record is the baseline before that PR and does not apply it.
- Documented extensions: `reasoning_effort` aliases `medium`/`minimal` match the
  template, while `ultra` is accepted by DS4.1 and rejected by the template;
  image-placeholder text is escaped rather than rejected; an
  assistant-terminated conversation opens a new turn under the API default;
  empty assistant reasoning renders `</think>` instead of `<think></think>`;
  top-level `response_format` is injected; `developer` is accepted. These are
  covered by existing DS4.1 extension tests and `config/release-tests.json`
  deselections.
- Other differences: assistant `thinking` vs `reasoning` field aliases,
  client `content_blocks` stripping, and top-level `tools` overwriting a
  system-message tool catalog.

## Reproduce offline

The template fixture and overlay are committed. Fetch the pinned tokenizer
(`08c8657f02291e11b6f6b63e0e16014f8e748518` or `1bae0e10…`; identical) and
verify its SHA-256. From this directory:

```sh
python3 probe_encoder_template_parity.py --tokenizer /path/to/tokenizer.json
python3 -m unittest discover -s . -p 'test_*.py' -v
```

The probe re-checks the template and overlay hashes before running. It uses
only CPU and the three packages above; `test_probe.py` is stdlib-only and locks
the saved summary and TODO-claim outcomes.

## Limits

- This compares prompt encoding directly through `apply_chat_template`; it
  does not model `ChatCompletionRequest` normalization or
  `DeepseekV41Renderer.resolve_chat_params` endpoint defaults.
- It uses the baseline before open PR #1457; rerun against that branch after it
  lands for the explicit-mode cases.
- It covers synthetic message shapes and one tokenizer; multimodal media,
  model generation and serving image qualification are out of scope.

See [decision.md](decision.md).
