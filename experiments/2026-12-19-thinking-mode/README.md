# DeepSeek V4.1 thinking_mode (#1414)

On 1214 a single user message, `Hola`, opens a reasoning turn even when
`chat_template_kwargs.thinking_mode` is `"chat"`. The V4.1 output parser
also starts in reasoning mode. Changing only the prompt could put an
ordinary answer in the reasoning field.

Patch 0025 translates an explicit mode for both consumers. The pinned
`chat_template.jinja` checks the mode before the boolean aliases or
`reasoning_effort`. An explicit `"thinking"` with effort `"none"` uses
the template's default budget. Requests without the mode keep the existing
vLLM rules. The renderer validates the raw mode before applying startup
defaults. The shared merge drops `null` and `"auto"` as unset, but both
are invalid explicit values in the checkpoint template.

The acceptance test compares rendered text and token IDs with the shipped
template, checks where the answer lands in full and streamed replies, and
requires invalid modes to raise `ValueError`. The in-process HTTP test
uses the chat router, exception handlers and serving parser with a stop at
prompt rendering. Each bad mode must yield HTTP 400 before that point.
Conflicting controls are the main compatibility risk for clients that sent
an ignored field.

## Reproduce

The base and candidate use the same 1214 files. From the repository root
on a fresh checkout, prepare the candidate with the recorded lock.

```sh
e=experiments/2026-12-19-thinking-mode
python3 scripts/example_site.py
bin/spark doctor
bin/spark build prepare --only vllm
bin/spark --cluster-config "$e/candidate.json" doctor
bin/spark --cluster-config "$e/candidate.json" build prepare --only vllm
```

For the CPU comparison set `MODEL_DIR` to the local snapshot in
[base.json](base.json). Only the tokenizer and template are read. The
following runs in a disposable container with no GPU or network. The first
pytest invocation is expected to fail on 1214. Each invocation starts a
fresh Python process.

```sh
docker run --rm --network none --cpus 2 --memory 6g \
  -e HF_HUB_OFFLINE=1 -e MODEL_DIR=/model -e OMP_NUM_THREADS=1 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$(realpath "$MODEL_DIR/tokenizer.json"):/model/tokenizer.json:ro" \
  -v "$(realpath "$MODEL_DIR/chat_template.jinja"):/model/chat_template.jinja:ro" \
  -v "$PWD/$e:/case:ro" --entrypoint bash spark-ds41f:1214 -ec '
    check() { python3 -m pytest -p no:cacheprovider -q --tb=short /case/test_thinking_mode.py; }
    rc=0
    check || rc=$?
    test "$rc" = 1
    cd /opt/spark-ds41f/candidate/vllm
    patch -p1 < /case/vllm/0025-deepseek-v41-thinking-mode.patch
    check
  '
```

The recorded run supplied the same test and patch over stdin to the
image ID in `base.json` and checked their hashes in the container.
[Final comparison](runs/client-comparison.txt) includes the tokenizer,
parser, encoder and renderer hashes before and after applying the patch.
[The earlier comparison](runs/comparison.txt) used the three-file patch
and 18-case test at `5fb54732e`. To isolate the missed cases, run the
final test file against that first patch with `-k test_http_rejection`.
The original HTTP probe covered streaming requests only. The final test
also checks regular requests and explicitly fails on reaching rendering.

[Live requests](runs/live.jsonl) are the unmodified service control. Replay
each `kwargs` object as `chat_template_kwargs` on `POST /v1/chat/completions`
with `return_token_ids: true`, the first row's model, temperature and token
limit, and one user message containing the first row's prompt. Compare the
complete prompt IDs. No generated text is needed.
