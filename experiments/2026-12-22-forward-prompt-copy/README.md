# Let a long file edit finish while retaining the copy-draft guard

A one-line edit near the top of a Python file can leave thousands of tokens
unchanged. With 30 copy drafts, 100 fully accepted steps cover roughly
3,100 output tokens. The scheduler can hit that limit even when every byte
so far matches the requested file.

The hypothesis is that the scheduler can recognize a forward copy using
only the committed window and the prompt IDs it already holds. For this
correctness check the edit must reach a normal end, the tool argument must
decode to the expected file, and both repetition controls must still stop
early. The change is confined to the scheduler. See [base](base.json),
[candidate](candidate.json), [all attempts](runs/receipts.jsonl),
[summary](results.json) and [decision](decision.md).

## Reproduction

Use a 1221 environment with the settings in base.json. Both arms used the
same local API compatibility and Engram startup changes. The candidate
mounted the two changed scheduler modules read-only. Only those two files
changed in the runtime between arms. The test module was also mounted for
the CPU suite. In an environment importing that candidate, from the repo root.

```sh
python3 -m pytest -q packages/spark_ds41/tests/v1/core/test_runaway_guard.py
```

For the HTTP cases, set `BASE` to the server origin without `/v1` and `MODEL`
to the served model name. Use an idle server for the single-request cases.
The standard-library generator emits synthetic data only. The client must
treat `write_file` as an inert return value. Never execute model output.

```sh
fixture=experiments/2026-12-22-forward-prompt-copy/fixture.py
case_name=long
python3 "$fixture" "$case_name" --model "$MODEL" > request.json
python3 "$fixture" "$case_name" --expected > expected.py
curl -fsSN --max-time 180 "$BASE/v1/messages" \
  -H 'anthropic-version: 2023-06-01' -H 'content-type: application/json' \
  --data-binary @request.json > response.sse
```

Repeat with `path` (longer tool path), `plain` (text), `short` (1,687 tokens)
and `middle` (one price change in the middle). Each edit uses a 12,288-token
budget, no fixed seed, server temperature 1.0 and top_p 0.95. Inspect SSE
errors even for HTTP 200. For tools concatenate the `partial_json` deltas of
the single tool block and compare its decoded `content` against expected.py
as UTF-8 bytes. For plain text concatenate text deltas without trimming.
For interrupted streams the recorded prefix counts include only decodable
bytes of the incomplete string. Match the response ID with the scheduler
log to distinguish a guard stop from an ordinary length limit.

For each bounded repetition control use the chat completions endpoint.

```sh
for name in single cycle; do
  python3 "$fixture" "$name" --model "$MODEL" > "$name.json"
  curl -fsS --max-time 180 "$BASE/v1/chat/completions" \
    -H 'content-type: application/json' --data-binary "@$name.json" > "$name.out"
done
```

These controls use greedy sampling with thinking disabled. `single`
constrains output to the 1214 token for a space followed by "ping".
`cycle` requests six identical groups of rows with a 1,066-token period,
longer than the configured 1,024-token maximum for vLLM's repetition check.

## Observations

The original three idle tool calls stopped at the same 5,898-byte prefix of
the 9,529-byte file. Two returned a DSML error at character 75. Adding
29 characters to the path moved the error to character 104. Plain output
stopped at 5,958 bytes. The initial edit was present in each prefix.
No 16-token sequence occurred twice in the expected file or those prefixes.
Two other baseline attempts overlapped with unrelated activity and finished.
The short and middle controls finished as well.

On the candidate all three tool calls matched byte for byte. The first plain
reply ended normally and omitted one final LF. Its repeat matched exactly.
The scheduler logged a verified forward copy for each of these five requests.
The single-token control ended at 600/900 tokens with `repetition`. The
long-period control stopped at 5,232/7,600 after four complete periods and
part of the fifth, with `copy_draft_lock_in` at 100 steps.

The receipts preserve the order of attempts within each arm. They contain
selected measurements only. `generated` includes framing and any reasoning
tokens. `code_tokens` counts the returned file tokenized separately. Active
requests were sampled at launch. No user conversations, request IDs, host
identifiers or raw service logs are included.
