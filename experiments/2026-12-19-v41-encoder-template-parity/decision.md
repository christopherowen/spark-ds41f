# Retain the parity record; no runtime change

**Conclusion:** baseline main matches the pinned 2026-11-10 chat template on
30 of 57 cases, with token IDs matching wherever text matches. The four
reported changes are mixed:

- tool-result-only user turns already match in all five cases;
- bare `reasoning_effort="none"` matches, but explicit `thinking=True`,
  `enable_thinking=True` or `thinking_mode="thinking"` with `"none"` diverge;
- alias booleans alone match, but `thinking`/`enable_thinking` conflict
  precedence and explicit `None` values diverge;
- dict tool arguments match, while string arguments are accepted by the
  encoder and rejected by the template.

Explicit `thinking_mode` handling and validation are absent from this baseline
and are the subject of open PR #1457; they are recorded in `mode_baseline` and
not treated as a finding of this experiment. Other differences either match
documented DS4.1 extensions (API effort aliases including `ultra`,
image-placeholder escaping, assistant-terminated generation prompts, empty
assistant reasoning, `response_format`, `developer`) or are additional
observations (`thinking`/`reasoning` field aliases, client `content_blocks`,
top-level `tools` precedence).

This experiment records parity only. No runtime, configuration, image or
baseline is changed. Evidence: [results.json](results.json),
[runs/cases.jsonl](runs/cases.jsonl), [runs/host-parity.txt](runs/host-parity.txt).

**Follow-up candidates (not part of this PR):**

1. Decide whether explicit `thinking`/`enable_thinking` should win over
   `reasoning_effort="none"`, and whether `None` should mean absent, to match
   the 2026-11-10 template. Changing that also changes existing extension
   expectations, so it needs an owner decision.
2. Decide whether to keep OpenAI-style JSON-string tool arguments accepted (a
   deliberate compatibility layer today) or reject them like the template.
3. Re-run this probe after open PR #1457 lands and, if desired, extend it to
   `ChatCompletionRequest`/renderer defaults.

**Remaining check:** no serving image or GPU run was needed for prompt
encoding; live request behavior remains covered by the release tests. The
tokenizer file is fetched by hash and not committed.
