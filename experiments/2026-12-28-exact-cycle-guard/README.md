# Stop only exact cycles in the runaway guard

Base commit: `ad767b877`. One variable: the rule in `scheduler/runaway_guard.py`. Fixes issue 1525.

## Fault

The tool-argument check stopped a request once any 16-token n-gram had occurred 64 times in 8,192 tokens. It did not look at what came
between the occurrences, so 64 different rows that share 16 tokens tripped it. The copy-draft check stopped any 3,100 tokens copied in full
that were not the next forward copy of the prompt. [The record of that exemption](../2026-12-23-copy-guard-and-engram-fixes/README.md) already
names a file asked for twice in one answer as cut off when it should not be.

## Rule

A request is stopped when its output ends in one block, of any length, repeated without one token of difference at least three times, over
8,192 tokens inside a tool call or 16,384 outside one. The copy-draft streak is now only reported in the log.

| Output | Before | After |
|---|---|---|
| Rows that differ in an id, any number of them | stopped near row 64 when they share 16 tokens | finishes |
| A text written twice, or copied again from the prompt | stopped when copied by drafts in full | finishes |
| One line repeated inside a tool call | about 1,024 tokens | about 8,192 tokens |
| An exact loop in plain text | 3,100 tokens, only with every copy draft accepted | 16,384 tokens, in any case |
| **A short loop that changes a counter on every turn** | stopped inside a tool call when turns share 16 tokens | **not stopped** |

The last row is the cost of the change. Those tokens are the ones of a numbered list, so a token rule cannot tell them apart. Such a loop now
runs to the request's `max_tokens` or the context limit.

## Checks

`check_rows.py` runs the row shapes of issue 1525 and four loops through a guard file, with no GPU:

```sh
python check_rows.py runaway_guard.py tokenizer.json
```

`rows-before.txt` is the base commit and `rows-after.txt` this change. `test_runaway_guard.py` passes (55) with this branch's package over the vLLM of
`spark-ds41f-1221`; it has not run against the vLLM series of `main`.

A second rule, stopping a request once the same 3,072 tokens had appeared eight times, was tried and dropped: it cut off two of this
repository's own `manifests/suites/*/suite.json`, which hold one long and nearly equal record per node.
