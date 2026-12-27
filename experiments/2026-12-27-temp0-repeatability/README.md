# Repeatability at temperature 0 on one and two Sparks

Base: candidate 91 r2 (`89b80720d91`). Nodes: sp3 (rank 0) and sp4 (rank 1).

## Questions

1. Does candidate 91 still give different answers to one prompt at temperature 0 on `tp1` and `tp2-switched`?
2. Does the change in pull request 1506 cure it?
3. What does the change cost in speed?

## Hypothesis under test

The pull request says a request can be scheduled with `non_draft = 0` and `bonus = 1`. `adaptive_offsets` then gives it
one more logits row than its query range holds, `combine_sampled_and_draft_tokens` puts the first row into the
request before it, and the commit reads the wrong row. The change counts at most `non_draft` bonus rows.

## Intended delta

One variable: `adaptive_offsets_kernel` in `packages/spark_ds41/spark_ds41/sampling/tilelang_inputs.py`
(`pr1506.patch`, the contributor's five lines unchanged).

## Arms

Image `spark-ds41f:exp-vllm-0-36-0-r6` with this branch's `packages/spark_ds41/spark_ds41` mounted over the image's.
That image has candidate 91 r2's vLLM tree and patches, so the pair is r2's serving code. `setup.sh COMMIT` writes one
package per arm on each node:

| Arm | Package |
| --- | --- |
| `base` | the branch |
| `fix` | `base` and `pr1506.patch` |
| `trace` | `base` and `trace.patch` |
| `fixtrace` | `fix` and `trace.patch` |

`trace.patch` changes no arithmetic. While `/trace/on` exists it writes each step's layout to a file: scheduled
tokens, draft counts, logits offsets, query starts, positions, row token ids, each row's two best tokens and the commit.

## Workloads

`run.sh TAG` sends one boot's requests, always in the same order: `repeat.py` on the fresh engine, `check.py` of
`2026-12-24-saved-prompt-end` (24 lengths), `repeat.py` again, `check.py` again.

`repeat.py` sends the prompts of lengths 64, 67, 257 and 387, a prose prompt and a code prompt, six times each. It also
sends every distinct answer back as a prompt and compares each token with the prefill's best token there. That finds an
answer that is wrong the same way every time.

## Gates

- Count wrong answers, not only pass or fail.
- At least two boots with the change and two without it on each shape.
- An engine error, a failed request or less than 3 GiB of free memory stops the arm.
