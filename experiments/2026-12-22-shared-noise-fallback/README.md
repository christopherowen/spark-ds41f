# Verify shared-noise drafts correctly in the full-vocabulary fallback

- Base commit: `1f6f773900f` (candidate-88).
- One variable: the accept rule of `RejectionSampler._verify` when the drafter shares its noise.
- Status: **not run on a GPU.** The cluster was held by another window. Host evidence only.

## The defect

Since `1221` the drafter picks each draft as `argmax(log q / T + g)`, with the noise `g`
the verifier uses for the same seed and position. The shard verifiers know this and commit
the target's own `argmax(log p / T + g)`. The full-vocabulary fallback does not. It accepts
a draft with probability `p(draft)` and otherwise redraws with the same `g`
(`tilelang_rejection.py`, `resample_kernel`). That redraw is not independent of the draft it
replaces, so the committed token is off the target's distribution.

A step reaches the fallback when any request in it:

- has an active grammar (JSON mode, `strict` tools, required or named tool calls), or
- sets `top_p`, `top_k`, `min_p`, a penalty, a logit bias or a thinking budget while another
  request does not (sink rejection is on in the recipe, which turns the split path off), or
- asks for logprobs, on the step where it joins others that already have drafts.

Requests at temperature 0 are not affected. Neither are steps where every request only sets a
temperature.

## Size

`python3 -I noise_reuse.py` (standard library, 200,000 draws a rule):

| Drafter against target | Committed token, total variation from the target |
|---|---:|
| The same distribution | 0.001 (noise floor) |
| Flatter | 0.038 |
| Prefers another token | 0.036 |
| Its top token is banned by the grammar | 0.043 |
| The GPU test's pair | 0.066 |

The skew runs towards tokens the drafter underrates or overrates, not towards wrong syntax: a
grammar still masks what it bans. With equal distributions there is no skew, so a test that
uses one distribution for both cannot see this.

The old rule also accepts less. A noisy draft is accepted with probability `sum(q * p)`,
below the drafter's top token. Synthetic distributions fitted to the recorded drafter
statistics put that at 9 to 11% fewer tokens a step on affected steps. That is an estimate.

## The change

When the drafter shares its noise, the fallback runs the shard verifier over the gathered
vocabulary as one shard of one rank. A draft is accepted exactly when it is the target's own
draw. For a request that drafted its top token this accepts with the same probability as
before. Sink alternates keep a draft that lost, as the shard path does. Drafters without
shared noise, draft logits, watermarks, FP64 draws and synthetic rates keep the old rule.

Fixed-seed sampled outputs change on affected steps.

## Checks to run

1. `pytest packages/spark_ds41/tests/v1/spec_decode/test_shared_noise_fallback.py`. On the
   base, the two GPU tests of the shared-noise rule fail. Also run
   `test_rejection_sampler_dead_rows.py`, `test_tilelang_rejection.py`,
   `worker/test_gpu_sampler_extensions.py` and `worker/test_gpu_sink.py`.
2. One boot with a JSON-schema request at temperature 1 beside plain requests: no kernel is
   compiled after warm-up, and no engine error.
3. The `sampled` suite with a permissive `response_format`, base against this commit. Compare
   accepted tokens a step, decode rate and first-token time separately.

Pass: the tests pass, nothing compiles late, and accepted tokens a step do not fall. This is a
correctness fix, so it does not need a speed gain.
