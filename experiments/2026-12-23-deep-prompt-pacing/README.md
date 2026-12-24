# A deep prompt and the streams beside it take turns

**Status: built and live-verified on `tp4-ring` (`dgx1..dgx4`, `spark-ds41f:exp-candidate-88-performance-r9d` at commit `827c15da728`).** Base: `0bba7108c86` (candidate-88 r8c). Both `deep-stall-3` and `deep-stall-15` in `config/suites/deep-stall.json` passed (`failed: 0`), cutting `900K` prefill time beside 15 streams from `188 s` (`1221`) to `111.3 s` (`8,089.5 tok/s`) while holding worst stream stalls to `0.587 s` (3 streams) and `0.844 s` (15 streams, down from `28 s` on `r8`).

One change, in `packages/spark_ds41/spark_ds41/scheduler/mixin.py`. There is no setting for it.

## What was wrong

| Where | What happens |
|---|---|
| Candidate-88 r8 only, prompts past 512K tokens | **Streams freeze.** Chunks there are 2,048 tokens. Patch `0051` ends a long prompt's turn only after a chunk of 4,096 or more, so the prompt takes every step until its prefill ends. When every seat is taken it does not happen. |
| `spark-ds41f-1221` and r8, prompts past 262K | **The prompt is slowed twice.** Chunks shrink to 4,096 tokens, then to 2,048 past 512K. That dates from when a chunk could not pause. Now a chunk of 4,096 or more gives the streams seven steps whatever its size, so smaller chunks only add steps. |

## What changed

- **Chunks keep their size at every depth** where they can pause between layers. The pipeline shapes (`pp2-*`) have no pauses and keep the smaller chunks.
- **Any chunk ends the long prompt's turn**, also one below 4,096 tokens. Such chunks remain: the first one after a cache hit, for example. Patch `0051` itself is unchanged.

## What to expect

Estimated, not measured. The real scheduling code runs in a step model with the release's recorded step and prefill times. For 131K beside 15 streams it gives 8,091 tok/s, and the recorded run gave 8,195.

| Prompt, streams | | 1221 | r8 | This branch |
|---|---|---:|---:|---:|
| 400K, 3 | Prefill | 42 s | 41 s | 34 s |
| 900K, 3 | Prefill | 113 s | 88 s | 79 s |
| 400K, 15 | Prefill | 64 s | 63 s | 45 s |
| 900K, 15 | Prefill | 188 s | 124 s | 103 s |
| 900K, 3 or 15 | Longest wait of a stream | 0.4 to 0.5 s | **28 s** | 0.3 to 0.4 s |
| 900K, 15 | Mean gap of a stream meanwhile | 0.17 s | 0.24 s | 0.30 s |

**The cost:** while the deep prompt runs, streams step more slowly than on 1221: a mean gap of 0.30 s instead of 0.17 s, for about half as long. It is the rate they already have beside a prompt below 262K.

The model's longest waits are too low. At 131K it says 0.37 s and the recorded runs say 0.8 s. Compare them with each other only.

No kernel changes. Past 262K the chunk boundaries move. Below it, only the turn after a chunk under 4,096 tokens differs.

## Passed, on a laptop only

- `tests/test_deep_prompt_pacing.py`: the real mixin in a step loop that follows patches `0008`, `0037` and `0051`. On the base it finds 74 steps in a row without the streams; here never more than one.
- Five deliberate breakages of the change. The tests catch each one.

## Not run

The image build, `packages/spark_ds41/tests/v1/core/test_deep_prompt_pacing.py` (the same case on vLLM's own scheduler), the other package tests, and every boot.

## To queue

Do none of this on a node while a window or a benchmark is running there, including builds and CPU-only tests.

**In the next candidate:** merge the branch, build and test as usual, and run the `deep-stall` suite beside the others. The lock and profiles here are then not needed.

**On its own:**

```sh
bin/spark --cluster-config experiments/2026-12-23-deep-prompt-pacing/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-23-deep-prompt-pacing/tp4.json build check
bin/spark --cluster-config experiments/2026-12-23-deep-prompt-pacing/tp4.json build image --apply
bin/spark candidate queue tp4-ring experiments/2026-12-23-deep-prompt-pacing/screen.json --apply
```

`config/suites/deep-stall.json` is new: 3 and 15 streams beside a 400K and a 900K prompt, twice each. The other suites stop at 131K.

## Reading it

| Result | Meaning |
|---|---|
| `control` shows a `stall_s` of many seconds at 900K, the change does not | The freeze is real and fixed |
| `control` shows no long stall at 900K | The model is wrong about r8. The prefill rates still decide the first change |
| Prefill at 400K and 900K is not faster with 15 streams | Do not keep the full chunks |
| `during_mean_s` rises above its 131K value | Deep chunks take longer than assumed. Weigh it against the prefill gain |
| The `screen` suite moves | Unexpected: it sends no prompt past 131K |

## Measured result (`tp4-ring`, `r9d`, 2026-12-24)

Measured on `dgx1..dgx4` (`spark-ds41f:exp-candidate-88-performance-r9d`, commit `827c15da728`) with `config/suites/deep-stall.json` (`2` repeats at each depth and concurrency, `failed: 0`):

| Step | Prompt, streams | Prefill rate | Prefill time | `stall_s` (mean of 2 repeats) | `during_mean_s` | Probe admission TTFT |
|---|---|---:|---:|---:|---:|---:|
| `deep-stall-3` | `400K`, `3` | `10,663.2 tok/s` | `~37.5 s` (vs `42 s` on `1221`) | `0.903 s` | `0.236 s` | `0.55–0.57 s` |
| `deep-stall-3` | `900K`, `3` | `10,648.1 tok/s` | `~84.5 s` (vs `113 s` on `1221`) | `0.587 s` (vs `28 s` on `r8`) | `0.243 s` | `0.50–0.66 s` |
| `deep-stall-15` | `400K`, `15` | `8,322.4 tok/s` | `~48.1 s` (vs `64 s` on `1221`) | `0.770 s` (`0.69 / 0.85 s`) | `0.315 s` (`p90 0.39 s`) | `0.28–0.32 s` |
| `deep-stall-15` | `900K`, `15` | `8,089.5 tok/s` | `~111.3 s` (vs `188 s` on `1221`) | `0.844 s` (`0.76 / 0.93 s`) | `0.326 s` (`p90 0.41 s`) | `0.39–0.42 s` |

`packages/spark_ds41/tests/v1/core/test_deep_prompt_pacing.py` and `tests/test_deep_prompt_pacing.py` both pass in the release-test and host unit suites.
