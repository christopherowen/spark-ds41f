# One rule for how many drafts a step keeps

**Status: written, not built, not run on a GPU.** Host tests pass.
Base commit: `3686ea401f3` (candidate-88; its image `spark-ds41f:exp-candidate-88-performance-r6` was built from the same `spark_ds41` tree, so it is the control everywhere).

## Why

A step decides twice how many drafts to verify. The host picks how many to admit from the last step's confidences. The device then cuts the ones whose survival is too low, using this step's. Five things were out of line:

1. The device cutoff `dead_rows_tau` (0.2 to 0.3 in the profiles) never applied. A formula written for one stream lowered it to 0.06 to 0.14 at every load, so busy steps verified drafts that did not pay.
2. `tp1` and `tp2-*` used a second rule, each step's own best ratio. Both rules did the same job.
3. The `pp2-*` shapes price a row at 0.25 of a step. `tp2-direct` had that price until it was retuned to 0.10.
4. `tp5` to `tp8` take their prices from `tp4-ring`.
5. Sampled requests still drafted at their full temperature. `lite` drafted at 1/0.8 of it, which flattens the drafts.

## Changes

| Commit | Change | Output |
|---|---|---|
| Write the draft budget's step cost once | The step cost is written in one function. Nothing else moves. | same |
| Cut every step's drafts where a row stops paying for itself | One cutoff on every shape: tokens per unit of step cost, times the price of one more row. One stream uses a running average of the rate that restarts with each request, several streams the step's own, up to 0.25. `dead_rows_tau` and `c1_dinkelbach` are accepted and ignored. | same |
| Drop the per-step ratio cut from the draft combine kernel | Removes the second rule from the kernel. **Not compiled yet.** | same |
| Draft sampled requests at half their temperature | The divisor of 2.0 that `2026-12-22-sharper-sampled-drafts` accepted, for every request that sets only a temperature. | same distribution |

"Same" holds because the target verifies every kept draft, and because every rank and pipeline stage cuts the same rows. The average restarts with each request for that reason: stages warm up differently. Stage 2 checks both. The last change is also planned for candidate-88's `r7`: keep one copy when merging.

The prices (points 3 and 4) are profile settings, so they are arms here and not commits.

## What to expect

In a comparison of the old and new code, the host admitted the same drafts on every `tp` shape and load. The device cutoff moved:

| `tp4-ring`, synthetic confidences | 1 stream | 2 | 4 | 8 | 16 and 32 |
|---|---:|---:|---:|---:|---:|
| Prose, before | 0.14 | 0.08 | 0.07 | 0.06 | 0.06 |
| Prose, after | 0.15 | 0.17 | 0.21 | 0.22 | 0.25 |
| Code, after | 0.27 | 0.25 | 0.25 | 0.25 | 0.25 |

- **One stream:** under 1%, mostly from the right price. `cutoff_model.py` gives -0.1 to +0.8% at today's price and +0.6 to +0.9% if a row really costs 0.16.
- **Several streams:** about 2% on agent sessions. `2026-12-04-concave-copy31-marginal-tau` measured a close relative of this rule on `1126`: sessions +4.4 and +4.8%, one-stream code +3.2%, four streams -1.3%, 32 streams +2.7%. Candidate-88 already has that experiment's other half, worth about 2.5% on sessions.
- **Sampled requests:** +0.6 to +1.6% decode, measured on `r6`.

### The price of a row is not settled

| Source | One stream, `tp4-ring` |
|---|---:|
| Configured | 0.0875 |
| Same text, two cutoffs, candidate-61 (`TODO.md`: 2.03 ms a row) | about 0.10 |
| Prose against code, `1209` and `1221` | 0.14 to 0.16 |

The second row is the better method but an old build. The third compares different texts. So the `price` arms are a measurement first: two arms that differ only in price keep different numbers of rows on the same text, and

    price = (difference in step_ms / difference in verified_per_draft) / (step_ms with no rows)

gives the real one.

## Testing strategy

Each stage must pass before the next. One variable an arm, two boots for every arm that could be kept, the control in the same session.

### 1. Without a GPU

```sh
python3 -m unittest discover -s tests
python3 experiments/2026-12-23-draft-controls/cutoff_model.py
```

On a build host, from the published commit (the lock already names the new package tree):

```sh
bin/spark --cluster-config experiments/2026-12-23-draft-controls/tp4-dev.json build prepare
bin/spark --cluster-config experiments/2026-12-23-draft-controls/tp4-dev.json build check
bin/spark --cluster-config experiments/2026-12-23-draft-controls/tp4-dev.json build image --apply
```

### 2. Correctness, on the built image

The release tests first (`docs/release-benchmark.md`). These cover the change, the last two with the kernels against their references: `test_adaptive_verification.py`, `test_lite.py`, `test_prepare_kernels.py`, `test_gpu_tilelang_inputs.py`, `test_rejection_sampler_dead_rows.py`. Then the gate:

```sh
bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls/gate-tp4.json --apply
```

Before the first `pp2-*` screen, the same gate there. Until now those shapes cut rows on the device only for `lite`, so this path is new for everyone else:

```sh
python3 scripts/lab.py run --keep-open experiments/2026-12-23-draft-controls/gate-pp2-tp2-ring.json
```

**Pass:** no test fails, and greedy output is identical alone and in a batch.
**Stop:** any difference. Drop the kernel commit first, then rerun. The other commits do not need it.

### 3. Speed on `tp4-ring`

```sh
bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls/screen-tp4.json --apply
```

Arms: `break-even`, `control`, `price`, and the two new ones again.

| Read | Resolves about | Decides |
|---|---:|---|
| 16-prompt sweep, paired | 0.5 to 0.9% | one stream |
| `decode` points at 2 to 32 streams | 2 to 2.5% | several streams |
| `verified_per_draft` | exact | whether the cutoff acted at all |

- **`verified_per_draft` must fall at 2 streams and up.** If not, the cutoff is not acting: stop and find out why.
- **Keep the rule** if no point is slower by more than its interval on both boots, and either the sweep or two of the several-stream points are faster on both. The code is also shorter, but that does not excuse a loss.
- **Watch four streams.** The earlier experiment read 1.3% lower there, inside the noise. A loss on both boots here is real: compare `verified_per_draft` and `accepted_per_draft` at that point before changing `BATCH_CUTOFF_CAP`.
- **Price:** work it out with the formula above. Within 20% of an arm's price, keep that arm. Otherwise set `adaptive_verification_single_req_row_cost_scale` to the measured price over 0.035 and run that arm once more.

Then the agent replay, where the gain should be largest, and the suites against `1221`:

```sh
bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls/agentx-tp4.json --apply
bin/spark candidate queue tp4-ring experiments/2026-12-23-draft-controls/suites-tp4.json --apply
```

The `sampled` suite confirms the drafting temperature: accepted drafts a step should rise about 4% over `1221`, with decode no slower.

### 4. The other shapes

The queue serves `tp4-ring` only. Run these on dgx1 with `python3 scripts/lab.py run --keep-open <spec>`, in a window whose cabling fits the shape.

| Spec | Question | Keep |
|---|---|---|
| `screen-tp3-triangle.json` | Same rule, and a one-stream price of 0.152 against 0.076 | as on `tp4-ring` |
| `screen-tp2-direct.json` | The averaged rule against the ratio rule, and always five drafts against five or seven | the faster at one stream |
| `screen-tp1.json` | The same. This shape measures its price while serving. | the faster at one stream |
| `screen-pp2-tp2-ring.json` | A price of 0.10 against 0.25, then copied drafts up to 23 rows | `price` if faster at one stream, `copy` only on top of it |
| `screen-tp8-switched.json` | A row price of 0.07 against 0.035 | as on `tp4-ring`. Needs a site with eight nodes. |

On `pp2-tp2-ring`, do not ship `break-even` without `price`. At the old price the new rule cuts one stream at 0.48 (prose) and 0.64 (code), which is too hard.

`tp5` to `tp7` and the other `pp2-*` shapes have no arms. Take their prices from the `tp8-switched` and `pp2-tp2-ring` results.

### 5. After the two-step sends

`2026-12-23-two-step-sliced-send` makes each row's all-reduce cheaper, so it lowers the price. If it lands, repeat only the `price` arms.

## Not covered

- **Fewer than five drafts.** The drafter always proposes at least five. Drafting three on weak text would save drafter time as well as rows. It needs new graphs, so it is a change of its own.
- **Five against seven on `tp4-ring`** is answered: five (`2026-12-22-five-or-seven-drafts`).

## When this is promoted

- Remove `dead_rows_tau` from the shapes in `config/cluster.json`. The recipe must keep accepting it and `c1_dinkelbach`, because profiles for earlier images send them.
- Correct the DSpark row in `scripts/render_docs.py`. It names the old cutoff and says adaptive verification is off on `tp2-*` and `tp1`.
