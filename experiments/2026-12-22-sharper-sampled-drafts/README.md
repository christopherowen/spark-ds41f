# Sample the drafts more sharply than the target

- Base commit: `1f6f773900f` (candidate-88, image `r6`).
- One variable: the temperature the drafter samples at, as a divisor of the request's own.
- Status: **not run.** The gains below are estimates from a synthetic model. No image build is needed.

## Why

At temperature above 0 the drafter and the target add the same keyed noise to their scores, and a
draft is kept when both pick the same token. The output is the target's own draw whatever the
drafter does, so the drafter's temperature is free to choose. It is now the request's own.

The recorded `sampled` suites show no gain from shared noise over top-token drafts. Accepted
drafts a step, `1209` (top token) against `1221` (shared noise): 1.404 and 1.380 at one stream,
1.353 and 1.339 at eight, 1.384 and 1.364 at sixteen. The two releases also use different
checkpoints, so this is not a clean comparison.

Top-token drafts and full-temperature drafts are the two ends of one scale. If they are about
equal, a point between them should beat both. This is item 3 of the coupled-sampling entry in
`TODO.md`, which had no estimate and no run.

## Estimate

`agreement_model.py` searches synthetic distributions for ones that reproduce the drafter's
recorded accuracy, score gaps and miss ranks, then computes the agreement at each sharpening
exactly. A fit takes 5 to 7 s on a laptop. Change in tokens a step against today, five drafts:

| Fit (`SEED SHARED_OVER_TOP`) | Loss | 0.8 | 1.25 | 1.5 | 2.0 | 3.0 |
|---|---:|---:|---:|---:|---:|---:|
| `1 0.985` | 6.6 | -4.7% | +2.5% | +3.1% | +3.0% | +2.3% |
| `2 0.985` | 29.6 | -10.5% | +10.5% | +15.9% | +14.3% | +5.3% |
| `3 0.985` | 16.6 | -9.2% | +7.8% | +11.5% | +11.7% | +7.4% |

Longer fits with `SHARED_OVER_TOP` from 0.92 to 1.04 put 1.5 between +0.9% and +15.9%.
The sign and the best range (1.5 to 2) hold in every fit. The size does not: no fit matches the
records well, and the closest one gives the smallest gain of these three. Plan on a few percent.

Every fit also says that `lite`'s present default, `gcouple_scale: 0.8`, is the wrong way round.
It divides the draft temperature by 0.8, which flattens the drafts and costs 2 to 12% in the
model. That default has no isolated measurement on record. It only acts on `lite` requests that
ask for a temperature, since `lite` defaults to 0.

## Run

`lite` already carries the divisor, so its name can serve the stock model with only that changed.
`x125`, `x150` and `x200` turn off its other techniques (expert pruning, relaxed acceptance, the
dead-row threshold, low effort, the thinking budget and the greedy default). The server's own
parser reads the rendered settings that way.

`suite.json` is the `sampled` suite's traffic, sent to the stock name and to the lite name in the
same boot, so each boot is its own control:

```sh
bin/spark candidate queue experiments/2026-12-22-sharper-sampled-drafts/screen.json
```

Each arm has its own folder and lock because the lab refuses an arm whose server settings differ
from the profile beside its lock.

Compare accepted tokens a step first, then decode rate, at 1, 8 and 16 streams. First-token time
should not move.

- **Pass:** accepted tokens a step rise at all three loads, by more than the difference between
  the two `x150` boots, and decode does not fall at any load.
- **If 1.5 beats 2.0:** run `x125` before choosing.
- **Then:** apply the winner in `_update_coupled_temperature` (`spec_decode/dspark.py`) to every
  sampled request, not only `lite`, and set or remove `lite`'s own default to match. A `lite`
  divisor of 1.0 is skipped today, so that condition changes too.
- **If nothing passes:** set `lite`'s default to 1.0 unless an arm at 0.8 shows a gain.
