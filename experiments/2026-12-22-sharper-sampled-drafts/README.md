# Sample the drafts more sharply than the target

- Base commit: `aec4f0959b1` (candidate-88, image `spark-ds41f:exp-candidate-88-performance-r6`).
- One variable: the temperature the drafter samples at, as a divisor of the request's own (`1.0` control vs `1.5` and `2.0` within the same boot, with every other `lite` technique disabled).
- Status: **passed and accepted (`divisor = 2.0`, queued for image `r7`).**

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

## Measured results (`sharper-sampled-drafts-r1`, `tp4-ring`, `r6`)

Command (`2026-12-22T23:03:46Z..2026-12-23T01:32:18Z`, deployment commit `aec4f0959b1`, image `spark-ds41f:exp-candidate-88-performance-r6`, suite `sharper-sampled-drafts` `1734b7b428e6`):

```sh
python3 scripts/lab.py run --keep-open experiments/2026-12-22-sharper-sampled-drafts/screen.json
```

3-boot ABA (`sharp-150` → `sharp-200` → `sharp-150-again`). Every boot ran `c16` (`30 s` warm-up + `180 s` in 10 windows), `c8` (`30 s` warm-up + `180 s` in 10 windows), and `c1` (`60 s` warm-up + `300 s` in 10 windows) against both the stock model (`*-control`, divisor `1.0`) and the sharpened arm (`*-sharp`, divisor `1.5` or `2.0`), cooling every node below `49 C` before each step (`0` failed requests, `MemAvailable 117.1..118.0 GiB` pre-start across `dgx1..dgx4`, steady memguards active on all nodes).

### Within-boot comparisons (`control` → `sharp`)

| Boot (divisor) | Load | Control `accepted/draft` | Sharp `accepted/draft` | `accepted/draft` Δ | Control `tokens/step` | Sharp `tokens/step` | Control `output tok/s` | Sharp `output tok/s` | `output tok/s` Δ (`±95%`) | Paired `decode tok/s` Δ (`±95%`) | Control `TTFT p50` | Sharp `TTFT p50` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sharp-150` (`1.5`) | `c16` | `1.368` | `1.420` | `+0.052` (`+3.79%`) | `34.529` | `35.226` | `280.35` | `284.37` | `+1.43% ± 1.32%` (`better`) | `+1.03% ± 0.55%` (`better`) | `0.395 s` | `0.395 s` |
| `sharp-200` (`2.0`) | `c16` | `1.369` | `1.429` | `+0.060` (`+4.38%`) | `34.530` | `35.373` | `280.94` | `285.09` | `+1.48% ± 1.62%` | `+1.09% ± 0.69%` (`better`) | `0.396 s` | `0.397 s` |
| `sharp-150-again` (`1.5`) | `c16` | `1.368` | `1.421` | `+0.053` (`+3.85%`) | `34.528` | `35.280` | `279.96` | `283.37` | `+1.22% ± 1.39%` | `+0.75% ± 0.43%` (`better`) | `0.397 s` | `0.399 s` |
| `sharp-150` (`1.5`) | `c8` | `1.355` | `1.407` | `+0.052` (`+3.82%`) | `17.435` | `17.866` | `212.88` | `215.16` | `+1.07% ± 1.43%` | `+0.60% ± 0.64%` (`better`) | `0.277 s` | `0.276 s` |
| `sharp-200` (`2.0`) | `c8` | `1.358` | `1.413` | `+0.055` (`+4.04%`) | `17.529` | `17.857` | `214.14` | `216.45` | `+1.08% ± 1.34%` | `+0.58% ± 0.97%` | `0.275 s` | `0.275 s` |
| `sharp-150-again` (`1.5`) | `c8` | `1.344` | `1.410` | `+0.066` (`+4.87%`) | `17.408` | `17.880` | `211.26` | `214.24` | `+1.41% ± 1.40%` (`better`) | `+1.08% ± 0.93%` (`better`) | `0.274 s` | `0.275 s` |
| `sharp-150` (`1.5`) | `c1` | `1.379` | `1.437` | `+0.058` (`+4.15%`) | `2.314` | `2.382` | `86.51` | `87.89` | `+1.60% ± 3.57%` | `+1.66% ± 0.57%` (`better`) | `0.109 s` | `0.108 s` |
| `sharp-200` (`2.0`) | `c1` | `1.380` | `1.442` | `+0.062` (`+4.50%`) | `2.313` | `2.378` | `86.40` | `87.82` | `+1.64% ± 3.70%` | `+1.59% ± 0.77%` (`better`) | `0.108 s` | `0.109 s` |
| `sharp-150-again` (`1.5`) | `c1` | `1.381` | `1.438` | `+0.057` (`+4.13%`) | `2.318` | `2.385` | `85.46` | `87.05` | `+1.86% ± 3.40%` | `+2.12% ± 0.90%` (`better`) | `0.109 s` | `0.109 s` |

### Repeatability & cross-boot check (`sharp-150` vs `sharp-150-again` vs `sharp-200`)

- Between the two `1.5` boots (`sharp-150` → `sharp-150-again`), `accepted/draft` moved by only `0.001` at `c16` (`1.420` vs `1.421`), `0.003` at `c8` (`1.407` vs `1.410`), and `0.001` at `c1` (`1.437` vs `1.438`). Both `1.5` and `2.0` raised `accepted/draft` by `+0.052..+0.066` (`17×..62×` the repeat spread) and increased `output tok/s` and paired `decode tok/s` at every load without moving `TTFT p50`.
- Across boots (`sharp-200` vs `sharp-150` / `sharp-150-again`), `2.0` achieved the highest `accepted/draft` at all three loads (`1.429` at `c16`, `1.413` at `c8`, `1.442` at `c1`) and the highest `output tok/s` at `c16` (`285.09 tok/s`) and `c8` (`216.45 tok/s`) while matching `c1` (`87.82` vs `87.89 / 87.05`, mean `87.47 tok/s`). Because `1.5` did not beat `2.0`, `x125` was not needed.

### Conclusion

**Keep `divisor = 2.0` (`draft_temperature = temperature / 2.0`).** Wire `2.0` as the default coupled-sampling draft temperature divisor for all pure-temperature sampled requests in `DSparkSpeculator._update_coupled_temperature` (and align `lite`'s default `gcouple_scale` from `0.8` to `2.0`, allowing `gcouple_scale: 1.0` or `false` to opt out) in the `r7` consolidation build.
