# Seven drafts where the text earns them, five everywhere else

**Status: measured on `tp4-switched`, passed.** Two boots with the rule of two full steps, against two of `r10g`: structured text +8.5%, code +3.1%, prose level, every text the same. Base commit: `9192e5d2e86` (candidate-90 `r10g`). Image: `spark-ds41f:exp-draft-depth-r2`, built from `e373da15592`.

`2026-12-25-pause-and-draft-arms` ran one stream with `drafts: 7` against `r10g`. All 15 answers were the same text, of the same number of tokens:

| Text | Speed | Tokens a step | Time a step |
|---|---|---|---|
| Code | +1.6% | 3.87 to 4.08 | 30.24 to 31.34 ms |
| Prose | -1.7% | 2.23 to 2.23 | 26.89 to 27.36 ms |
| Structured | +7.8% | 5.45 to 6.38 | 32.63 to 35.43 ms |

Prose gained no tokens and its steps got 0.47 ms slower. The goal here is the structured gain with prose and code no slower, and with the 64 seats that `drafts: 7` had to halve.

## Why prose paid

With `drafts: 7`, a step that drafted five was not the step a five-draft configuration runs. From the code (not timed one by one), each step also:

- broadcast every request's accepted drafts between the ranks, so that all of them picked the same depth;
- copied those counts to the host on a side stream, and acted on them two steps later;
- scheduled eight rows a stream, then dropped two of them on the GPU.

The seats halved because every size followed eight rows a stream: 64 seats need 512 rows, and a decode all-reduce holds 409.

## Change

One variable: who picks the drafter's depth. The scheduler does now (`scheduler/draft_depth.py`). It already has each request's accepted drafts, and every rank reads its choice from the step it is handed.

- **Rule, unchanged:** seven drafts once a request has accepted its whole five-token block two steps in a row, in batches of at most four requests. A miss returns it to five.
- **A five-draft step is the five-draft step:** six rows scheduled, no broadcast, no host copy. All of the old switch in `spec_decode/dspark.py` is gone.
- **Sizes follow the largest batch that can occur:** every seat at five drafts, or four at seven. 64 seats keep `r10g`'s 384 rows, graphs and step budget.
- When a batch grows past four requests, those that held seven drafts verify the first five.

`usual_drafts: 5` in the profile tells the host to size by the same rule. A profile without it resolves as before, so released configurations do not change.

Quality: lossless. The depth changes how many greedy drafts are checked, not which token the target picks.

`tp1` and `tp2-*` already ship `drafts: 7`. They get the change when a profile for them names this image and sets `usual_drafts`; they are not measured here.

## Arms

| Profile | One variable |
|---|---|
| `experiments/2026-12-24-candidate-90/tp4-switched-dev.json` | The control, `r10g` |
| `tp4-switched-dev.json` | The scheduler picks the depth |
| `one-full-step/tp4-switched-dev.json` | The same image, seven drafts after one full step instead of two |

## Run

On a node, from the pushed commit:

```sh
bin/spark --cluster-config experiments/2026-12-25-draft-depth/tp4-switched-dev.json build prepare --lock
bin/spark --cluster-config experiments/2026-12-25-draft-depth/tp4-switched-dev.json build image --apply
bin/spark --cluster-config <profile> cluster start --replace --empty-kv-cache --apply
python3 experiments/2026-12-25-draft-depth/text.py text.json
python3 experiments/2026-12-25-draft-depth/streams.py streams.json
python3 experiments/2026-12-25-draft-depth/compare_streams.py r10g.json two=streams.json
```

Each boot runs SparkModelBench Protocol 5's `decode` lane (code, prose, structured, five runs each, trial label `c90-ab`) and its concurrency lane, on the same nodes as the control.

## Pass

On two boots against `r10g`: structured faster, prose and code no slower, the same 15 answers, the same greedy text (thinking included) in a direct check, and no concurrency point slower. If a rule costs prose, it does not ship.

## Results

`tp4-switched-dev` on sp5-sp8, 25 December 2026, one boot after another from an empty store: two steps, one step, `r10g`, two steps, one step; then `r10g` and two steps again for `streams.py`. The first `r10g` column is the recorded run of the same night on the same nodes. Every run is in `runs/results.json`.

### One stream

Tokens a second, five runs pooled:

| Text | `r10g` | `r10g` | Two steps | Two steps | One step | One step |
|---|---:|---:|---:|---:|---:|---:|
| Code | 127.99 | 127.58 | 131.94 | 131.66 | 132.20 | 131.82 |
| Prose | 82.99 | 82.84 | 82.80 | 82.70 | 82.81 | 82.53 |
| Structured | 166.97 | 167.70 | 181.69 | 181.60 | 182.95 | 182.68 |

| Text | Two steps | One step | `r10g`, second boot against its first |
|---|---:|---:|---:|
| Code | +3.1% | +3.3% | -0.3% |
| Prose | -0.2% | -0.3% | -0.2% |
| Structured | +8.5% | +9.2% | +0.4% |

Prose accepts the same 2.23 tokens a step, and a step takes 26.97 and 27.00 ms against 26.89 and 26.96. Fixed seven drafts took 27.36 ms and lost 1.7%.

### Two and four streams

The concurrency lane has three batches at each stream count, and a second boot of one build repeats the first one's steps exactly, so it cannot separate builds that differ by 2%. At 4 streams it read 207.1 tok/s on both boots of the two-step rule against 210.4 and 211.8. `streams.py` runs 52 batches of different prompts instead. Change of the total rate against `r10g`, mean over batches with its 95% interval:

| Streams | Text | Two steps | One step |
|---|---|---:|---:|
| 4 | all 28 batches | -0.0% ±0.5 | -0.4% ±0.6 |
| 4 | mixed | -0.0% ±0.7 | -1.2% ±1.1 |
| 2 | all 24 batches | +0.1% ±0.7 | +0.3% ±0.9 |
| 2 | mixed | -0.7% ±1.0 | -1.6% ±1.3 |

Each build ran this once. A batch mixes one structured, one code and two prose requests at 4 streams, and one structured and one prose at 2.

### Concurrency lane

Total tok/s:

| Streams | `r10g` | `r10g` | Two steps | Two steps | One step | One step |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 98.8 | 99.8 | 98.9 | 97.2 | 98.1 | 98.0 |
| 2 | 136.4 | 134.3 | 135.7 | 134.3 | 136.7 | 136.8 |
| 4 | 210.4 | 211.8 | 207.1 | 207.1 | 211.3 | 210.6 |
| 8 | 302.0 | 298.3 | 297.5 | 298.7 | 301.4 | 302.2 |
| 16 | 420.7 | 414.1 | 421.9 | 422.0 | 415.7 | 414.5 |
| 32 | 585.2 | 578.2 | 582.2 | 581.9 | 582.6 | 580.2 |
| 64 | 774.4 | 770.0 | 770.9 | 773.1 | 778.0 | 782.5 |

### Text, memory and tests

- **Text:** all 15 `decode` answers, the 8 answers of `text.py` (thinking included) and the 160 of `streams.py` are the same as `r10g`'s on every boot.
- **Memory:** `MemAvailable` on the head was 10 to 11 GiB after start, as with `r10g`. The four ranks had 10.6, 12.2, 11.6 and 12.2 GiB after the last run. Graph capture took 3.51 GiB on the first boot, against 4.06 GiB for `r10g`.
- **Tests:** 69 package test files that touch drafting, the scheduler or the runner: 5,532 passed. The first image (`r1`) failed six. Three tests had stand-ins without the new `uniform_decode_rows`. Two caught nine extra graph sizes at 64 seats, and one a limit two rows too high without copied drafts. `r1` was not measured. `r2` captures exactly `r10g`'s sizes at 16, 32 and 64 seats.

## Conclusion

Take the two-step rule. It keeps the structured and code gains of seven drafts and gives back what they cost prose, without a loss at 2 to 64 streams. The one-step rule gains 0.7% more on structured text and loses 1.2 to 1.6% on mixed streams, so it is not taken.

Prose does not get faster from this. It is level.

### Taking it into a candidate

- The code is the package change, `vllm/0060` and the host sizing in `scripts/recipe.py` and `scripts/kv_capacity.py`, with their tests. Leave `one-full-step/` and the locks here behind.
- Set `drafts: 7` and `usual_drafts: 5` on the shapes that take it. Only `tp4-switched` has run.
- The old depth switch is gone from the engine. `tp1` and `tp2-*` ship `drafts: 7`, so they need `usual_drafts: 5` in the same build, and a boot each.

## Not covered

- Shapes other than `tp4-switched`, and the ring cabling.
- Sampled requests (temperature above 0), long prompts beside streams, and a cold kernel cache.
- The determinism, batch-invariance and tools gates, which the candidate that takes this has to run.

## Follow-up in `candidate-90` (`r10j` / `r10k`)

CUPTI profiling of `concurrency/4` after `decode` in `candidate-90` (`r10h`) traced the `207.2` vs `210.4–212.1 tok/s` gap on 4-stream code batches to two causes: (1) at four concurrent streams (`MAX_LONG_REQUESTS = 4`), one stream accepting two full five-draft blocks pushed the whole batch into 28-row DSpark and 24–32-row target verification (`+63` extra draft rows for `+2` accepted tokens), and (2) selection-biased tail positions `5..6` tilted `OnlineAcceptanceEstimator`'s shared `slope` during `decode` and inflated `RequestCalibration`'s expected-draft sum on subsequent five-draft steps (`+17` extra decode steps across three `C4` rounds). Lowering `MAX_LONG_REQUESTS` (`LONG_DRAFT_STREAMS`) to `2` (so 7-draft bursts run only at 1–2 streams, within `<= 16` target rows), solving `OnlineAcceptanceEstimator`'s shared slope over the unselected trained block (`slope_steps = 5`), and masking `RequestCalibration.observe` to scheduled draft columns lifted post-`decode` `concurrency/4` to `209.78–209.83 tok/s` on sp1-4 (`210.02 tok/s` on sp5-8; `20,956.8 ms` vs `20,963.4 ms` total GPU kernel time) while preserving `+8.8%` structured and `+3.6%` code single-stream decode, `+0.3%` prose, and `+0.2%` to `+1.6%` across `C8` through `C64`.
