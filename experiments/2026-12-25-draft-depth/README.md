# Seven drafts where the text earns them, five everywhere else

**Status: written, not built.** Base commit: `9192e5d2e86` (candidate-90 `r10g`).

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
```

Each boot runs SparkModelBench Protocol 5's `decode` lane (code, prose, structured, five runs each, trial label `c90-ab`) and its concurrency lane, on the same nodes as the control.

## Pass

On two boots against `r10g`: structured faster, prose and code no slower, the same 15 answers, the same greedy text (thinking included) in a direct check, and no concurrency point slower. If a rule costs prose, it does not ship.
