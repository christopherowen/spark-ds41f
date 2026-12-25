# Where a long prompt pauses, and seven drafts on repetitive text

**Status: running on `tp4-switched` (sp5 to sp8).** Base commit: `d8a186a3d59` (candidate-90 `r10g`, image `spark-ds41f:exp-candidate-90-r10g`). Settings only: no build.

Three sizing checks, one boot each, against `r10g` on the same nodes on the same night. A change that looks worth keeping still needs its repeat boot.

| Profile | One variable | Question |
|---|---|---|
| `even-pieces.json` | Prefill pauses at layers 3, 6, 9, 12, 15, 18 instead of 2, 5, 8, 11, 14, 17 | Same number of pauses, but no piece of four layers (17 to 21). Does the longest gap in the streams drop for free? |
| `two-layer-pieces.json` | Pauses at 1, 3, 5, ... 19 | How short do the gaps get, and what does the long prompt lose? |
| `seven-drafts.json` | `drafts: 7` instead of 5 | One stream on code, prose and structured text. `2026-12-22-five-or-seven-drafts` measured code and prose only. It has 32 seats, because 64 with seven drafts pass the rows a step can hold; one stream does not see the seats. |

The setting's last pause, at 20, never acts on these chunks: a tail of one layer is joined to the piece before it (`scheduler/mixin.py`).

## Run

Each boot starts with an empty KV store:

```sh
bin/spark --cluster-config experiments/2026-12-25-pause-and-draft-arms/<profile>.json cluster start --replace --empty-kv-cache --apply
```

The pause profiles run SparkModelBench Protocol 5's `prefill_stall` lane (a 131K-class prompt beside 16 streams, twice, trial label `c90-ab`). `seven-drafts` runs its `decode` lane (code, prose, structured, five runs each).

## Results

Not in yet.
