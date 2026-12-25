# Where a long prompt pauses, and seven drafts on repetitive text

**Status: measured on `tp4-switched` (sp5 to sp8), one boot each.** Base commit: `d8a186a3d59` (candidate-90 `r10g`, image `spark-ds41f:exp-candidate-90-r10g`). Settings only: no build.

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

2026-12-25, sp5 to sp8 (4 KiB-page kernel `7.0.0-1027-nvidia`, switched), one boot each. The nodes were at commit `e2175541a89`. `r10g` is the control: same nodes, same night, its own boot.

### Pauses

`prefill_stall` lane, each of its two rounds shown. The last two columns come from a separate probe without the lane's short prompts: 16 streams beside one 131K-class prompt.

| Profile | Stall p99 (rounds) | Longest stall (rounds) | Short prompt TTFT p50 | Long prompt TTFT | Probe gap p50 / p99 / max |
|---|---|---|---|---|---|
| `r10g` | 0.410 s (0.416, 0.403) | 0.993, 0.407 s | 0.579 s | 22.2 s | 0.246 / 0.295 / 0.296 s |
| `even-pieces` | 0.615 s (0.925, 0.304) | 0.927, 0.425 s | 0.569 s | 22.1 s | 0.247 / 0.331 / 0.334 s |
| `two-layer-pieces` | 0.356 s (0.353, 0.359) | 0.946, 0.383 s | 0.515 s | 27.6 s | 0.201 / 0.252 / 0.257 s |

- `even-pieces` does not help. The probe's longest gap grew from 0.296 to 0.334 s, and the lane's two rounds disagree too much (0.925 and 0.304 s) to read a gain from the second one.
- `two-layer-pieces` cuts the lane's p99 by 13% and the usual gap by 18%, and makes the long prompt 24% slower. The p99 is still above 0.25 s.
- Without the short prompts, the gaps stay close to 0.25 s even at `r10g`. The lane's higher p99 therefore comes from steps that also admit a short prompt. Moving the pauses does not address that.

### Seven drafts

`decode` lane, five runs each, one stream, pooled over the five runs. All 15 outputs are the same text as at `r10g`.

| Text | `r10g` (5 drafts) | 7 drafts | Change | Tokens a step | Time a step |
|---|---|---|---|---|---|
| Code | 128.0 tok/s | 130.1 tok/s | +1.6% | 3.87 to 4.08 | 30.24 to 31.34 ms |
| Prose | 82.9 tok/s | 81.5 tok/s | -1.7% | 2.23 to 2.23 | 26.89 to 27.36 ms |
| Structured | 166.7 tok/s | 179.7 tok/s | +7.8% | 5.45 to 6.38 | 32.63 to 35.43 ms |

The structured gain is new: `2026-12-22-five-or-seven-drafts` did not measure it. Code and prose agree with that experiment.

## Conclusion

- Keep the current pauses. `even-pieces` gains nothing, and `two-layer-pieces` trades 24% of the long prompt's speed for a 13% lower p99.
- A fixed seven drafts is not a pure win, because prose loses 1.7% and the seats fall from 64 to 32. The gain is on repetitive text, where nearly every draft is accepted. The next step is to go to seven sooner on such text and stay at five on prose, which the engine's existing switch between five and seven can do.
- None of these has had its repeat boot, and none was measured on the ring.
