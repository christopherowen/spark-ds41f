# Draft seven without changing the first five

**Status: `tp4-ring` measured (`five-or-seven-drafts-r1`, dropped — keep `tp4-ring` at `drafts: 5`); `tp2-direct` (`screen-tp2.json`) queued for `TP2-direct` topology gate.** Base commit: `d98f6420397` (candidate-88, image `spark-ds41f:exp-candidate-88-performance-r6`).

**One variable per comparison:** the drafter's view of its own block on `tp2-direct`, and the number of drafts on `tp4-ring`.

## Why

A step can draft five tokens, or seven once a request has had all five accepted twice in a row. The drafter was trained on blocks of five, and every draft in a block sees all the others. So when the block grows to seven, the first five are proposed from a block the drafter never saw in training. A step that goes wide can lose some of the drafts it was about to get right.

`tp2-direct` and `tp1` ship this way. `tp4-ring` also ran five or seven until r13l went back to five. The repository holds no figures from that comparison, and the first five drafts were not protected then.

## Change

In a block longer than five, the first five drafts see only each other. The two extra ones see all seven. Nothing changes for shapes that draft five: they compile the same window kernel call as before.

The target model still checks every draft, so outputs cannot change. Only how many drafts are accepted can.

## Risks

- The wider view may help the first five in practice. Then acceptance falls on `tp2-direct`, and the mask goes.
- On `tp4-ring`, two more drafts a step cost two more rows to verify. They pay only if they are accepted, most likely on code at one to four streams.

## Checks

- `test_first_drafts_do_not_see_the_ones_past_the_trained_block` compares the window kernel with a reference. It needs a GPU and has not been run.
- The same row code, run in plain Python, equals that reference in 20 cases: blocks of 1 to 7, with and without the mask and a replay start.

## To run

1. `screen-tp2.json`: `tp2-direct` with the mask against the previous commit, both with five or seven drafts, on two boots.
2. `screen.json`: `tp4.json` with five or seven drafts against the previous commit's arm with five, on two boots.

Each boot decodes prose and code at 1, 2 and 4 streams, runs the sixteen-prompt acceptance sweep, and then twelve prompts one at a time. Read accepted drafts a step and decode tok/s, for prose and code separately. The output hashes must match the control's.

**Pass:** on `tp2-direct`, accepted drafts a step do not fall on either boot. On `tp4-ring`, code at one stream is faster by more than the spread and prose is not slower. If only the first passes, keep the mask and leave `tp4-ring` at five.

## Measured results on `tp4-ring` (`five-or-seven-drafts-r1`, `r6`)

Command (`2026-12-23T01:39:07Z..2026-12-23T01:56:52Z`, deployment commit `d98f6420397`, image `spark-ds41f:exp-candidate-88-performance-r6`):

```sh
python3 scripts/lab.py run --keep-open experiments/2026-12-22-five-or-seven-drafts/screen.json
```

3-boot ABA (`five-or-seven-drafts` [`drafts: 7`, `mnbt: 18688`] → `control` [`drafts: 5`, `mnbt: 18624`] → `five-or-seven-drafts-again` [`drafts: 7`, `mnbt: 18688`]):

| Metric | `five-or-seven-drafts` (`7`) | `control` (`5`) | `five-or-seven-drafts-again` (`7`) | `7 → 5` (`control` vs `7`) | Verdict |
|---|---:|---:|---:|---:|---|
| 16-prompt acceptance sweep `tok/s` (paired) | baseline | `+2.3% ± 0.9%` | `+0.5% ± 0.5%` | `5` drafts faster (`+2.3% ± 0.9%`) | `drafts: 5` wins |
| 16-prompt acceptance sweep `accepted` (paired) | baseline | `-0.3% ± 0.7%` | `+0.2% ± 0.3%` | `same` | `same` |
| 1 stream, 12 prompts in turn `tok/s` | `114.2` | `116.1` | `114.5` | `+1.6% ± 19.8%` | `same` |
| `prose-c1 tok/s` (`acceptance`) | `85.0` (`1.33`) | `87.5` (`1.33`) | `85.7` (`1.33`) | `5` drafts faster (`+2.9% ± 2.1%`) | `drafts: 5` wins |
| `prose-c2 tok/s` (`acceptance`) | `159.5` (`1.16`) | `162.5` (`1.15`) | `158.2` (`1.17`) | `+1.8% ± 2.5%` (`5` higher) | `same` |
| `prose-c4 tok/s` (`acceptance`) | `292.6` (`1.08`) | `297.7` (`1.04`) | `291.8` (`1.08`) | `+1.7% ± 2.0%` (`5` higher) | `same` |
| `code-c1 tok/s` (`acceptance`) | `136.9` (`3.87`) | `135.3` (`3.61`) | `137.6` (`3.87`) | `-1.1% ± 1.6%` (`7` `+1.1..+1.7%` within CI) | `same` |
| `code-c2 tok/s` (`acceptance`) | `248.0` (`3.38`) | `250.6` (`3.27`) | `246.7` (`3.38`) | `+1.0% ± 2.3%` (`5` higher) | `same` |
| `code-c4 tok/s` (`acceptance`) | `438.0` (`3.31`) | `442.6` (`3.23`) | `435.7` (`3.31`) | `+1.1% ± 1.8%` (`5` higher) | `same` |

**Conclusion for `tp4-ring`:** **Leave `tp4-ring` at `drafts: 5` (`max_num_batched_tokens: 18624`).** On four nodes, verifying two extra rows per wide step makes `prose-c1` `-2.9% ± 2.1%` slower (`87.5 → 85.0 / 85.7 tok/s`) and the 16-prompt paired acceptance sweep `-2.3% ± 0.9%` slower, while `code-c1` (`135.3 → 136.9 / 137.6 tok/s`) does not clear confidence intervals and `code-c2`/`code-c4` drift slightly lower (`250.6 → 248.0 / 246.7`, `442.6 → 438.0 / 435.7 tok/s`). The `tp2-direct` trained-block window mask check (`screen-tp2.json`) runs in the `TP2-direct` topology gate.
