# Draft seven without changing the first five

**Status: not compiled, not measured on a GPU.** Base commit: the one before it on this branch (`exp/2026-12-22-lossless-levers`).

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
