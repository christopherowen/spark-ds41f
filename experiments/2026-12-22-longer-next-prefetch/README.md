# A longer prefetch window over the expert wait

**Status: not measured.** Base commit: `31c4a3e2690`, on candidate-88's r4 image.

**One variable:** `l2_prefetch.next_mb`, 12 MB to 15 MB or 18 MB, at `tp4-ring`.

## Why

While the ranks exchange the expert layer's result, the GPU loads the next layer's first weights into L2 (the NEXT window). The window stops at 12 MB, and the plan at `tp4-ring` is cut there, so the last of those weights are still read from memory when the next layer needs them.

The [window sweep on candidate-55](../2026-11-13-prefetch-window-sweep/README.md) read 15 MB as 0.26% faster on the ring and 0.49% faster on `tp4-switched`. That was one boot an arm and under its 0.42% rule, so 12 MB stayed. The kernels have changed since, and 18 MB was never tried. `tp3-triangle` already runs 15 MB.

## Change

Settings only. `next15/tp4.json` and `next18/tp4.json` extend candidate-88's test profile. Each sits beside its own copy of candidate-88's lock, because the lab refuses an arm that differs from its qualified profile.

## Risks

- **Small gain.** Expect a few tenths of a percent of a decode step, if any.
- A window that is too long evicts lines that have not been read yet. On `tp4-switched`, 15 MB was slower at 65 to 96 rows.
- The same setting also sizes the window ahead of an Engram layer.
- If the whole plan is under 18 MB, that arm loads less than its limit. The boot log's `[l2_prefetch] layer` lines give the bytes.

## To run

`sweep.json` boots each setting twice (control, 15, 18, 18, 15, control) and runs the screen's model and engine-grid steps. It needs no build.

**Pass:** the grid's geometric mean is at least 0.30% faster than the two control boots, both boots of the arm beat both controls, and no band of row counts is slower than both controls. Take the better of 15 and 18. A winner still needs the full `screen` suite before it goes into a candidate. Otherwise 12 MB stays.
