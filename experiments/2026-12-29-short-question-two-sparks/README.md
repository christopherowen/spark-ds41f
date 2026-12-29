# Two Sparks: the first token of a short question after a long answer

- **Date:** 2026-12-29
- **Status:** cause found in recorded boots and in a replay; the repair is only simulated. No engine code on this branch yet
- **Base commit:** `09ae09fccde` (`exp/2026-12-29-proven-next`)
- **Boots looked at:** `base` (`5a3b86bea1e`) and `proven` (`537981faad1`), two each, of `2026-12-29-two-spark-window` (`exp/2026-12-29-two-spark-test-build`)

## Question

With the proven changes, two Sparks answer faster, but one short question gets its first token later: 0.262 instead of 0.250 s in prose, 0.260 instead of 0.244 s in code, and 8 to 11% more experts are read before it.
Which change does that, and can it be undone without losing the faster answers?

## Cause: the kept experts of rejected drafts (`9e6aa4fc667`)

It is not the order in which a prompt evicts (`exp/2026-12-28-prompt-victims`). The questions have 18 to 26 tokens, and with `prefill_protect_rows` 64 that order acts only above 64 rows. The boots show the same:

- Questions half a second after an answer of 256 tokens start later.
- Four short questions after a pause of 2 s are level, 0.334 against 0.337 to 0.343 s.
- Most of the 19 short chats after longer prompts start sooner, after 100,000 tokens 0.234 instead of 0.266 s.

The replay (a simulation: the routes of two recorded boots of one Spark, with 10,240 slots and a prompt of 110,000 rows first) takes the two changes apart. Missing experts, mean of eight questions:

| rejected drafts' experts | order of a prompt's victims | first step | each later step |
| --- | --- | --- | --- |
| given up again | old or new | 208 to 210 | 12.1 to 12.3 |
| kept | old or new | 217 to 218 | 11.3 to 11.5 |

So +4 to 5% in the first step, where the boots have +8 to 11%: the sign fits, the size is too small. While an answer runs, the kept experts push out some that nearly every prompt needs first.

## Repair, simulated

An expert that prompts use often gets a bonus when a victim is chosen in decode. `short3.py` tries a floor (at least c uses for the experts that a share t of the recent prompt steps used), `short6.py` a bonus that grows with the chance that a short prompt uses
the expert, by its rate in the rows of recent prompts, and a long count over all steps. `short7.py` compares them with more reads while the engine is idle. Results follow when all replays are through.

## Cluster shapes

Two Sparks without `pair_eviction`. With pair counts the first step is worse and the later steps are much better (`runs/short3-rec-base.txt`, "pairs"); a bonus by share costs those later steps up to 80% in single groups there, because a prompt of 1,500 rows uses nearly every expert.
Three and four Sparks hold all experts.

## Files

`replay/` needs the scripts of `2026-12-29-prompt-victims-last-step/replay` and the recordings kept on the storage machine in `~/spark-ds41f-recordings/2026-12-28-pair-counts-by-row`. `runs/` has the outputs.
