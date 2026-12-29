# Two Sparks: the first token of a short question after a long answer

- **Date:** 2026-12-29
- **Status:** cause found in recorded boots and in a replay; the repair is only simulated and leads to `2026-12-29-idle-reads-for-short-questions`. No engine code here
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

An expert that prompts use often gets a bonus when a victim is chosen in decode, or an idle engine reads such experts back. All of this is a replay of two recorded boots of one Spark.
Missing experts of the first step / of each later one, with 10,240 slots and pair counts, recording 1 in its recorded order (`runs/short8-rec-base.txt`, `runs/short9-rec-base.txt`):

| | one request | four | eight | four copies | all misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| nothing | 234 / 9.9 | 734 / 19.2 | 897 / 34.6 | 1,655 / 38.0 | |
| bonus by the chance that a prompt of 20 rows uses it, after the pair weight | -38 / +18% | -39 / +19% | -83 / +9% | +4 / +8% | +5.7% |
| bonus by share and by how soon the next prompt comes, 0.1 | -29 / +10.6% | -24 / +5.4% | -57 / +1.6% | -4 / -0.5% | -0.6% |
| the same, 0.03 | -26 / +8.0% | -19 / +2.9% | -43 / +0.9% | -2 / -0.3% | -0.7% |
| a bonus before the pair weight | 0 to -2% | | | | 0 to +0.4% |
| today's idle reads before every group | -15 / +1.0% | 0 / 0% | -3 / 0% | -6 / -1% | -1.2% |
| idle reads by that chance, from 0.3 | -22 / +1.4% | -14 / -0.8% | -25 / 0% | +7 / 0% | -0.7% |
| **idle reads by the mean of chance and share, from 0.3** | **-29 / +1.6%** | **-20 / -0.8%** | **-25 / 0%** | **-3 / 0%** | **-2.3%** |

- **A bonus costs the answer.** For one request it is paid back only by answers of fewer than about 50 to 80 steps. For eight at once it costs much less, 1 to 2% for half of the first step; a hold for that case is being worked on
  elsewhere (`exp/2026-12-29-know-the-next-step`).
- **Reads in an idle time cost the answer next to nothing,** and the drive has nothing else to do then. So that is what gets built: `../2026-12-29-idle-reads-for-short-questions`, with the values from `short10.py`.
- **"Nothing" is not quite today's state on two Sparks:** in `short8` and `short9` it has idle reads before the groups of four, as one Spark does. Two Sparks have none. `short10.py` puts that right.

## Cluster shapes

Two Sparks without `pair_eviction`. With pair counts the first step is worse and the later steps are much better (`runs/short3-rec-base.txt`, "pairs"); a bonus by share costs those later steps up to 80% in single groups there, because a prompt of 1,500 rows uses nearly every expert.
Three and four Sparks hold all experts.

## Files

`replay/` needs the scripts of `2026-12-29-prompt-victims-last-step/replay` and the recordings kept on the storage machine in `~/spark-ds41f-recordings/2026-12-28-pair-counts-by-row`. `runs/` has the outputs. `short6.py` with recording 2 was stopped before its first line and has no output.
