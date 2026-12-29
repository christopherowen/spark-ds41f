# Handoff: evictions of a prompt, copied text, reads in a pause, longer copies

Written on 29 December 2026, 08:35 UTC, for somebody who knows none of it. Everything here concerns how the engine reads experts from the drive on **one Spark** (5,869 slots for 15,360 experts) and partly on **two** (10,240 slots). An expert is 17.85 MB,
about 1.4 ms of the drive. Three and four Sparks hold all experts; nothing here runs there. Nothing runs or waits any more, and nothing can start by itself.

## State

| change | branch, engine commit | state |
| --- | --- | --- |
| A prompt evicts by its own order | `exp/2026-12-28-prompt-victims` (b0873023a1f) | **proven** on dgx4 (four boots), part of candidate-91 |
| Copied text read ahead | `exp/2026-12-28-copied-text-ahead` | **proven** for code, in the base; prose level |
| **names**: read ahead only what pays | `exp/2026-12-29-copied-text-by-time` (this one), engine `1f291b6143a` | unit tests passed; **boots missing** |
| **rows**: 8 rows instead of 60 | `exp/2026-12-29-prompt-victims-last-step`, engine `78aa1eeda33` | replays only; **unit tests and boots missing** |
| Reads in a pause | `exp/2026-12-29-idle-reads-for-short-questions` (6f473169c6c) | list nearly chosen; newest code untested; **boots missing** |
| Longer copies | `exp/2026-12-29-longer-copies-on-round-seven` (0edf6178700) | scripts ready; **boots missing** |

Each change keeps its own branch, also after a merge. The base of all is `8705c124767` (`exp/2026-12-29-rounds-four-to-six`).

**Measured:**

- **Prompt order:** first token 16 to 17% sooner at 1,500 to 4,000 tokens, 13.4% at 12,000, 11.9% at 30,000. The first 60 tokens of the answer are 1.7 / 2.7 / 3.1% slower after 3,000 / 12,000 / 30,000, afterwards +2.9 / +0.6 / -0.6%. All groups 1,197 to
  1,119 s, 64 of 64 answers the same.
- **Copied text ahead:** about 4.6 ms less a copying step with code, nothing measurable with prose, 9 to 10 more reads a step (one boot each).
- **Unequal experts on two nodes are safe:** missing experts differed in 93 of 121 log lines of ten two-Spark boots, all 109 answers were equal.

**Only simulated:** names, -4.6 to -9.6 ms a copying step with code. rows, wins back most of the slower first 60 tokens. Reads in a pause, 21 to 36% fewer misses in the first step of a question.

## Next: names and rows on dgx4

About 1 h 45 min: unit tests 4 minutes, six boots of 15, the logger 4. One command, on dgx4, when nobody else has the node:

    ssh dgx4 'cd ~/projects/prompt-victims && git fetch -q origin exp/2026-12-29-copied-text-by-time && mkdir -p ~/prompt-victims \
      && git show FETCH_HEAD:experiments/2026-12-29-copied-text-by-time/start.sh > ~/prompt-victims/start.sh \
      && setsid -f bash ~/prompt-victims/start.sh > ~/prompt-victims/names.txt 2>&1 < /dev/null'

`start.sh` was written last and has only been checked for syntax; watch its first five minutes (`~/prompt-victims/names.txt`). By hand it is: a hold in `~/spark-hold.json` whose holder contains `prompt-victims` and begins with `one-spark tests:`, then

    cd ~/projects/prompt-victims && git checkout --detach origin/exp/2026-12-29-copied-text-by-time
    experiments/2026-12-29-proven-for-candidate-91/unit.sh ~/prompt-victims/tests-rows 78aa1eeda33 tests/kernels/moe/test_prompt_victims.py tests/kernels/moe/test_expert_pool_prefill_plan.py
    cp experiments/2026-12-29-copied-text-by-time/boots.sh ~/prompt-victims/names.sh     # never run it from the checkout
    NAMES=1f291b6143a setsid -f bash ~/prompt-victims/names.sh > ~/prompt-victims/names.txt 2>&1 < /dev/null

- **Order:** `base-1 names-1 rows-1 rows-2 names-2 base-2`. The base comes first again, because the nodes were to be restarted. The `base-1` of before (07:49 UTC, no errors) is in `runs/before-restart-1/client.json` and is not compared. `boots.sh` stops
  if a finished boot is from before a restart, if an answer differs, if the node is asked for, or if a container runs. Started again it goes on where it stopped.
- **Results:** `~/prompt-victims/names/<boot>/` on dgx4, the table in `names/compare.txt`: each arm's change of the mean, `*` where both its boots lie on one side of both of the base's. Again by hand: `python3 compare.py ~/prompt-victims/names base-1 names-1 ...`.
  Then copy `client.json`, `client.txt`, `summary.txt` and `compare.txt` into `runs/` here and into the record of `exp/2026-12-29-prompt-victims-last-step`.
- **Limits, written before any boot:**
  - Both: the same answers, byte for byte. Any difference: stop and find the cause.
  - **names** expects one request that copies code 0.5 to 2% faster, prose 0 to 2%, four copies and everything else level within 1%. It goes back if a group with one copying request is slower in both its boots than in both of the base.
  - **rows** expects the first token 1 to 3% sooner at 3,000 tokens and 2 to 4% at 12,000 and 30,000; the first 60 tokens after them 1 to 4% faster at 3,000 and 12,000; one copy up to 1% slower. It goes back if a copying group is more than 2% slower
    in both its boots than in both of the base.
- **The logger after base-2** starts by itself if `start.sh` put its two files into `~/prompt-victims/blocks/`. It asks whether the kernel's compaction, every 32 s, makes steps longer. Read `names/base-2/blocks/slow-steps.txt`: if only "during a run" is
  higher than "8 s", "16 s" and "24 s later", it does, and the last line has the share of time lost (0.8% at most is expected). The result belongs into the README of `exp/2026-12-29-contiguous-memory`. It does not run during a boot that is compared.

If both pass, their joined form still needs its own check: both act on copies. `names` changes `cache.py` and `test_copied_text.py`, as does `exp/2026-12-29-own-uses-on-pair-eviction`.

## Reads in a pause

- **Decided:** they begin when the last answer ends; 4 experts at a time; at most 64 a layer; never in place of an expert that 20% of the prompt steps used. The nodes may hold different experts.
- **The list:** the share of the recent prompt steps, **from 0.4 for both shapes, if the last replay agrees**. From 0.3 a single question on two Sparks loses 5% in its later steps, so its gain is gone after about 110 steps; on one Spark from 0.3 and 0.4 are both
  good. All numbers: the tables in that branch's README.
- **The last replay** writes on the storage machine to `~/replay-prompt-victims/short10-r9-one-rec-base.txt` and `short10-r9-one-rec-a2.txt` (one Spark; about 08:55 UTC, then `short10-r9.done` exists). Take 0.4 if the later steps of no group lose more than 1% and the
  first step of a question gains. If not, 0.3 on one Spark is the other choice: `IDLE_READ_SHARE` in `cache.py`.
- **Then:** write "Expected" in the README. Unit tests of the newest commit, 4 minutes, `unit.sh OUT COMMIT FILES` with, in `tests/kernels/moe/`, `test_expert_idle_reads.py test_expert_first_fill.py test_prompt_victims.py
  test_copied_text.py test_expert_pool_fast_decode.py test_expert_pool_optimizations.py test_expert_pool_prefill_plan.py test_expert_pool_moves.py`, and `tests/test_prompt_memory.py tests/kernels/test_prepare_memory_awareness.py tests/test_cluster_features.py`. Four boots, about 65 minutes: `BASE=8705c124767 IDLE=<commit>` with its `boots.sh`, results in
  `~/prompt-victims/idle`. Then two Sparks.
- **Merge neither `8aacca26a6b` nor `b38ffc5f96a`;** both are the older choice. The new joined form belongs on `exp/2026-12-29-one-spark-memory` (its newest commit; `0952d68b140` at 08:35 UTC). A trial merge conflicts in `tests/test_prompt_memory.py` only. Keep the watch of the memory while idle and its test
  `test_the_available_memory_is_watched_while_idle`. The queue's check knows the joined form by the title of its commit, so that title has to be entered there.

## Longer copies

Copies of up to 24 or 30 drafts instead of 15, with the rule for copies of round seven. `experiments/2026-12-29-copy-length/node.sh HOLDER ENGINE` on that branch, `HOLDER` a part of the hold's holder (`prompt-victims`), `ENGINE` `8f5b3272c15`. First round
`copy15-1 copy24-1 copy30-1 copy30-2 copy24-2 copy15-2`, about 1 h 30 min; results in `~/copy-length/runs`. **Rule, written before:** 24 or 30 only if neither group with edited copies (`edit`, `edit-docs`) is slower than with 15. Expected: `edit-docs` 1 to 3% slower. The engine is
the older form of round seven; the record has to say so.

## An idea that is being replayed

For the layers that have run, take the share only from a prompt's last 128 to 512 rows. `replay/groups3.py`, started by `replay/groups3.sh`, writes to `~/replay-prompt-victims/groups3-rec-base.txt` and `groups3-rec-a2.txt` on the storage machine; `groups3.done` when both are there.
It passes only if no group misses more than 1% more than with "60 rows". Expected: better for questions, worse for copies.

## What must not be done, and why

- **No start while somebody has the node.** Look at `~/spark-hold.json` and `~/spark-request.json` on the node and on dgx1. Only the request of "rework-921-923-32" (2026-11-06) on dgx4 may be ignored. A candidate always goes first. Never change another's hold, never use
  `window close`, never start release 1221.
- **No tests, compiles or copies on a node where somebody measures,** no change of system settings, and no engine start below 110 GiB of available memory: a start right after a killed engine has taken a node down.
- **No boots compared across a restart,** and not `names` and `rows` in one arm: both act on copies, and one's gain may hide the other's loss.
- **Not again:** a bonus for the experts of short questions while an answer runs (costs more than it saves); 4 rows or a higher weight of uses (copies lose 1.5 to 2.5%); telling a copying request before its first token (4 of 7 questions look the same);
  `lastchunk.py` for questions about the end of a prompt (its long prompt is put together from seven, and the answer belongs to the fourth).
- **Do not use** `~/prompt-victims/start-names.sh` on dgx4 for a start: it is older and expects a hold that is there already.

## Files outside Git

- **dgx4:** `~/prompt-victims/names/base-1` (complete), `names/stopped-names-1` (does not count), `~/prompt-victims/pair` (the four proven boots), `~/prompt-victims/lists2`, `~/prompt-victims/tests3`; the checkout `~/projects/prompt-victims`.
- **dgx2:** `~/projects/prompt-victims`, `~/prompt-victims/tests2`.
- **dgx1:** `~/projects/prompt-victims/cache/prompt-victims*`, about 17 GB, can go when the node is free. Keep the packed Engram files.
- **storage:** `~/replay-prompt-victims` (replays; Python in `/tmp/draft-price-replay/venv`), the recordings in `~/spark-ds41f-recordings/2026-12-28-pair-counts-by-row` (85 MB each).
- **The Mac:** the checkouts `/Users/christopherowen/projects/spark-ds41f/worktrees/pair-counts-by-row` (this branch) and `/Users/christopherowen/projects/spark-ds41f/worktrees/copied-text` (reads in a pause), both clean.
