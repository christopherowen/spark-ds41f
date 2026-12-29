# Copied text: read ahead only what pays, by the drive's time

- **Date:** 2026-12-29
- **Status:** replay done (simulated), unit tests passed, one boot of the base measured, the other five still to come. No measurement of the change in the engine yet.
- **Change:** `expert_slots/copied_text.py` (`want`, `learn`), `expert_slots/cache.py` (`read_copied_ahead`, `COPY_LEAST`, `COPY_LEAST_WAITING`)
- **Base commit:** `8705c124767` (`exp/2026-12-29-rounds-four-to-six`), which contains the reading ahead of copied text (`exp/2026-12-29-copied-text-ahead-on-prompt-plan`)
- **One variable:** which of the missing experts that copied text names are read ahead, and when

## Question

An answer that copies text from its prompt will use the experts that the text used there. They are read ahead since `57c1b0707b6`. Measured in the engine (`exp/2026-12-29-gap-to-the-candidate`, "Round six against its own base", one boot
each on one Spark): a copying step is about 4.6 ms shorter with code and not measurably shorter with prose, and it reads 9 to 10 more experts from the drive. Over 256 steps 11,571 reads were asked for, 2,593 were needed and 4,381 were
cancelled before the drive took them. Can the wrong reads go without losing the right ones?

## Cause

Two mistakes in the rule:

1. **It learned from the wrong names.** It counts how often a name is right over all names. Most of them have a slot, because what is needed often keeps its slot, and those are right 90% of the time and more. The names without a slot are
   the ones that are read, and they are right far less often: at a learned chance of 50% and more, 41 to 60 a step are used and 50 to 55 are not (`runs/namesdump-rec-base.txt`).
2. **It did not look at the drive.** Up to 16 reads waited at any time, whatever their chance. A read into time in which the drive would stand still costs little when it is wrong. A read behind others takes 1.4 ms from the next layer's
   reads, and one that is right saves a layer only 1.1 ms.

## Change

- The chance of a missing expert is learned from the names without a slot alone, for each layer and by how many copied rows name it. An expert that was read ahead for the next step counts there as one without a slot, otherwise
  every success would vanish from the count. The names' other use, to keep their slots, still goes by all names.
- An expert is asked for when its chance is at least 0.35 + 0.1 for each read that waits for the drive already, the guesses for the next layer included. So with an idle drive 35% is enough, behind three others it takes 65%, and
  behind seven nothing is asked for.
- What is not sure enough now stays on the list and is asked for when the queue is shorter, until its layer runs.
- The order stays: this step's nearest layers first, then the next step's.

## Replay

**Simulated.** A recorded boot of one Spark (`rec-base`), replayed with 5,869 slots: three requests that copy a file of Python source, 260 copying steps. The experts are the recorded ones. The time is a model: a layer takes
(47.4 + 7.6 rows) / 40 ms and 1.12 ms for each missing expert, the drive needs 1.417 ms an expert, and it has so many free ms a step as the engine showed without names: 32 with code, 25 with prose. The cost of a wrong read, 1.34 ms, is
set so that today's rule gives the 4.6 ms that the engine measured.

**No recording of copied prose exists.** The rows for prose use its free time with the names of code. The boots measure prose directly.

Experts read ahead a step, used and not used (`runs/nt-32.txt`, `runs/nt-25.txt`, `runs/nt-12.txt`):

| rule | asked for | used | not used | a step, 32 ms free (code) | 25 ms free (prose) | 12 ms free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| today: all names, from 0.5, 16 wait | 102.4 | 13.2 | 7.6 | -4.6 ms | -4.1 ms | -2.4 ms |
| missing names, from 0.5, 16 wait | 39.1 | 13.9 | 5.6 | -8.0 | -6.8 | -3.7 |
| missing names, from 0.5, 4 wait | 31.9 | 13.9 | 5.6 | -8.1 | -7.0 | -3.8 |
| missing names, likeliest first, from 0.65, 4 wait | 15.3 | 10.8 | 2.1 | -9.3 | -8.7 | -5.4 |
| missing names, likeliest first, from 0.35 + 0.1 for each that waits | 24.0 | 14.6 | 5.5 | -8.9 | -8.5 | -5.5 |
| **missing names, nearest first, from 0.35 + 0.1 for each that waits** | **23.3** | **15.1** | **5.5** | **-9.6** | **-9.0** | **-5.2** |

Used and not used are those of the column with 32 ms. With 25 ms free, today's rule has 10.5 used and 5.7 not, the new one 12.4 and 3.7.

- Learning from the missing names alone is worth most. The queue's length adds 1.5 to 2 ms more.
- Almost all names belong to layers 0 to 19. The later layers run only the last rows of a prompt, so nothing is known there about the text.
- The model has no reads that hinder each other inside the drive, and no time for the host's work. That is 0.6 to 1.1 ms a step more for the new counts, measured on an overloaded machine without a GPU.

**The time of a read, from an engine.** 326 single steps of one Spark with eight requests, 5 to 32 rows, recorded in `exp/2026-12-29-gap-to-the-candidate` (`results/runs/price-p1-evictions.tsv`, former draft price), fitted by least squares: a step takes
58 ms + 1.44 for each expert asked on demand + 0.77 for each one read ahead (R² 0.998, rest 6.5 ms). In the 111 steps with fewer than 200 reads it is 47.5 + 1.39 + 1.03. So with a busy drive a read ahead pays from a chance of 53 to 74% on,
which is this rule's limit with two to four reads waiting. The number for reads ahead is loose, because half of the steps have between 71 and 77 of them. One copying request reads fewer than 100 a step, where this recording has only 10 steps, so the replay
keeps its own model. The limit with an idle drive, 35%, does not follow from these steps; only the boots can test it.

## Expected, written before any boot

Against `8705c124767` with 5,869 slots, one Spark, temperature 0:

- **Answers:** the same, byte for byte. Only the order of reads changes.
- **One request that copies code:** 0.5 to 2% faster, 2 to 4 fewer experts read a step. **Prose:** 0 to 2% faster.
- **Four copying requests at once:** level within 1%. Their steps are so wide that they run as prompts, and nothing is read ahead there.
- **Everything else:** level within 1%. The code does nothing without a copy.
- **It goes back** if an answer differs, or if a group with one copying request is slower in both boots with it than in both without.

## Boots, shared with another change

`boots.sh`: six boots, about 100 minutes, `base-1 names-1 rows-1 rows-2 names-2 base-2`. `rows` is `exp/2026-12-29-prompt-victims-last-step`, which needs the same requests.

**The two changes are not in one arm.** Decided before the boots: both act on requests that copy. The other one changes which experts a prompt leaves for its answer and is expected to make a copy up to 1% slower, which is as much as this one
may gain. So each has its own arm, and only the two boots of the base are shared. That saves two of eight boots.

`client.py` is that change's client with two requests more that copy documentation.

**So far:** `base-1` ran on dgx4 from 07:49 to 08:04 UTC without errors and counts. `names-1` was stopped while it loaded, because a candidate needed the node, and does not count. The candidate restarts the nodes, so
the series begins with the base again: six boots, and `base-1` of before the restart stays in the record as `before-restart-1`. Each boot notes when its node started, and the script compares none across a restart.

**After the last boot's requests**, in the same engine, `client.py ... steps` asks for eight answers twice while a logger notes the kernel's free blocks four times a second (`free_blocks_logger.py` of `exp/2026-12-29-contiguous-memory`, evaluated by its
`slow_steps.py`). The question there is whether the kernel's compaction, every 32 s, makes steps longer. It does not run during the requests that are compared: it would slow one boot of the base and none of the others.

## Cluster shapes

- **Acts on:** shapes with fewer slots than experts and eviction by pairs: one Spark today.
- **Two Sparks** (10,240 of 15,360 experts): the same code would act there if `pair_eviction` were on. Fewer experts are missing, so the drive has more free time and the low limit applies more often. Not tested.
- **Three and four Sparks:** nothing; they hold all experts.
- **To test on another shape:** a request that copies code, one that copies prose, and four at once.

## How to run

The replay ran on a machine without a GPU. Python with numpy, in a folder with `replay/`, the files of `experiments/2026-12-29-prompt-victims-last-step/replay/`, `copied_text.py` and `hotlist.py` from
`packages/spark_ds41/spark_ds41/expert_slots/`, and `runs/rec-base/` (recorded for `exp/2026-12-28-pair-counts-by-row`, not in the repository):

    python3 namesdump.py runs/rec-base 5869 names-rec-base.pkl    # the names of each copying step, and what was used and missing
    python3 names_time.py names-rec-base.pkl 32                   # free ms a step; a third number sets the cost of a wrong read

The boots: the head of `boots.sh`.

## Unit tests

On a node that is free, or beside other tests:

    experiments/2026-12-29-proven-for-candidate-91/unit.sh OUTDIR COMMIT $(cat experiments/2026-12-28-copied-text-ahead/tests.txt)

On dgx2 on 29 December, 07:16 to 07:21 UTC, `1f291b6143a`, 14 files: 223 passed, 1 failed. The failed one, `test_steps_that_run_as_prompts_leave_the_weights_alone`, builds a pool without slots, and the new code looks at them. `b97718b390e` gives
that test's pool slots; the engine's code is the same. Its file, `test_copied_text.py`, passed on dgx4 at 07:48 UTC: 8 of 8.

## Results of the six boots on dgx4 (29 December, r20 image)

92 GPU unit tests passed before the first engine start, followed by six fresh boots (`base-1`, `names-1`, `rows-1`, `rows-2`, `names-2`, `base-2`, `runs/boots/compare.txt`). Every boot produced `37 of 37` identical greedy answers and kept `MemAvailable >= 4.60 GiB`.

- **`copied-text-by-time` (`names` against `base`):** decode `+1.5%` on `copy-one`, `+2.3%` on `copy-docs`, `+5.1%` on `copy-3000`, `+0.6%` on `copying` (`C=4`), `+0.8%` on `after-copies`, `+0.4%` on `alone-12000`, and `+0.1%` on `prose` and `code` (both `names` starts beat both `base` starts on every single-copy group); first token `-3.2%` on `copy-one`, `-0.8%` on `copy-docs`, `-7.5%` on `copy-3000`, `-1.0%` on `prose`; NVMe decode reads `-2.0%` to `-5.3%` on single copies.
- **`prompt-victims-last-step` (`rows` against `base`):** decode in the first 60 tokens `+1.5%` (`alone-3000`), `+2.1%` (`alone-12000`), `+1.3%` (`alone-30000`), with `-2.6%` to `-3.7%` fewer NVMe bytes to the 60th token; full-answer decode `+0.8%` (`alone-12000`) and `+0.5%` (`alone-30000`); copying level (`-0.1%` to `+0.4%`), `after-copies` `-0.6%`.
