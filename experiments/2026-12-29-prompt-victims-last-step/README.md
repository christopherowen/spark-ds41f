# Keep fewer of a prompt's own experts for its answer on one Spark

- **Date:** 2026-12-29
- **Status:** replays done (simulated), unit tests and boots still to come. No measurement in the engine yet.
- **Change:** `ANSWER_ROWS_FEW_SLOTS = 8` in `expert_slots/cache.py`
- **Base commit:** written on `47ea3ae06b1` (`exp/2026-12-29-proven-next`), which contains the prompt's order of victims (`exp/2026-12-28-prompt-victims`); now on `8705c124767` (`exp/2026-12-29-rounds-four-to-six`), merged in `78aa1eeda33`
- **One variable:** how many rows of an answer a prompt step looks ahead when it chooses which experts of the layers that have run may go: 8 instead of 60 where the slots hold less than half of all experts

## Question

With the prompt's order the first token comes sooner, but the answer after a prompt of 3,000 tokens or more starts slower. On dgx1 the first 64 tokens were 1.3% (3,000), 4.0% (4,000), 6.2% (12,000) and 2.8%
(30,000) slower and read 4.2 to 11.5% more from the drive. Can that loss go while the gain stays?

## Cause

A prompt step ranks the experts of layers that have run by the chance that the next 60 rows of the answer use them, taken from how often the prompt's rows did. At 60 rows an expert that one row in a hundred
used counts 45%. So many experts stay that the prompt used rarely, and those that earlier answers used often go. In the replay the answer to a question about the text reads these back in its first 20 steps or so.

It cannot be done "in the last step of a prompt": up to 32,768 tokens the whole prompt is one step. The place for it is inside the step, in the layers that have run.

## Replays

All of this is simulated: two recorded boots of one Spark, `rec-base` and `rec-a2`, replayed with 5,600 slots. The experts are the recorded ones, no time is measured. **Prompts of 3,000 rows and more are put
together** from recorded rows of prompts of 1,400 to 2,100 rows, those of 30,000 also from rows of answers. The recorded answers to questions end after about 257 tokens, so nothing is known here about 400 tokens.

### Answers to questions about a text (`runs/questions.txt`)

Missing experts against the order before (without the prompt's order), `rec-base` / `rec-a2`:

| prompt | rule | prompt | first 100 tokens | whole answer |
| --- | --- | ---: | ---: | ---: |
| 3,000 rows | 60 rows (today) | -19.5 / -19.0% | +4.6 / +4.2% | +1.2 / +0.8% |
| | **8 rows** | -22.3 / -22.0% | **+1.2 / +1.1%** | -0.1 / -0.4% |
| | 4 rows, uses 0.012 | -22.3 / -22.0% | -2.1 / -2.2% | -0.4 / -0.6% |
| 12,000 rows | 60 rows (today) | -16.2 / -15.5% | +4.2 / +4.2% | +1.2 / +1.0% |
| | **8 rows** | -20.7 / -20.2% | **+2.7 / +2.8%** | +0.7 / +0.6% |
| | 4 rows, uses 0.012 | -20.7 / -20.2% | -1.6 / -1.8% | -0.3 / -0.5% |
| 30,000 rows | 60 rows (today) | -14.6 / -13.8% | +1.0 / +0.7% | -0.2 / -0.5% |
| | **8 rows** | -19.9 / -19.5% | **+0.5 / +0.4%** | 0.0 / -0.3% |
| | 4 rows, uses 0.012 | -19.9 / -19.5% | -1.9 / -1.9% | -0.4 / -0.5% |

"Uses" is the weight of a use in decode for experts of the layers that have run; today and with 8 rows it is 0.002.

**How long the loss lasts.** Today's surplus comes in the first 20 steps, about 55 tokens; after 257 tokens 1.2% or less is left. This is a replay's result. The pair of boots on dgx4
(`exp/2026-12-28-prompt-victims`, "Where in the answer the loss lies") measures it.

### All recorded groups (`runs/groups.txt`)

The rule, set before the choice: the strongest setting with which no recorded group misses more than 1% more than today. Misses of each later step, today against the setting:

| setting | questions | one copies a file | four prose, after copying | passes |
| --- | ---: | ---: | ---: | --- |
| **8 rows** | -1.9 / -1.7% | +0.4 / +0.3% | 0.0 / 0.0% | **yes** |
| 8 rows, uses 0.003 | -2.8% | +1.4% | 0.0% | no |
| 4 rows, or 8 rows with uses 0.004 | -3.5% | +1.5% | +1.5% | no |
| 8 rows, uses 0.004, only for steps of 512 rows and more | -3.5% | +1.5% | 0.0% | no |
| 8 rows, uses 0.006 | -4.1 / -4.0% | +1.9 / +1.8% | +2.4 / +2.2% | no |
| 4 rows, uses 0.012 | -6.0 / -5.7% | +2.5 / +2.5% | +5.1 / +4.9% | no |

Where one figure stands it is `rec-base`; those settings failed there and were not replayed on `rec-a2`. With 8 rows no other group is more than 0.1% worse, and the first step of a question misses 0.9 to 1.1% fewer.

A copy needs what its text used, an answer to a question what answers use. That is why each stronger setting takes from one what it gives to the other.

**The rule's limit:** the recorded copying prompts have 1,400 to 2,100 rows. For copies after prompts of 3,000 and 12,000 rows, put together (`runs/copies.txt`), 8 rows miss 1.0 to 1.1% more than today in the answer
(1,399 tokens) and 2.4 to 3.1% more in its first 100 tokens. The prompt itself misses 1.6 to 6.0% fewer. Against the order before, the copy is still 1% better.

### Beside running answers (`runs/beside-answers.txt`)

The prompt misses 0.4 to 0.6% fewer. Each of the next ten steps misses from 0.3% fewer to 1.2% more, and over 40 steps it is level within 0.3%. Uses count 0.8 there, as before.

### Can the engine see in time that a request will copy? (`runs/copy-sign.txt`)

No. The last tokens of a prompt are the chat template's own, and in a request with one turn they stand nowhere earlier, so there is no match before the first token. With the first token of the answer the match is one
token long in all 7 copying requests, but also in 4 of the 7 questions. The sign is clear 8 tokens later (9 tokens long in all 7 copies, at most 2 in the questions); by then the prompt has chosen its victims. Dropped.

## Expected, written before any boot

Against `8705c124767` with 5,869 slots, one Spark, temperature 0 (written for `84301477269`; the change of the base alters none of it):

- **Answers:** the same, byte for byte. The change only moves which expert is read when.
- **First token:** 1 to 3% sooner at 3,000 tokens, 2 to 4% at 12,000 and 30,000, level within 1% below 2,000.
- **First 60 tokens after such a prompt:** 1 to 4% faster at 3,000 and 12,000 tokens, level within 2% at 30,000.
- **The rest of the answer, and short prompts:** level within 1%.
- **One copying request:** 0 to 1% slower. Four: level within 1%.
- **It goes back** if an answer differs, or if a copying group is more than 2% slower in both boots with it than in both without.

**The pair of boots on dgx4** (`exp/2026-12-28-prompt-victims`, "Results of the pair") has since measured what there is to win back: with 60 rows the first 60 tokens are 1.7% (3,000 tokens), 2.7% (12,000) and 3.1% (30,000) slower than
without the prompt's order, and the answer after them is level or faster.

**The boots** (`boots.sh`, four, about 65 minutes, after 08:00 UTC on 29 December): `8705c124767`, this change, this change, `8705c124767`. The reading ahead of copied text no longer needs boots here: it is confirmed and part of the base.
`client.py` runs prompts of 1,500 to 30,000 tokens with the first 60 tokens of the answer and the rest apart, three single copying requests, one of them with a prompt of 3,000 tokens, and four at once; `compare.py` makes the tables. The summary of
each boot has the drive's rate. The replays had 5,600 slots; the 269 more are not expected to change a sign.

## Cluster shapes

- **Acts on:** one Spark (5,600 to 5,640 slots for 15,360 experts). The condition is that the slots hold less than half of all experts.
- **Two Sparks:** 60 rows stay. Simulated with 10,240 slots (`runs/two-sparks.txt`): 8 rows miss 1 to 5% fewer in the first 40 steps of an answer to a question after one chunk and 15 to 16% fewer after a planned prompt, but a copy
  misses 8 to 17% more, and its steps miss three to four times as many. Any shape whose slots hold half of the experts or more behaves as before.
- **Three and four Sparks:** nothing; they hold all experts.
- **To test on another shape with few slots:** the first token at 3,000 to 30,000 tokens, the first 60 tokens of the answer, and a copying request.

## How to run

The replays ran on a node without a GPU, 02:50 to 03:45 UTC. Python with numpy, in a folder with the files of `replay/`, `hotlist.py` from `packages/spark_ds41/spark_ds41/expert_slots/` and `runs/rec-*/` with the
recorded boots (85 MB each, not in the repository; recorded for `exp/2026-12-28-pair-counts-by-row`, kept on the storage machine in `~/spark-ds41f-recordings/2026-12-28-pair-counts-by-row`):

    python3 lastpart.py runs/rec-base rules-2.txt 3000,12000,30000    # also rules-5.txt
    python3 lastcopy.py runs/rec-base rules-3.txt 3000,12000          # copies; also rules-5.txt
    python3 groups.py runs/rec-base; python3 groups2.py runs/rec-base
    python3 beside4.py runs/rec-base; python3 two2.py runs/rec-base; python3 sign.py runs/rec-base

Unit tests: `experiments/2026-12-29-proven-for-candidate-91/unit.sh OUTDIR COMMIT @experts`. The boots: the head of `boots.sh`.

## Six-boot comparison on dgx4 with r20 image (`runs/r20-dgx4/compare.txt`)

92 GPU unit tests passed before the six fresh boots (`base-1`, `names-1`, `rows-1`, `rows-2`, `names-2`, `base-2`; `37 of 37` identical greedy answers, `MemAvailable >= 4.60 GiB`). Against `base`, `rows` (`prompt-victims-last-step`) sped up the first 60 answer tokens by `+1.5%` after `3,000` tokens, `+2.1%` after `12,000`, and `+1.3%` after `30,000` (`-2.6%` to `-3.7%` fewer NVMe bytes to the 60th token), lifted full-answer decode by `+0.8%` (`12,000`) and `+0.5%` (`30,000`), and kept copying level (`-0.1%` to `+0.4%`, `after-copies -0.6%`).
