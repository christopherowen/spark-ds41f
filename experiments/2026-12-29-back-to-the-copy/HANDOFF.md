# Handoff, 29 December 2026, 08:35 UTC

For somebody who knows nothing of this work. The goal: DeepSeek-V4.1-Flash faster on one DGX Spark (shape tp1) by knowing the next step's tokens and experts earlier, with answers that stay the same to the token and without training the drafter. Nothing here has run in an engine yet except the unit tests named below.

## State on the nodes and on `storage`

- **DGX nodes:** no container, no hold and no queue of this work. Two places were promised and are now free: dgx1 at about 11:05 UTC (the recording below), and a node after 13:00 UTC (the recording of names).
- **`storage`** (`ssh storage`): replays that run to their end by themselves and write to files. None touches a node.

| File on `storage` | What it decides |
| --- | --- |
| `~/know-the-next-step/back-record/out/losers-edits.txt`, `losers-ours.txt` | whether the answers that lose more than 1% lose by chance (below) |
| `.../back-record/out/places-edits.txt`, `places-ours.txt`, `places-four.txt` | rules after insertions and after failures, and the ceiling |
| `~/know-the-next-step/wide-1.txt` | own use counts beside the hold of a layer's last step, one Spark, with the right limit of 32 rows |
| `~/know-the-next-step/judge-1.txt` | whether a cheap judge of the drafts at layer 10 gives anything |
| `~/know-the-next-step/pause-10240-shuffled.txt` | a repeat for the list of reads in the pause; its answer is known (share from 0.4, keep 0.2) |

`after.sh` here makes the first two rows, one after the other. Copy the files into `runs/` here, or `runs/replays/` of `2026-12-29-know-the-next-step`, when they are full.

## 1. Back to the copy after a changed spot: the most promising

The README here has the question and the numbers. When an answer writes a text again with changes, the copy ends at each changed spot, and a new one needs 16 equal tokens. In the renamed file 54% of the steps have no copy for that reason, in the changed text 59%.

**The rule, three parts, each to be a commit of its own:**

1. **The drafter at a change.** Up to 32 tokens after a changed spot, where the drafter's token differs from the source's, the likelier one goes in (the drafter's from odds of 3 to 1), and the copy goes on behind it.
2. **Replaced words.** A pair of old and new token between equal ones is kept for this request and used the next time the source has the old one.
3. **The old place.** After a copy has ended, a cursor stays beside it. From 3 equal tokens on, within 32 tokens of it, for 64 tokens after the last match of 16, and while 60% of the last 32 tokens agreed, the source is offered again. Rows are laid out for it from 5 equal tokens on.

**Replayed, one Spark, one request, modelled drafter:** all three +11 to +12% (renamed file) and +14 to +17% (changed text). The first two alone, inside copies of 16: +7.4 to +8.7% and +4.1 to +4.7%. Unchanged copies, prose and structured text exactly 0. With the cursor set only at the end of a step, as the kernel would see it: +10.9 and +16.8%.

**Not proven:** the drafter in the replay is a model whose levels were fitted to the counters of these two answers. A similar rule on 22 December promised 0.4 to 1.9% and saved nothing in the engine.

### The recording that proves or refutes it

Branch `exp/2026-12-29-record-drafts` (`21f35034d92`), on candidate-91 r19 (`60eac444d41`), measurement only, never for a candidate. It keeps the real drafter's drafts and chances at every step. The recorder's unit test passes on `storage` without a GPU; nothing has run on a node. About 20 minutes on one node. Ask for the node first; its hold must
name `record-drafts` and nothing else may run there. The checkout must be `~/projects/record-drafts`, since the profile names that path.

    # on the Mac: the four rewriting requests, word for word (a copy is on storage: ~/know-the-next-step/four.json)
    python3 experiments/2026-12-29-back-to-the-copy/four.py texts four.json && scp four.json dgxN:four.json
    # on the node
    cd ~/projects/record-drafts                        # a full clone; else: git clone the repository there
    git fetch origin exp/2026-12-29-record-drafts exp/2026-12-29-hold-boots && git checkout --detach 21f35034d92
    ls config/nodes-tp1.local.json                     # not in Git: copy it from another one-Spark checkout of this node
    experiments/2026-12-29-record-drafts/record.sh ~/record-drafts-out ~/four.json

- `record.sh` runs the unit tests in the image, starts the engine, runs the three-minute recording of what leaves memory (`5e6d9141d86`, wanted for `exp/2026-12-29-hold-boots`; needs `sudo -n`), then `client.py`, and stops its own container.
- For a newer candidate than r19: move the two commits (`157b4c80342`, `21f35034d92`) onto its tip; the profile takes the image from `experiments/2026-12-27-candidate-91/tp1.json`. Check that the price is 0.20 and the prompt's limit 32 rows, `summary.txt` has both.
- Result: `~/record-drafts-out/drafts.pkl` (its layout is in `spark_ds41/sampling/record_drafts.py`) and `client.json`.
- **Still to write:** the script that replays the rules on `drafts.pkl`. It has the real drafts only where a recorded step began; for steps of another rule take the recorded step before it, and say how many steps that concerns.
- **It holds** if the rules still gain several percent on both rewriting requests with the real drafts, and nothing on the others gets slower. **It is refuted** if the real drafter is already sure and right after a changed spot so often that longer blocks add little, or if its chances there do not tell right from wrong; then keep only the part that still gains.
- After that boots without, with, with, without, two starts each, answers equal at temperature 0.

### Building it

Branch `exp/2026-12-29-back-to-the-copy-rules` exists only in the worktree `/Users/christopherowen/projects/spark-ds41f/worktrees/back-to-the-copy-rules`, still equal to r19: **no code is written.** The plan:

- `packages/spark_ds41/spark_ds41/sampling/tilelang_copy.py`: `copy_alloc` walks over the step's new tokens (at most 16) and keeps, for each request, the cursor, tokens since the last match of 16, the running agreement, tokens since the last change, counts per number of equal tokens, and a small table of replaced words, under 1 KiB. `copy_apply` puts
  in the drafter's token at a change. New state is reset in `CopyDrafter.apply_staged_writes`.
- Parts 1 and 2 first, so that they can go in without part 3.
- `chosen[request]` has to stay (copy start, drafts offered, drafts after that): the expert slots read it in `note_copy_sources`. A copy is one run from one start, only single tokens may be replaced.
- **Why no answer changes:** `copy_apply` writes only drafts and chances. Verification compares each draft with the model's own token and commits only that one.
- Tests: `packages/spark_ds41/tests/v1/spec_decode/test_copy_drafts.py`, `tests/v1/core/test_copy_drafts_scheduler.py`, on a DGX node, not on the Mac.

### The answers that lose

- With 6 draws 14 of 1,647 of our own replies lose more than 1% (worst -3.7%) and 19 gain more. All are short replies with tools, 33 to 201 tokens, that lose one or a few steps: a failed start from the old place, or rows laid out for nothing. Together 1.1 s.
- **Going back to 16 after one, two or three failures in a row changes nothing** on constructed edits (2 draws, 222 answers; `places.py`): the loss comes from the first failure. "5 equal tokens until one held" does not help either (worst -6.0 against -4.9%).
- **Guess, not shown yet:** much of it is chance, since a changed rule moves the steps' borders and other modelled drafts fall on them. `losers.py` picks the losers with 6 draws and runs them again with 60 new ones. If they return to about 0, there is nothing to repair.

### Edits that differ from spot to spot

- **There is little in it.** If the right place were always known, whole files from real commits would gain 3.0% and edit calls 2.6% (`places.py`, 2 draws). The rule as it is gives 0.0 and +0.2%.
- Looking also at the place where the source was left (after an insertion), for 256 tokens and without the 60% condition: +0.1 and +0.5%. `places-edits.txt` says it with 6 draws.
- Not tried: the drafter's own next tokens as the evidence for the place.

### Several requests

Not computed. `walk` in `back.py` has to become a state per request, so that two to four requests share a step, with the engine's joint budget (`spec_decode/adaptive_verification.py`, `get_num_tokens`: best drafts of all requests first, price 1 + 0.2 a row, 0.7 of it past the knee). Do this before a boot: the draft price was good for one request and bad for eight.

## 2. Own use counts

- **Branches:** `exp/2026-12-29-own-uses-on-pair-eviction` and `exp/2026-12-29-own-uses-on-round-six`, folder `experiments/2026-12-29-own-use-counts`. Built; 93 and 95 unit tests pass on dgx2 (image r15). No boot.
- **Corrected:** the 8.5% fewer experts for four copies are wrong on one Spark. Steps of more than 32 rows follow the prompt's rule there, in which own uses do not act. Counted again, two recordings: **four copies 0.9 / 1.1% fewer**, four prose 0.5 / 0.7, four code 0.4 / 0.6, eight 0.2 / 0.2, four long prompts 1.6 / 1.3. Two Sparks, limit 64 rows: four
  copies 3.1 / 4.0% fewer, the others between 0.4% fewer and 0.3% more, four long prompts 0.7 / 0.6% fewer.
- Before the first token up to 0.7% more experts for four code questions. The owner's coordinator accepted a small loss there knowingly.
- **Next:** boots after the candidate: without, with, with, without, two starts each, with four short code questions and four copies from long prompts.
- Counts carried into the next turn of a conversation: open. On cut answers -4.1% on one Spark, -1.1 and +0.7% on two. Decide on real turns, which the recording of names has (`exp/2026-12-29-names-while-a-layer-waits`, `3b1679149a9`, `record.sh OUTDIR 150 120 120`, about 20 minutes, image r18, not run).

## 3. Packed experts, by layer

`visits.py` and `packed_visits.py` in `experiments/2026-12-29-know-the-next-step`, output `runs/replays/packed-visits.txt`. No simulation: the missing experts of each layer in each step of a recorded one-Spark boot, times the measured visit.

| More tokens a second | one, prose | one, code | four, prose | four, code | eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| all packed | -3.0% | -1.2% | +0.7% | +3.6% | +5.3% |
| packed from 3 missing on | +1.2% | +2.3% | +3.2% | +4.7% | +5.6% |
| the same, files for the best 10 layers | +0.4% | +0.8% | +1.0% | +1.6% | +1.6% |
| the same, 20 layers | +0.7% | +1.4% | +1.8% | +2.9% | +3.2% |

An assumption covers visits with more than 12 missing (60% of the gain with eight). To measure: visits with 10 and 15 rows, with 1 to 30 missing. The boot is of 28 December; today's build misses fewer, so with one request the gain is smaller.

## 4. Smaller results, all replays

In the README of `exp/2026-12-29-know-the-next-step`, "Added on 29 December": how sure a judge of the drafts has to be (95% right at layer 10: +1.9%, 90%: a loss); names two layers ahead (+0.9% with one request, a loss with four on two Sparks); reads in the pause. Not done: the list "root of chance times share, from 0.3, keep 0.2", which the work on
`exp/2026-12-29-copied-text-by-time` wanted as a comparison.

## What must not be done

- **No step on a DGX node without a hold that names the work,** and nothing beside a timed run. Look for foreign holds and `~/spark-request.json` first. Never start release 1221.
- **Do not start `draft-price-start.sh` or `holder.py draft-price`.** The coordinator stopped them.
- **Do not delete `~/know-the-next-step-out/{all-1,data}` on dgx2:** the only copy of the recorded states (`target.npy`, `state.npy`, BF16 bits). The work on the hold wants to copy them.
- **Do not trust replays with several requests that ran drafts from a chance of 0.3:** too many drafts. Use 0.6 to 0.7, or the recorded rows.
- **Do not run steps of more than 32 rows (one Spark) or 64 (two) by the answer's rule** in a replay. That was the error above.
- **No page of a mapped file may go to the GPU.** With 64 KiB pages it can hang; copy first.
- No switch for a proven change, no training of the drafter, no work of builds or replays on the Mac.

## How the replays run

- **Texts:** `~/know-the-next-step/{four.json,edits.ids.jsonl,recorded.ids.jsonl}` on `storage`, tokenizer `~/ds41-rattle/model-1214/tokenizer.json`. `run.sh` here makes everything in `runs/`; `places.py SEEDS FILE...` and `losers.py FIRST SECOND FILE...` need `back.py` beside them and `../2026-12-27-copy-drafts-learn-edits`.
- **Python:** `~/know-the-next-step/venv/bin/python`. The working copy is `~/know-the-next-step/back-record/2026-12-29-back-to-the-copy`.
- **Experts:** `bash go.sh DIR PART DRIVE MANY OUT` and `bash script.sh DIR OUT SCRIPT [ARGS]` in `~/know-the-next-step`; both fetch the pushed scripts of `exp/2026-12-29-know-the-next-step` first. Copies of them and of all queues are in `storage/` of that experiment. Example: `HELD=0 WINDOW=2 bash script.sh w-wide0 wide-0.txt hold.py REC/rec-base/mix.pkl REC/rec-a2/mix.pkl`.
- **Recordings:** `~/know-the-next-step/rec/{rec-base,rec-a2}` and `~/know-the-next-step-data` on `storage` (531 MB); `~/know-the-next-step-out` on dgx2.

## Worktrees on the Mac

All under `/Users/christopherowen/projects/spark-ds41f/worktrees/`, all clean and pushed: `back-to-the-copy`, `record-drafts`, `know-the-next-step`, `own-use-counts` (both branches, one checked out at a time), `names-while-a-layer-waits`. `back-to-the-copy-rules` has nothing of its own.
