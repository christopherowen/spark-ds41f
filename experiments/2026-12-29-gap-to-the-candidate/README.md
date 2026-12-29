# How far is the candidate behind the best build measured?

Status: measured on 29 December 2026 on dgx3. Nothing promoted. The closing comparison of the finished candidate is still to run.

**Result:** the best test build decodes 1.8 to 4.7% faster than line 2 in every group, with two counted starts each and identical answers. In a copying step (18 to 19 ms)
most of the difference is expert slots; the read-ahead for copied text helps with code, and the output head in two passes gives 1.4 ms in every step.
Rounds four to six together are level with the best build or ahead of it with one request, 1.3 to 1.5% behind while copying and 3.9% behind with eight code requests (one start each).

**Question:** changes that win in tests wait on their own branches. How much of what the best test build reaches does the candidate reach, group by group? The gap is
the measure of whether finished work arrives in the candidate; it is measured again for every new revision.

**One variable:** the build. Same node, image, client, prompts and order.

| Name | Build | Profile |
|---|---|---|
| `best` | the one-Spark test build 2, `445c3f4be4d` on `exp/2026-12-29-one-spark-test-build-2`, r12 image, its package and two tokenizer files mounted | its own: 5,904 slots, 563 for prompts, KV 1148313600 |
| `line2` | what the candidate becomes: `5476c4f6747` on `exp/2026-12-29-proven-for-candidate-91`, r12 image, its package and the two tokenizer files of its last vLLM patch mounted | its own `tp1.json`: 5,781 slots, 563 for prompts |
| `copied` | line 3 (`84301477269`) with copied text read ahead: `a657d55e901`, set up like `line2` | its own: 5,869 slots, KV 1148313600 |
| `base` | rounds four and five for the candidate: `ccfd78ff9b5`, set up like `line2` | its own: 5,869 slots, KV 1148313600 |
| `round6` | rounds four to six, so `base` with the head and copied text: `8705c124767`, set up like `line2` | its own: 5,869 slots, KV 1148313600 |
| `head` | line 3 with the output head in two passes and locked host memory: `02867c9c9e5`, set up like `line2` | its own: 5,869 slots, KV 1148313600 |

**Correction, 07:58 UTC:** `steps.py` counted eight requests in every step of the groups with four and eight, also after some answers had ended. All tables of steps are rebuilt; rows a step are 0.3 to 1.5 lower there, times, reads and the order of the builds are unchanged.

## Results

**Two counted starts each, best against line 2** (`results/best-line2.txt`, steps in `results/best-line2-steps.txt`): decode -1.8 to -4.7% in line 2, clear in every group; first tokens 0.6 to 4.1%
later, level with four requests at once. All 79 answers are identical in the four starts. No request failed and the drive did not throttle.

**Which change does it: one start each, the same short list of requests** (`results/parts.txt`, `results/parts-steps.txt`), decode in tokens a second, against line 2. All 28 answers are identical.

| | line2 | copied | head | best |
|---|---:|---:|---:|---:|
| one request, prose | 19.79 | 20.03 (+1.2%) | 20.19 (+2.0%) | 20.32 (+2.7%) |
| one request, code | 24.18 | 24.51 (+1.3%) | 24.76 (+2.4%) | 24.93 (+3.1%) |
| eight, prose | 30.55 | 31.26 (+2.3%) | 31.23 (+2.2%) | 31.49 (+3.1%) |
| eight, code | 30.55 | 31.65 (+3.6%) | 31.66 (+3.6%) | 32.31 (+5.8%) |
| copying prose | 36.02 | 37.39 (+3.8%) | 37.14 (+3.1%) | 37.86 (+5.1%) |
| copying code | 44.80 | 46.73 (+4.3%) | 46.05 (+2.8%) | 47.43 (+5.9%) |

A copying step, prose / code, of 19.4 / 18.3 ms between line 2 and best:

| Part | ms | How it is known |
|---|---:|---|
| Line 3, mostly the 88 slots of its window blocks (`7c5b8fb938d`) | 10.6 / 7.5 | `head` minus the head's own share; it reads 9.2 / 7.5 experts fewer a step |
| Copied text read ahead (`078a99576d2`) | 4.1 / 6.1 | `copied` minus line 3's share; it reads slightly more, but earlier |
| Rest | 3.4 / 3.2 | best reads about 3.6 experts fewer than `copied`, which fits its 35 extra slots |
| Head in two passes | 1.4 | measured on its kernels: 4.3 to 2.9 ms, the same with prose |

**Round six against its own base** (`results/round-six.txt`, `results/round-six-steps.txt`), one start each, the same list and history, 28 of 28 answers as in the other starts, no errors:

| | base | round6 | | best | round6 against best |
|---|---:|---:|---:|---:|---:|
| one request, prose | 20.32 | 20.48 | +0.8% | 20.32 | +0.8% |
| one request, code | 25.13 | 25.38 | +1.0% | 24.93 | +1.8% |
| eight, prose | 31.58 | 31.64 | +0.2% | 31.49 | +0.5% |
| eight, code | 31.09 | 31.05 | -0.1% | 32.31 | -3.9% |
| copying prose | 37.22 | 37.31 | +0.2% | 37.86 | -1.5% |
| copying code | 45.91 | 46.79 | +1.9% | 47.43 | -1.3% |

- No group is slower than the base beyond the scatter.
- **This corrects the table of parts above.** While copying, round six reads 9 to 10 experts more a step than its base. With code a step is 6.0 ms shorter, about 4.6 of them from copied text; with prose only 0.9 ms,
  less than the head alone, so copied text gains nothing measurable there. The pair is direct, the table above partly calculated.
- **A limit set before the run was missed:** eight requests with code should have reached +3.0% against line 2 and reached +1.7%. The base has the same (+1.8%), so it comes with rounds four and five: they check 16.9 rows
  a step there instead of 15.7. The cause is the fixed price for a drafted row (`5c38cdf9a92`); the next section shows it.

**Round six with the former price for a draft** (`db04b99189e`, a branch for this test only; one start, 07:44 UTC, all 28 answers identical; `results/former-price.txt`):

| tokens a second | round six | former price | |
|---|---:|---:|---:|
| one, prose | 20.48 | 20.23 | -1.2% |
| one, code | 25.38 | 24.56 | -3.2% |
| eight, prose | 31.64 | 31.45 | -0.6% |
| eight, code | 31.05 | 31.60 | +1.8% |
| copying prose | 37.31 | 37.28 | -0.1% |
| copying code | 46.79 | 47.58 | +1.7% |

- The limit set before: from 31.5 with eight requests of code the price is the cause, up to 31.2 it is not. 31.60 is just above it, and one start. A step goes from 17.4 rows and 363 experts back to 15.8 and 330, as in the head.
- The price is right for one request and costs a little with eight requests of code. 31.60 to 32.31 (best) stays open: best has 35 slots more and reads 10 experts fewer a step.
- **Would a step lose fewer experts if it kept those of the step before?** Recorded in the same start after the counted requests (`evictions.sh`, `results/price-evictions.txt`), while eight requests of code ran:
  of the 347 experts a step reads, 35 (10%) had lost their slot in the step before, and only 3 of them had been used shortly before that. After steps of 28 to 32 rows it is 43 of 376 (11%), 13 of them used shortly before.
  So the reads come from experts that were gone for longer. With the present price this was not recorded.

**Does a reboot help?** (`reboot-plan.md` holds the expected values and the rule, written before; `results/reboot/`.) No, not on one Spark. Round six twice after a reboot of dgx3, against this morning's start:

| tokens a second | this morning | first start after the boot | second start |
|---|---:|---:|---:|
| warm-up | 21.61 | 21.71 (+0.5%) | 21.69 (+0.4%) |
| one, prose | 20.48 | 20.58 (+0.5%) | 20.58 (+0.5%) |
| one, code | 25.38 | 25.45 (+0.3%) | 25.48 (+0.4%) |
| eight, prose | 31.64 | 31.81 (+0.5%) | 31.63 (0.0%) |
| eight, code | 31.05 | 30.72 (-1.1%) | 31.16 (+0.4%) |
| copying prose | 37.31 | 37.47 (+0.4%) | 37.49 (+0.5%) |
| copying code | 46.79 | 46.86 (+0.1%) | 47.09 (+0.7%) |
| mean of the seven | | +0.18% | +0.39% |

| in whole blocks of 512 MiB | before the reboot | first start | second start | after it |
|---|---:|---:|---:|---:|
| free blocks without an engine | 0 | 233 | 187 | 164 |
| GPU memory of the engine, lower / upper half | 0 / 0% (the start with the former price) | 80 / 76% | 71 / 60% | |

- The rule asked for a mean of +0.8% in both starts. The expected 1 to 2% did not come, although the memory was in fact broken up before and nearly whole after the boot.
- Six of seven groups are a little faster in both starts. 0.3 to 0.5% may be real; this morning's side is one start, so it is not shown.
- Answers, first tokens (within 1.6%), time to be ready (82, 82, 83 s), GPU clock and power are the same. The drive's heat counters are 0.
- This holds for one Spark, where the drive sets much of the pace. Three Sparks lost 1.2% after their first start on 2026-11-21.
- The lowest memory in the summaries of these two starts (3.3 GiB) is not the engine's: `cluster start` and `cluster stop` hold the free memory as huge pages for less than a second while they put it in order.

**Kernels and waits** (`results/steps/`, 20 copying steps and 40 with one prose request, the same steps of the same answers): while copying, best is 16.5 ms a step faster than line 2, its kernels take 2.4 ms more
and the GPU waits 18.9 ms less. The recorded traces themselves (2 MB a start) are not in the repository.

**What was expected and did not hold:** that copying would recover only with copied text. It recovers by 3% in `head` too, through the slots.

**Uncertain:**
- The split is partly calculated. There was no start of plain line 3, and it assumes that the parts add up.
- One start each. In the counted starts copying repeated within 0.3%, the other groups of the short list within 0.6%; the split for one prose request is within that scatter, except the head's kernels.
- `copied` began with the drive at 45 C, the other three at 51 C.
- An earlier trace of best (`best-0`) came from a fresh start and is not comparable: fresh, it reads more a step while copying.

**Still open:**
- Slots: `exp/2026-12-29-round-seven` has 5,927, 23 more than best. Its boots are still to come.
- Kernel limits (`b73c19f1394`), attention limits (`2c7a7ae3682`) and the high-throughput directive (`a44688d3d80`) are in the kernel branch, `exp/2026-12-29-kernels-for-the-ring`, not measured alone here. Expert tiles from 96 rows
  are in round six as `45bd6f129d8`; the index of six rows is replaced there by an index over all positions.
- The draft price with several requests: round six with only `5c38cdf9a92` taken back.
- The free memory of round six with a prompt of 120,000 tokens. With short requests it was 4.52 GiB at the lowest; best went down to 2.77 GiB in the full list.
- In two of the counted starts a profiler ran after the last counted request and took the free memory to 1.98 and 1.00 GiB; those minima are not the engine's.

## Commands

On a machine with macOS (the long texts are the manual of its Perl): `python3 make_prompts.py prompts-raw.json`, then copy this folder and that file to the node.
On the node, with its hold taken, `HOLD` set to a word of the holder and `W` to a folder with room:

```bash
export HOLD=... W=$HOME/gap END=2026-12-29T07:30:00Z
python3 -m venv $W/venv && $W/venv/bin/pip install tokenizers==0.23.3
$W/venv/bin/python3 cut.py prompts-raw.json CHECKPOINT/tokenizer.json $W/prompts.json
./build.sh best COMMIT tokenizer 5904 563 1148313600
IMAGE_LOCK=experiments/2026-12-29-memory-on-one-cpu/r12.lock.json ./build.sh line2 5476c4f6747 tokenizer
ln -s $PWD/after.sh $W/after-best-2.sh; ln -s $PWD/after.sh $W/after-line2-2.sh      # optional: what a long prompt does with drive, GPU and slots
./run.sh best-1 line2-0 line2-1 best-2 line2-2      # about 23 minutes an arm; NAME-0 where kernels changed
$W/venv/bin/python3 compare.py $W/out CHECKPOINT/tokenizer.json best line2
python3 steps.py $W/out best line2
```

**The last check of a candidate:** `HOLD=... END=2026-12-29T10:30:00Z ./closing.sh CANDIDATE BEST` on a free node, about 105 minutes: our best build and the candidate, two starts each (`closing-plan.md` holds the first one's sides and limits), the table, the steps, and
`accept.py`, which accepts only if no group is slower than best beyond the scatter of the starts and all 79 answers are the same. It needs one Spark's packed Engram files, the candidate's own image, 60 GiB of
disk and `prompts.json` (`db943119...`) in `$W`, by default `~/gap-closing`.

**To tell which change does it:** arms named `NAME-p1` run only one, eight and copying requests (`client.py ... parts`, about 8 minutes), with the same history in every build. With `ln -s $PWD/steps_trace.sh $W/after-NAME-p1.sh`
they also record every kernel of the same 20 copying steps; `steps_report.py FOLDER_A FOLDER_B copy` lists the difference kernel by kernel, and the waits.

For the next revision: `./build.sh NAME COMMIT`, two arms of it, and the same two last lines. `build.sh` refuses an image whose other sources are not those of the
commit's lock. The answers' texts and hashes are in `out/ARM/client.json`.

**Requests** (`client.py`): temperature 0, thinking off, three seconds without a request before each group. Six short prompts after the start; 8 prose and 8 code requests alone;
two groups of four and one of eight, prose and code; prompts of 2,000, 8,000, 32,000 and 120,000 tokens; three conversations of three turns; four texts to copy or edit.
Fixed groups go on to 256 tokens (128 after long prompts), past the end of the answer where it is shorter.

## Cluster shapes

One Spark. The client and the prompts fit any shape; `build.sh` writes a one-node profile.
