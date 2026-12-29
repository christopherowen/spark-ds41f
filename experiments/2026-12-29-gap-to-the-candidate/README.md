# How far is the candidate behind the best build measured?

Status: measured on 29 December 2026 on dgx3. Nothing promoted. The closing comparison of the finished candidate is still to run.

**Result:** the best test build decodes 1.8 to 4.7% faster than line 2 in every group, with two counted starts each and identical answers. In a copying step (18 to 19 ms)
the difference is, in this order: expert slots, the read-ahead for copied text, the slots that are still missing, and the output head in two passes.

**Question:** changes that win in tests wait on their own branches. How much of what the best test build reaches does the candidate reach, group by group? The gap is
the measure of whether finished work arrives in the candidate; it is measured again for every new revision.

**One variable:** the build. Same node, image, client, prompts and order.

| Name | Build | Profile |
|---|---|---|
| `best` | the one-Spark test build 2, `445c3f4be4d` on `exp/2026-12-29-one-spark-test-build-2`, r12 image, its package and two tokenizer files mounted | its own: 5,904 slots, 563 for prompts, KV 1148313600 |
| `line2` | what the candidate becomes: `5476c4f6747` on `exp/2026-12-29-proven-for-candidate-91`, r12 image, its package and the two tokenizer files of its last vLLM patch mounted | its own `tp1.json`: 5,781 slots, 563 for prompts |
| `copied` | line 3 (`84301477269`) with copied text read ahead: `a657d55e901`, set up like `line2` | its own: 5,869 slots, KV 1148313600 |
| `head` | line 3 with the output head in two passes and locked host memory: `02867c9c9e5`, set up like `line2` | its own: 5,869 slots, KV 1148313600 |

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

**Kernels and waits** (`results/steps/`, 20 copying steps and 40 with one prose request, the same steps of the same answers): while copying, best is 16.5 ms a step faster than line 2, its kernels take 2.4 ms more
and the GPU waits 18.9 ms less. The recorded traces themselves (2 MB a start) are not in the repository.

**What was expected and did not hold:** that copying would recover only with copied text. It recovers by 3% in `head` too, through the slots.

**Uncertain:**
- The split is partly calculated. There was no start of plain line 3, and it assumes that the parts add up.
- One start each. In the counted starts copying repeated within 0.3%, the other groups of the short list within 0.6%; the split for one prose request is within that scatter, except the head's kernels.
- `copied` began with the drive at 45 C, the other three at 51 C.
- An earlier trace of best (`best-0`) came from a fresh start and is not comparable: fresh, it reads more a step while copying.

**Still open:**
- 5,904 slots in the candidate need 0.58 GiB more. The lowest free memory in the short starts was 4.30 GiB (`copied`), 4.59 (`head`) and 3.73 (best); with the full list best went down to 2.77 GiB.
- By commit id these are in none of the three other builds and were not measured alone: `a44688d3d80`, `b73c19f1394`, `2c7a7ae3682`, `dd400c54f34`, `47fc2b80e3b`.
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

**The last check of a candidate:** `HOLD=... END=2026-12-29T10:30:00Z ./closing.sh COMMIT` on a free node, about 100 minutes: the best test build and COMMIT, two starts each, the table, the steps, and
`accept.py`, which accepts only if no group is slower than best beyond the scatter of the starts and all 79 answers are the same. It needs one Spark's packed Engram files, r12's image (or COMMIT's own), 60 GiB of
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
