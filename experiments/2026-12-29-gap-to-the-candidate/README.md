# How far is the candidate behind the best build measured?

Status: running on 29 December 2026, no result yet. Nothing promoted.

**Question:** changes that win in tests wait on their own branches. How much of what the best test build reaches does the candidate reach, group by group? The gap is
the measure of whether finished work arrives in the candidate; it is measured again for every new revision.

**One variable:** the build. Same node, image, client, prompts and order.

| Name | Build | Profile |
|---|---|---|
| `best` | the one-Spark test build 2, `exp/2026-12-29-one-spark-test-build-2`, r12 image, its package and two tokenizer files mounted | its own: 5,904 slots, 563 for prompts, KV 1148313600 |
| `line2` | what the candidate becomes: `5476c4f6747` on `exp/2026-12-29-proven-for-candidate-91`, r12 image, its package and the two tokenizer files of its last vLLM patch mounted | its own `tp1.json`: 5,781 slots, 563 for prompts |
| `r16` | candidate-91 r16: r12 image, package of `3e4970b73d0` mounted. Between r12 and r16 the lock differs only in the digest of `spark_ds41` | its own `tp1.json`; a single boot, if time is left |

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

**Which change does it:** arms named `NAME-p1` run only one, eight and copying requests (`client.py ... parts`, about 8 minutes), with the same history in every build. With `ln -s $PWD/steps_trace.sh $W/after-NAME-p1.sh`
they also record every kernel of the same 20 copying steps; `steps_report.py FOLDER_A FOLDER_B copy` lists the difference kernel by kernel, and the waits.

For the next revision: `./build.sh NAME COMMIT`, two arms of it, and the same two last lines. `build.sh` refuses an image whose other sources are not those of the
commit's lock. The answers' texts and hashes are in `out/ARM/client.json`.

**Requests** (`client.py`): temperature 0, thinking off, three seconds without a request before each group. Six short prompts after the start; 8 prose and 8 code requests alone;
two groups of four and one of eight, prose and code; prompts of 2,000, 8,000, 32,000 and 120,000 tokens; three conversations of three turns; four texts to copy or edit.
Fixed groups go on to 256 tokens (128 after long prompts), past the end of the answer where it is shorter.

## Cluster shapes

One Spark. The client and the prompts fit any shape; `build.sh` writes a one-node profile.
