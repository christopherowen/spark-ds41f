# Handoff, 29 December 2026, 08:30 UTC: the first token of long prompts on one Spark

Nothing of this work runs on a dgx node, no hold is set and nothing waits to start. For somebody who knows nothing of it.

## State

| Change | Branch, commit | State |
| --- | --- | --- |
| Experts of the next layer are read during attention (`read-ahead`) | `exp/2026-12-29-read-ahead-in-attention-for-candidate-91`, `aae0007ffbc`, on rounds four to six (`ac488f6223c`) | one pair of boots good, second pair and unit tests on this commit missing |
| The last whole chunk takes the prompt's rest along | `exp/2026-12-29-long-last-chunk`, `4e5aa938d54` | unit tests passed on an earlier join, no boot |
| Read-ahead and the early dispatch of decode, for two Sparks; tests only | `exp/2026-12-29-read-ahead-and-dispatch`, `0cc22b238bb` | no test, no boot |
| Larger chunks beside running answers | `exp/2026-12-29-prompt-chunks-beside-answers`, this folder | replay and calculation; boot script written |
| Prompt gaps joined with the prompt's victims; the reader's lost reads | in rounds four to six | done, tests passed |

**Proven for the read-ahead,** one pair on dgx4, each side one boot, against `ccfd78ff9b5`:

- First token at 41,400 tokens 15.3 and 17.1% sooner (16.12 / 15.43 s against 19.05 / 18.61), at 138,400 tokens 8.0 and 7.6% (39.09 / 39.03 against 42.48 / 42.25). Up to 2,900 tokens level.
- All 14 answers the same. Lowest free memory 4.20 GiB, 4.17 without it.
- **Open:** decode after the long prompts was 0.5, 1.0, 0.7 and 0.4% slower. Where the change does nothing the spread is -1.4 to +0.8%, so it may be chance, but all four have the same sign.

## Next, in this order

**Before any start** look at `~/spark-hold.json` on the node and on dgx1, at `~/spark-request.json` on dgx1, and at the running containers. A hold or request with a candidate-91 name, whatever its number, means wait. On 29 December candidate-91 r20 had all four nodes
until about 10:30 UTC, and the nodes were to restart. Write `uptime -s` into the record; `on-node.sh` does.

1. **Second pair of the read-ahead,** dgx3 first in the plan (dgx2 also works), 17 minutes. From the Mac, in this checkout:

       bash experiments/2026-12-29-prompt-chunks-beside-answers/node/start.sh dgx3 pair

   It boots `ac488f6223c` without, then `aae0007ffbc` with the change, on the same node. **Compare only these two,** not a boot from before the node's restart. Then, with both `client.json` copied from `~/read-ahead/with-2` and `without-2`:

       python3 experiments/2026-12-29-prompt-chunks-beside-answers/node/compare-pair.py with-2/client.json without-2/client.json

   **What decides:** first token sooner at 41,400 and 138,400 tokens, equal answers (`boot.txt`), free memory above 2 GiB. If the loss in decode after long prompts is gone or within the spread, it goes in. If 0.4 to 1.0% stays, name the cause and write it down; it still goes in.
   Then fill "second pair" in the README of `2026-12-29-read-ahead-in-attention` and name the commit to merge. The closing comparison on `exp/2026-12-29-closing-best` (`1a5ad7611dd`) contains the read-ahead and waits for this result.
2. **Unit tests** on `aae0007ffbc` and `0cc22b238bb`, about 12 minutes, 12 GiB, no engine needed. On the node: `bash unit.sh HHMM` (`node/unit.sh` here; it makes its checkout in `~/long-last-chunk/repo` and wants the compiled kernels in `~/proven-tests/repo/cache/unit-work/tilelang`,
   on dgx3 `~/round-four/repo/cache/unit-work/tilelang`). For `4e5aa938d54` run the same list before its boot.
3. **The engine with other limits,** 20 minutes: `node/start.sh dgx3 limits`. It compares 128, 256 and 384 experts read ahead and "small", reading ahead from 1,024 rows without a plan. **What decides:** first token, equal answers, and the first tokens of the answer after the prompt (`parts`), since more slots are taken early.
   What wins becomes a branch of its own on top. The five-way test of copied rows (`exp/2026-12-29-copy-and-read-ahead`, `b512269b87e`) follows on the same node.
4. **Larger chunks beside answers,** about 25 minutes: `boot.sh` here. By calculation the largest gain of all: a 98,000-token prompt beside an answer starts about three times sooner. Rule in the README.
5. **Two Sparks,** dgx1 and dgx2, 30 minutes, time open: `HOLDER=NAME bash experiments/2026-12-29-read-ahead-in-attention/two.sh ~/read-ahead/two HHMM` on dgx1, checkout `~/read-ahead/repo` at `0cc22b238bb` on both. The engine is shared with the early dispatch: its switch `/tmp/host-gap` must say `today` on both nodes while the prompts run,
   then `ways.py URL OUT.json SECONDS CONTAINER SSH_TARGET:CONTAINER` for 600 to 900 s.
6. **Long last chunk,** about 28 minutes: `HOLDER=NAME bash experiments/2026-12-29-long-last-chunk/boot.sh DIRECTORY HHMM`, checkout `~/long-last-chunk/repo` at `4e5aa938d54`. Its README has the three conditions: equal answers for both cuts, the first 60 tokens apart, the longest wait of others.
7. Then pauses in layers 20 to 39 of the last chunk (calculated: longest gap 0.7 instead of 4.7 s, 0.8 s later first token), and the first long prompt after a start, which is about 2 s slower than the same later (41,227 tokens: 21.4 against 19.2 s). 0.7 s of that is explained by about 6 GB more read; the rest is not.

`node/on-node.sh`, `node/start.sh`, `boot.sh` and `beside.py` passed a syntax check only. The part of `on-node.sh` that claims and returns the node ran on dgx2.

## Three points from the review

1. **Chunks of 8,192 beside answers:** sized, see the README. The replay on the second recording writes `~/chunks-beside/a2.txt` on the storage machine.
2. **Early start of the experts in memory** (from 9 missing, from 16,384 rows; `SPLIT_MIN_ROWS`, `WAIT_FOR_EXPERTS` in `_run_prefill`):
   - By the source it does act on two Sparks: the experts run on the gathered rows, 16,384 in a full chunk. Not checked in a log.
   - On one Spark a lower limit gains little: outside attention the drive rests only 0.1 to 0.2 s in a prompt pass of 1,400 to 8,700 rows (from `2026-12-29-read-ahead-in-attention/runs/one-engine/layers.txt`). That is the most it can win there.
   - How often a layer misses 9 to 96 experts, on one and two Sparks: `replay/few_missing.py`, still running, result in `~/chunks-beside/few.txt`. Its times are calculated.
   - **Trap:** without a plan, the way in two parts also puts experts on probation (`_demote_excess_wave_slots`) that the way in one part keeps. A lower limit must not do that.
   - The early dispatch of decode does not touch `_run_prefill`, so the two join.
3. **Does the last chunk know that layers 20 to 39 serve the answer?** Yes, since the prompt's order of victims: the last chunk has no plan, so `_prompt_order` acts, with 128 rows for the later layers. The 8 rows of `exp/2026-12-29-prompt-victims-last-step` act there too. Read in the source, no run.
   Side question, `replay/nodemote.py`: without probation 1,800 rows come out level (`~/chunks-beside/nodemote.txt`; 4,000 and 12,000 rows still running).

## Not to be done, and why

- **No comparison across a restart** of a node, or with boots that read other expert files: files written just now read 8 to 9% faster.
- **No engine of one Spark on dgx1.** Release 1221 is not started again: the owner does not want it.
- **No start right after a stop:** wait for about 110 GiB available. Stop below 40 GiB of free disk.
- **Nothing that lets the GPU read ordinary memory or pages of a file.** `569d197ceb2`, `ca44cd5547e`, `493b8aaeda6` and `91605afb339` must not be in anything measured or merged.
- **No switches or settings in the branches for the candidate.** `variants.patch` and `switch.patch` are for tests only.
- **Chunks stay at multiples of 32,768,** apart from a small rest that joins the last whole chunk, because answers at temperature 0 must repeat.
- **Closed, not to be tried again:** layers 20 to 39 read ahead of the last pass; waiting for the device limit of the L2 cache.
- No rebase, no other engine's numbers in the record.

## Outside Git

- **storage:** `/home/swank/chunks-beside` (replays; `few.txt`, `nodemote.txt` and `a2.txt` are still being written, they end by themselves), `/home/swank/last-pass-replay`.
- **dgx1:** `~/two-fixes-unit`, `~/long-last-chunk`, `~/unit-long-last-chunk.sh`, `~/unit-long-last-chunk.log`, `~/unit-join.sh`, `~/unit-join.log`, `~/join.bundle`; in `/tmp`, lost with a restart: `two-fixes-node-unit.sh`, `two-fixes-unit.log`.
- **dgx2:** `~/read-ahead` (an aborted start, no result), `~/pair-dgx2.sh`, `~/pair-dgx2.log`.
- **dgx4:** `~/read-ahead` (first pair and the one engine, full logs), `~/long-last-chunk` (its cache belongs to root), `~/prompt-gaps/late-copies/probe`, `~/unit-long-last-chunk.sh`, `~/unit-long-last-chunk.log`.
- All of these can go once the read-ahead is merged. The results that count are in the experiment folders.
- **Mac:** nothing that is not also here.
