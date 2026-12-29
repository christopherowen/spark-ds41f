# Handoff, 29 December 2026, about 08:45 UTC

For somebody who knows none of this. Five pieces of work on one and two Sparks, what is proven, what has not run, and the next command of each. No container, hold or watcher of this work runs on a node. One replay runs on `storage` (part 2).

**Order of value: 1. the recording for the hold. 2. The four boots of the pair counts. 3. The pair eviction's two-Spark window. 4. The two-Spark draft price. 5. The head on several Sparks.**

## Rules that hold for all of it

- Look for a hold (`~/spark-hold.json`) and a request (`~/spark-request.json`) on the node and on dgx1 before every start. On 29 December candidate-91 r20 had all four nodes, expected until 10:30 UTC. Take a node only for the length of one run, with an own hold: `tools/ownhold.py HOLDER END WHY`.
- The nodes were to be restarted that day. Write `uptime -s` into each record and compare no boots across a restart. `/tmp` on a node is then empty.
- After stopping an engine wait until about 110 GiB are available. A start on top of a dying engine has taken a node down.
- Do not start release 1221 again, and do not end a window with `window close`, which starts it: remove the own hold.
- No tests or builds on the Mac. No tests, copies or searches on a node while a timed boot runs there.
- A failed boot or test ends the set. Find its cause before the next start.
- Every change keeps its own branch, also after it is merged. No rebasing. No switch that is off by default.

## 1. The hold of the step before (one Spark)

**What.** A decode step that misses experts evicted some that the step before had used and the next one reads again. The hold evicts those last. Code `14f628b43bd` on `exp/2026-12-29-hold-last-step-for-candidate-91`, record there (`91e6ca79e9a`).

**Known, by replay only:** two copying requests at once +15.7%, four +0.7%, eight with code about 1% (2.4% is an upper value), all others 0. **Not run:** its unit tests, the recording, any boot.

**Next: the recording.** Behind any one-Spark start that runs anyway, with the draft price of 0.20 and the prompt's rule from 33 rows on (`prefill_protect_rows` 32). Check both in the profile first. On the node:

```
git archive 5e6d9141d86 experiments/2026-12-29-hold-boots/evictions | tar -x -C SOMEWHERE
SOMEWHERE/experiments/2026-12-29-hold-boots/evictions/record.sh http://127.0.0.1:PORT FOLDER CONTAINER
```

- About three minutes, at most 390 s for the questions. It needs `sudo -n`, `docker exec --privileged`, a writable mount at `/cache/ds41_kv_nvme` and the line `EngineCore pid=` in the container's log.
- Its client (`evictions/client.py`) asks eight new questions with code, two pairs of copies and four copies. It only reads the pool, puts the engine's methods back and deletes its own files. Run it behind counted requests, never before them.
- It worked if the output says `recorder inside the engine: exit 0`, `recorder: ok` and `no faults in the recorder`. It has run against a stand-in for the pool only, never in an engine.
- Results: `hold-evictions.tsv`, `.json`, `.txt` in FOLDER. Read the last column of the text file for `copy-two`.
- It was planned behind a start of `exp/2026-12-29-record-drafts` (`157b4c80342`), which records drafts and wants a start of its own on dgx1; both fit into one, this one first.

**What decides** (`README.md`, written before the recording). `copy-two` reads about 640 experts a step, and the replay saves about 90 of them. In the recording:

| Saved in `copy-two` | Experts a step | Then |
|---|---:|---|
| 8% or more | about 50 or more | the four boots run |
| 4 to 8% | about 25 to 50 | they run only if experts read ahead explain the rest |
| below 4% | below 25 | the hold is off |

**Then:** `tools/hold-units.sh` (about five minutes; it uses `tools/units2.sh` as dgx2's `~/one-spark-work/units2.sh` and the checkout `~/projects/two-spark-window`), then the four boots, twenty minutes each, with the commands and the five limits in `README.md`.
**Open:** copied text read ahead is in the later rounds and may take part of the gain. The boots must answer that too.

## 2. The draft price

**One Spark: done.** A fixed 0.20 a row (`exp/2026-12-29-draft-price-for-candidate-91`, `8168820efe9`), proven in boots: 2.5% less time for the whole set on the older stack, and +1.5% prose, +1.9% code with one request on candidate-91's.
**Closed by replay, do not reopen without new data:** 0.15; 0.25 and 0.30; a higher price for wide steps. Figures and the measured time of a step are in that README, "Other prices".

**Two Sparks: unfinished.** `exp/2026-12-29-draft-price-two-sparks` (`3cbb6b281c6`), its README has the question, first figures and next steps. One Spark's 0.20 looks wrong there. The one lead is the limit of the cutoff, `BATCH_CUTOFF_CAP`: +1.6% with eight code requests without it, one order only.
**Four Sparks:** nothing replayed. All experts are in memory there, so the price of the drive does not apply; only that limit would act.

**The replay that still runs:** `storage:/tmp/draft-price-replay/run2.sh`, output `out-2`, log `run2.txt` ("ALL DONE" at the end). It decides whether two Sparks get another price or limit. When it ends, a waiting copy puts `out-2` and the log into the lasting folder below.

**Making the replays run again.** Everything but the Python environment is in `storage:~/spark-ds41f-recordings/2026-12-29-draft-price-replay` (100 MB). The scripts expect it at `/tmp/draft-price-replay`:

```
rsync -a ~/spark-ds41f-recordings/2026-12-29-draft-price-replay/ /tmp/draft-price-replay/
python3 -m venv /tmp/draft-price-replay/venv        # Python 3.14.4
/tmp/draft-price-replay/venv/bin/pip install numpy==2.5.5 numba==0.68.1 llvmlite==0.50.0
cd /tmp/draft-price-replay && ./py look.py out-l    # prints the table of one Spark's prices; look.py out-2 today for two Sparks
```

## 3. The head in two halves on two to four Sparks

**One Spark: done.** The head is read as 4 bits of all rows, then 4 more of those that can still win. In round six (`exp/2026-12-29-two-pass-head-on-round-five`), about 1.3 of 142 ms a step at 5 to 8 rows, from the marks of one boot. It does not act on more Sparks: `reads_halves` asks for one rank that holds the whole head, because a rank does not know the best score of the others.

**The idea.** It need not know. Each rank sends its own best token, so its own best score is a valid limit for its own rows. A lower limit only leaves more rows for the second pass. By size it would be about 0.7 ms a step on two Sparks and 0.35 on four, about 1%, if few rows stay.

**What is known.** `experiments/2026-12-22-head-screen-4bit` counted this on four Sparks with one norm a row: 24,000 to 31,000 of a rank's 32,320 rows stayed, so nothing was won. The better bound came later (four groups of 256 fitted directions): on the whole head it leaves 14,436 of 129,280 rows
instead of 48,664 at 5 to 8 rows. **The rank's own best with the better bound has never been counted.** No code is written.

**Next, on a node without other work:**

1. Inputs: dgx2 `~/know-the-next-step-out/data`: `target.npy` (the model's last state of each position), `state.npy` (the drafter's, seven a position), both as the bits of BF16, and `steps.npz`. Copy them and leave the folder: other work uses it. The head's weights are in the checkpoint on the nodes; `storage` has none.
2. Count with `count2.py` of `exp/2026-12-28-two-pass-head` as the start: the head cut into 2, 3 and 4 parts, rows left with the rank's own best and with the best of all, for the target's rows and the drafter's.
3. If too many stay: take the score of the row before or the drafter's as a guess of the limit, and check it afterwards.
4. Then the kernels' time on a part (`bench.py`, `bench_drafter.py` there) and the memory of the second table. No boot before that.

## 4. Later pair counts (one Spark)

The pairs of experts are counted behind a layer's launch and not before it; the choice of experts is the same. Code `cb050333893`, record `exp/2026-12-29-pair-counts-on-round-six` (`f24a1f721eb`). Unit tests passed. **Not run:** the four boots, ready on `exp/2026-12-29-pair-count-boots` (`6e7e3550cb0`), planned for dgx3:

```
PLAN=1 experiments/2026-12-29-pair-count-boots/boots.sh ~/pair-count-out HOLDER END base-1
experiments/2026-12-29-pair-count-boots/boots.sh ~/pair-count-out HOLDER END
```

It needs a clean checkout of that branch at `~/projects/draft-price`; whether dgx3 has one is not known. Expected 0.3 to 0.4%, too small for tokens a second. Equal answers and `before_launch` in `pool-times.txt` decide; the rule is in its README.

## 5. Pair eviction on two Sparks

`exp/2026-12-29-pair-eviction-for-candidate-91` (`6f0afd828c3`), unit tests passed. Boots on the older stack are in `exp/2026-12-29-two-spark-test-build` (`fd6f05fa4b6`), `experiments/2026-12-29-two-spark-window`. **Not run:** the shared window on dgx1 and dgx2, planned from about 13:30 UTC: base-1, pairs-1, slots-1, slots-2, pairs-2, base-2.
It goes in if the mean of both `pairs` boots is faster than `base` over all decode groups, no group is slower in both, the first token after long prompts is not later in both, and answers differ only as they do between the two base boots.
After it: 32K chunks for long prompts (`chunks.sh END HOLDER` in the window's folder).

## Files outside Git

| Where | What |
|---|---|
| `storage:~/spark-ds41f-recordings/2026-12-29-draft-price-replay` | Replays, their data and results; `from-the-mac` has the engine's recording behind the formula of a step's time |
| `storage:~/spark-ds41f-recordings/2026-12-28-pair-counts-by-row`, `2026-12-28-read-two-layers-ahead` | Recorded boots of one Spark |
| `storage:/tmp/draft-price-replay`, `/tmp/start-checks-package` | Working copies; can go once the replay has ended. Another study's replays use the first one's `venv` |
| dgx1 | `~/two-spark-out`, `~/two-spark-out-no-lock-refused`, `~/two-spark-*.txt`, `~/projects/two-spark-window` (at `fd3167d80`), `~/plan-units*`, `~/pair-units*`, `~/one-spark-work`, `~/four-spark-start`, `~/pdl-again*` |
| dgx2 | The same kinds, and `~/gap.sh`, `~/gap.txt`, `~/one-early.*`, `~/head-units`, `~/head-one`, `~/seven-units`, `~/pairs-units*`, `~/hold-units.sh`, `~/ownhold.py`; checkout at `8705c1247` |
| dgx3 | `~/four-spark-start` |
| dgx4 | `~/four-spark-start`, `~/draft-price-*`, `~/projects/draft-price` (at `2534be485`) |

The node folders are results and working files whose figures are in the records. They can be removed when parts 1, 4 and 5 are done, not before.
