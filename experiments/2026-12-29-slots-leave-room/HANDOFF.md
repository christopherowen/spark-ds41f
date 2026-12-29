# Handoff: one Spark's memory, dispatch before wait, sixteen requests

Written 29 December 2026, 08:35 UTC, after an order to stop. Nothing of this work runs on a node, waits there, or holds one. All times UTC.

## State in one table

| Branch | What it is | State |
|---|---|---|
| `exp/2026-12-29-one-spark-memory`, on candidate-91 r19 (`60eac444d41`) | **The one to boot and to merge.** 58 more expert slots (5,927), the slots leave room for others, nothing comes back during the start, PyTorch's cache goes back when memory is low | host tests passed (1,392, 2 skipped, at `8ca6b984587`; only scripts and texts changed since); **no GPU test and no boot of this form yet** |
| `exp/2026-12-29-slots-leave-room` (`cb0605fadb0`) | the same without the return of PyTorch's cache; the fallback | host tests passed; an earlier form booted twice on `dgx1` |
| `exp/2026-12-29-dispatch-on-round-seven` | `one-spark-memory` plus the shared expert first, dispatch before wait and the repaired pair counts | host tests of the joined form passed (1,392, 2 skipped, at `813f46038f9`); its GPU tests have not run, only those of the parts alone (833 on `26336d968a7`); no boot |
| `exp/2026-12-29-sixteen-requests` | `one-spark-memory` plus two profiles, 8 and 16 requests at a time | no boot |

`exp/2026-12-29-room-and-cache-back`, `exp/2026-12-29-round-seven` (`03b3418d993`) and `exp/2026-12-29-cache-back-with-round-seven` are replaced by `one-spark-memory`. `exp/2026-12-29-closing-best` (`1a5ad7611dd`) contains it at
`4da892fabea`, whose engine code is the same.

## Proven, with its number

- **58 more slots, speed** (`dgx3`, no screen, one boot with 5,869 slots against two with 5,927): prose +0.6% with one request and +1.0 to 1.2% with four, code +0.8% and +1.4 to 2.3%. All 24 groups faster in both boots, 36 of 36 answers equal.
  Records: `../2026-12-29-memory-round-two/README.md`.
- **The 3.5 GiB line after long prompts** (`dgx1`, screen connected, boot `new-2`): 2.73 GiB at the lowest in the worst order, limit 2.6; 5,887 slots after 41,227 tokens, 5,856 after the full context; 21 of 21 answers equal.
- **Round seven without the repairs cannot start on a Spark with a screen** (`new-1`): stopped by the guard at 2.96 GiB, limit during a start 3.
- **1 GiB per compile process** on a node with a screen: 7.8 GiB at the lowest while 628 kernels compiled.

## Written, has not run

- `3e539f9470c`: the pool knows its start (`starting`), so the last slots get their memory only after it.
- `2039206d7da`: until the engine and the API server have grown by 440 MiB, the slots leave that much more (`PROCESSES_GROW`). It is there for the count after ten short prompts, which was 2.31 GiB in `new-2`.
- The return of PyTorch's cache (`_watch_cache`, `_give_cache_back`; `../2026-12-29-cache-back-when-low/README.md`). Its unit tests passed in earlier forms; no engine has ever run with it.

## Next runs, in this order

Before each: `~/spark-hold.json` and `~/spark-request.json` on the node **and** on `dgx1` (a foreign hold, any request, or a running container means wait; candidate-91 comes first, r20 had all four nodes until about 10:30 on 29 December). The
nodes were to be restarted after these records, so note `uptime -s` (the scripts write it down).

### 1. `one-spark-memory` on `dgx1`, about 20 minutes (this decides the merge)

`dgx1` because its screen makes it the worst case. HHMM (UTC) is the time by which it must be over: 35 minutes from now.

    cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-one-spark-memory && mkdir -p ~/slots-leave-room
    for f in visit hold; do git show FETCH_HEAD:experiments/2026-12-29-slots-leave-room/$f.sh > ~/slots-leave-room/$f.sh; done
    mv ~/slots-leave-room/tests ~/slots-leave-room/tests-2; mv ~/slots-leave-room/visit.txt ~/slots-leave-room/visit-2.txt
    bash ~/slots-leave-room/hold.sh take one-spark-memory HHMM
    SEED=~/projects/spark-ds41f/cache/spark-ds41f/jit/tilelang setsid -f bash ~/slots-leave-room/visit.sh one-spark-memory HHMM > ~/slots-leave-room/visit.txt 2>&1 < /dev/null
    # at the end, also after a failure:
    bash ~/slots-leave-room/hold.sh drop one-spark-memory

It runs the unit tests (4 minutes), then boot `new-3` in the worst order (`worst.py`). Results: `~/slots-leave-room/visit.txt` and `~/slots-leave-room/runs/new-3`.

**It may be merged if** the unit tests pass, every value of `lowest_gib` in `worst.txt` is 2.6 or more, above all in the groups `count-rising`, `count-worst`, `count-after` and `count-lengths`, and the answers (`sha`) are those of
`results/dgx1/new-2/worst.json`. Please also write down:

- the start's lowest value (`start-numbers.txt`): expected several GiB instead of 3.43 (7 to 8 if the start has to compile its kernels). It must stay well above 3, where the guard ends a start;
- when the slots come back (`_take_memory_back` in `engine.log`): expected in the fourth small step of the first requests, not before the server is ready; and the sizes of both processes at each point (`points` in `worst.json`);
- the slots after 41,227 tokens: expected about 5,887 beside the screen. Without one, by calculation, all 5,927 until the full context and about 5,894 after it;
- the lines "PyTorch's cache gave": how many, MiB and ms. Calculated cost 0.9 to 4.3 ms each, at most one for each prompt step.

**If it fails:**

- *a unit test or the return of the cache fails:* boot the slots alone directly behind it, 14 minutes: the same start with `BRANCH=exp/2026-12-29-slots-leave-room` before it and `count rising long full worst` after HHMM. If all counts are at 2.6 or more, that branch goes in without the return.
- *only a count is below 2.6:* do not lower `MEMORY_MARGIN` to make it fit. Take the process sizes and PyTorch's `reserved` at that moment (`memory-*.txt`) and find out which part of the sum was too small, as the table of `new-2` in the README does.
- *the slots come back during the start:* then `resume_first_fill` is called too early or `finalize_allocation` does not allocate; look there first.

### 2. Unit tests of `dispatch-on-round-seven`, `dgx1` or any free node, 5 to 8 minutes

    cd ~/proven-tests/repo && git fetch -q origin exp/2026-12-29-dispatch-on-round-seven && git checkout -q --detach FETCH_HEAD
    SHARED= bash experiments/2026-12-29-dispatch-before-wait/tests.sh ~/proven-tests/joined 600

It has to end with "all passed". `SHARED=` (empty) is on purpose. Free node: no engine, 64 KiB pages.

### 3. One-Spark boot of `dispatch-on-round-seven`, 22 minutes, a node without a screen that has one Spark's packed Engram files

    git clone -q --shared ~/projects/spark-ds41f ~/dispatch-before-wait/repo   # once; set its origin to that of ~/projects/spark-ds41f
    cd ~/dispatch-before-wait/repo && git fetch -q origin exp/2026-12-29-dispatch-on-round-seven && git checkout -q --detach FETCH_HEAD
    HOLDER=NAME bash experiments/2026-12-29-dispatch-before-wait/boot.sh ~/dispatch-before-wait/one HHMM      # NAME: a word in this node's hold

**Limits:** every answer equal in every run, otherwise it does not go in. It stays if a step gets shorter with one request or with four and neither gets longer. Expected 2.5 to 3.0 ms a step with one request, 1.3 with four. If dispatch before wait fails and the shared expert
alone passes (`shared` in `ways.py`), that goes in alone: `exp/2026-12-29-shared-expert-before-routes` (`75e82c8d8b9`).

**Two Sparks** (`dgx1` and `dgx2`, 30 minutes): `ways.py` in the shared engine of `exp/2026-12-29-read-ahead-and-dispatch` (`0cc22b238bb`, contains this change; read, not run). Expected 3.5 to 4 of 53 ms, 7%: the largest gain here.

### 4. Sixteen requests, 80 minutes, a node without a screen (`dgx2` has the Engram files; 602 GB were free on 29 December, 190 of them then used by a drive test)

    mkdir -p ~/sixteen-requests && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-sixteen-requests
    git show FETCH_HEAD:experiments/2026-12-29-sixteen-requests/visit.sh > ~/sixteen-requests/visit.sh
    setsid -f bash ~/sixteen-requests/visit.sh NAME HHMM > ~/sixteen-requests/visit.txt 2>&1 < /dev/null

**Limits:** 16 comes in if one and four requests are not slower in both boots, the answers are equal, memory stays at 2.6 GiB or more, and all 5,927 slots have their memory in both arms. If only eight requests or more are slower, the numbers go to the owner. Compare the drive's
read speed of the first boot with earlier ones: large writes before it slow it down.

### 5. One more boot with 5,869 slots (12 minutes, `dgx3`), for the rule of two boots each

`../2026-12-29-memory-round-two/visit.sh` with an `old-*` name; its head explains it. Only the speed of the 58 slots needs it, not the memory.

## Not to be done

- **Do not boot or merge** `03b3418d993`, `8f35944eaf3`, `6eddce88119`, `5b92ace50e1` or `8db12734f1b`: in all of them the slots come back during the start. `served` in the last ones does not recognise the warm-up, because its mixed steps run under registered requests.
- **Do not add another 260 MiB for the API server:** `COUNT_TAKES` contains what it keeps of its first count.
- **Do not let steps below 1,024 rows borrow from the slots:** 5% or more of a follow-up turn's first token.
- **Do not put files into the node's checkout** `~/memory-round-two/repo`: the start then refuses.
- **Do not run two host tests at once** in `~/proven-host/repo` on `storage`: the second switches the checkout under the first. The run of `1bada99ab9d` is invalid for that reason.
- **No settings under /proc or /sys** (the owner wants changes in code only), no release 1221, and `ways.patch` is for measuring only.

## Open ideas

- **The API server gives back what its first long count leaves** (`malloc_trim` after a long text): 260 MiB, 17 slots.
- **A smaller line once the cache's return works:** `SHORT_PROMPTS_KEEP` (620 MiB) could fall to the most that one short prompt takes, about 220 MiB: up to 26 slots where memory is short. First read the returns in the log of `new-3`.
- **The engine's own memory after a full context:** it grows from 2,337 to 2,813 MiB and stays there: 31 slots.
- **The driver's programs:** 293 MiB come with the first ten short prompts; loading them in the start would make the size known earlier. No slots gained.
- **The configured slot count as a ceiling only:** the pool already runs with 71 of 5,927 slots without memory, so one number could serve nodes with and without a screen.
- **4 KiB pages (`tp1-4k`):** up to 88 slots more by an earlier calculation; r19 has changed that count since (5,560), so calculate again.

## Files outside Git

- **`dgx1`:** `~/slots-leave-room` (both boots with their whole engine logs, `runs/new-1`, `runs/new-2`; `third.sh`, `joined.sh` and `own-hold.sh` are leftovers and must not be started), `~/memory-round-two/repo` (the checkout that the profile names, with compiled kernels in `cache/cold`),
  `~/proven-tests`, `~/display-reserve`; the failed start's log is in `~/memory-round-two/repo/results/private/failed-starts/20261229T074752Z-g2nmwuf6`.
- **`dgx2`:** `~/proven-tests`, `~/display-reserve`. **`dgx3`:** `~/memory-round-two` (boots `new-1`, `new-2`, `old-2`). **`dgx4`:** `~/proven-tests` (its kernel cache was promised to other work: ask before deleting), `~/memory-round-two`.
- **`storage`:** `~/proven-host` (host tests: `bash next.sh BRANCH`, results in `host-next.log` and `unittest.log`; both runs of 29 December have finished), `~/read-write-halves`.
- **Mac:** the checkout `/Users/christopherowen/projects/spark-ds41f/worktrees/slots-in-the-fast-half`, clean. Everything that matters from its scratch folder is in `results/`.

All of these folders can go once steps 1 to 5 are done, except what is marked.
