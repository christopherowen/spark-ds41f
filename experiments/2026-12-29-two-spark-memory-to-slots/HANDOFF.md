# Handoff, 29 December 2026, 08:35 UTC

Two pieces of work are written and pushed, and neither has run in an engine. Nothing of them runs or waits on a dgx node.

| Work | Branch | Commit | Next step |
|---|---|---|---|
| **A. More expert slots on two Sparks** | `exp/2026-12-29-two-spark-memory-to-slots` | package and sizes `77d7b95e6e8`, later commits only text | unit tests in the image, then the boots below |
| Scripts for A's boots: A, plus the tools of the pair's window | `exp/2026-12-29-two-spark-memory-to-slots-boots` | its tip | for tests only, do not merge into the candidate |
| **B. The API server gives its memory back** | `exp/2026-12-29-api-memory-back` | `9eb62d504b2` | vLLM's test of patch 0062, then one boot on one Spark |

A holds candidate-91 r19 (`60eac444d41`). B stands on `691166b5d36`, which r19 holds.

## A. More expert slots on two Sparks

Two Sparks keep 10,240 of 15,360 half experts in memory and read the rest from the drive. The branch makes it 10,900.

- **Four parts, one commit each, 240 slots:** position tables (`6ab7eff37a6`), copies of the GPU programs (`367db59a921`), graphs of LoRA requests (`6e70bcac28d`), a smaller KV pool that holds the same conversations (`e9dc1ccddf2`). They acted on one Spark only. `README.md` has the figures.
- **A fifth commit, 420 slots (`4ba53e37702`):** memory that was never used. In the boot `plan-1` of 29 December at least 7.31 GiB stayed available on dgx1 and 9.23 on dgx2, start included. That boot had no full context, and it was before the restart of the nodes.

### State

| | |
|---|---|
| Repository tests | 1,393 passed at `f732fcbf0` on `storage`; after it only this folder changed |
| Release list | 349 files, 0 problems |
| `window.sh` | tried with stand-ins for `ssh`, `docker` and the boot; `setup.sh`, `boot.sh` and `after.py` have never run |
| Simulation of more slots | only 10,240 is done, and it repeats the earlier reference; the others run, see "Files outside Git" |
| Unit tests in the image | **not run** |
| Boots | **none**; every gain in memory or speed is arithmetic |

### Unit tests first

On one free dgx node, in a checkout of the branch, a few minutes, with the GPU:

    IMAGE=spark-ds41f:exp-candidate-91-r19 CPUS=0-4,10-14 MEMORY=12g bash experiments/2026-12-29-proven-for-candidate-91/unit.sh ~/two-spark-slots-units HEAD \
        tests/model_executor/model_loader/test_position_table.py tests/v1/worker/test_program_copies.py tests/models/test_deepseek_v4_1_lora.py tests/test_cluster_features.py

### The boots

dgx1 and dgx2 together, about 20 minutes a boot. Pair eviction for two Sparks shares the base, as agreed with those who work on it: six boots, about two hours. Without it, four boots in 80 to 90 minutes.

From the Mac, with END in UTC and COMMIT the full hash of the boots branch's tip:

    b=origin/exp/2026-12-29-two-spark-memory-to-slots-boots d=experiments/2026-12-29-two-spark-memory-to-slots END=2026-12-29T16:00:00Z
    git fetch origin; COMMIT=$(git rev-parse $b)
    for n in dgx1 dgx2; do git show "${b}:$d/hold.py" | ssh $n python3 - take $END; done
    git show "${b}:$d/setup.sh" | ssh dgx1 'cat > ~/two-spark-slots-setup.sh'
    ssh dgx1 bash two-spark-slots-setup.sh $COMMIT
    ssh dgx1 "cd ~/projects/two-spark-slots && nohup bash $d/window.sh $COMMIT $END > ~/two-spark-slots-window.log 2>&1 < /dev/null &"

- **Six boots** (the default): `base-1 pairs-1 slots-1 slots-2 pairs-2 base-2`. **Four:** put `ARMS="base-1 slots-1 slots-2 base-2"` before `bash`.
- **`base`** is r19 with 10,240 slots, **`slots`** this branch with 10,900, **`pairs`** the package of `6f0afd828c3` (`exp/2026-12-29-pair-eviction-for-candidate-91`) with the sizes of `base`.
- Results: `~/two-spark-slots-out` on dgx1. `touch ~/two-spark-slots-out/stop` ends the window after the running boot. The script releases both holds itself, except where a container still runs.
- If a hold is taken on one node and refused on the other, release the first: the same line with `release` instead of `take $END`.

**If the base becomes r20 or later:** merge it into this branch, into the boots branch and into the pairs branch, use those commits, set `BASE=` to the candidate's commit, and change the hash of `pairs` in `window.sh`. Otherwise the arms differ by the candidate's code too.

### How the slot count is decided

1. **At least 2.6 GiB must stay available on both nodes at every moment:** while starting, after three `/tokenize` of a million tokens, with a full context, and on dgx1 with its screen. Read `head.guard` and `peer.guard` (every 10 ms), `summary.txt`, `memory.txt` and `memory-after.txt` of each boot.
2. Take the lowest value of both `slots` boots on the worse node. The final count is 10,900 plus (lowest − 2.6 GiB) / 8.512 MiB, rounded down; it is less than 10,900 if the value is below 2.6. Both ranks need the same number.
3. `window.sh` starts `slots` only if `base-1` left enough by calculation (`room.py`), because the nodes were restarted after the figures above.
4. The number stands in `experiments/2026-12-27-candidate-91/tp2-direct.json`, `tp2-switched.json` and `slots.json` here. After a change boot once more.

It goes in if the answers equal those of `base`, as far as two `base` boots equal each other, decode or first tokens gain in both boots, and nothing is slower beyond the spread. If `ultra` answers are slower beyond the spread, take out `6e70bcac28d`.

### Together with pair eviction

- Both merge without a conflict (tried with `git merge-tree`). Both save reads from the drive, so **their gains do not add up**; if both pass, boot them once together.
- Pair eviction passes if the mean of both `pairs` boots is faster than `base` over all decode groups, no group is slower in both, and first tokens after long prompts are not later in both. Its record belongs on its own branch. It needs `head.log` and `peer.log` whole.
- If time runs short, `pairs-2` falls away before `base-2`.

### For the merge

The package and two profiles change, so the lock command has to run again: `bin/spark --cluster-config experiments/2026-12-27-candidate-91/tp4.json build prepare --lock`. No new vLLM patch.

## B. The API server gives its memory back

After a request of 256 KiB or more the server returns its free memory to Linux and empties the lists of its own CPUs. The record is `experiments/2026-12-29-api-memory-back/README.md` on its branch.

- **Measured on dgx2 without an engine, one run each:** after three texts of 982,515 tokens the server holds 980 MiB instead of 1,287, and 32 MiB instead of 311 lie on its CPUs' lists. Encoding takes the same time. `/health` waits 6 ms at most.
- **Passed:** 17 package tests; the release list, 351 files; with the lock command on a throwaway copy, doctor for all 14 profiles and 29 tests.
- **Not run, 1:** vLLM's own test with patches 0061 and 0062, about a minute, on any dgx node that has the image `spark-ds41f:exp-candidate-91-r12` and times nothing. In a checkout of the branch: `bash experiments/2026-12-29-api-memory-back/test.sh ~/patch-0062.txt`
- **Not run, 2:** one boot on one Spark with a full context after `/tokenize` of a million tokens. It was planned for 17:00 UTC, together with the engine's half of the same repair, which is separate work (queue in `exp/2026-12-29-changes-by-shape`). By calculation about 400 MiB more stay available.
- Then bring its README up to date. **For the merge:** vLLM's patch list changes (62 patches), so the lock command and a new image are needed.

## What must not be done

- **Start nothing on a node with a foreign hold or any request file,** on the node itself or on dgx1. At 08:21 UTC candidate-91-r20 took all four nodes until about 10:30. Wait for no particular name: r19 became r20.
- **No timing across a restart.** All boots of a comparison run after the same one.
- **No unit test, copy or build on a node that is timing.**
- **GLP and low-latency requests on two Sparks keep their own graphs.** With LoRA graphs they would lose the direct way over the network.
- **Reading experts in idle times stays with one Spark** (`worker/mixin.py`). With several nodes every rank must hold the same experts.
- **Do not lower the memory guard,** and do not raise the slots from arithmetic alone.
- **`exp/2026-12-29-rounds-four-to-six` is closed** at `691166b5d36`. `exp/2026-12-29-window-blocks-on-proven` was replaced; do not merge it.
- **No new switch, no pushes from a node, no tests or builds on the Mac. Release 1221 is not started again.**

## Leads, not started

- One full context needs about 4,718 of the KV pool's 10,829 blocks. About 1.3 GiB more could become slots, at the price of conversations kept in memory.
- dgx2 has about 1.9 GiB more to spare than dgx1, which no slot can use while both ranks need the same number.
- `tp3-triangle-4k` could gain about 1.0 GiB of headroom, by calculation (`README.md`, "Cluster shapes").
- Parked: `exp/2026-12-29-prepare-next-turn` (`1154f140b0e`) and `exp/2026-12-29-continued-turns-one-boot` (`6178a61ae7f`).

## Files outside Git

| Where | What | Keep? |
|---|---|---|
| `storage:~/short-tests/slots/` | the simulation: `COUNT-rec-base.txt`, `COUNT-rec-a2.txt` for 10240, 10480, 10900, 10660, 11100, 10324 slots. Started at 08:10 UTC, about 14 minutes a count; `done.txt` says `ALL` at the end, at about 09:35. Each group shows missing experts of the first step / of each later step. | until its figures are in `README.md` |
| `storage:~/replay-prompt-victims`, `storage:/tmp/draft-price-replay` | **others' folders** that the simulation reads | do not remove before `ALL` |
| `storage:~/short-tests/` | the worktree `tip` with its `.work`, test logs, tar files, 3.9 GB | can go after the simulation, with `git worktree remove` |
| `dgx1:~/window-and-memory`, `dgx1:~/proven-first-boot`, `dgx3:~/round-four` | finished boots; the small results are in Git. Each has a worktree `repo`. | can go |
| `dgx2:~/shared-kv-blocks` | 54 MB of raw logs | may stay |
| `dgx4:~/prompt-against-decode` | finished work | can go |
| `dgx4:~/round-four` | `out` belongs to other work | leave `out` |
| Mac, `worktrees/shared-kv-blocks-no-memory` and `worktrees/offload-test-context` | the checkouts of A and of its boots branch, clean | stay |

Remove folders on a node only while nothing is timed there and nobody holds it, and look for uncommitted work first.
