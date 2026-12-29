# Two Sparks: everything that waits for them, in one window

**State: prepared, not run.** This branch (`exp/2026-12-29-two-spark-test-build`) is for tests only; each change has a branch and a record of its own.

- **Nodes:** dgx1 and dgx2 on their direct link (`tp2-direct`), 64 KiB pages, on 29 December 2026 from about 03:15 to 07:30 UTC.
- **Base commit:** `5a3b86bea1e`, candidate-91 r15 with the locked host memory. Image `spark-ds41f:exp-candidate-91-r15-locked` for every arm; no two-Spark boot without it.
- **Every arm mounts its own `spark_ds41`** over the image's, the base too. `arm.sh` checks on both nodes that the engine runs the arm's files and settings.

## Arms

| Arm | Package | `pair_eviction` | `prefill_next_use` |
|---|---|---|---|
| `base` | `5a3b86bea1e` | - | - |
| `all` | this branch | on | on |
| `gains` | `0b865a29d40`, the tip of `exp/2026-12-29-proven-for-candidate-91`: r15 with the decode gains, and the even misses of long prompts, which do nothing without `prefill_next_use` | - | - |
| `no-pairs` | this branch | off | on |
| `no-plan` | this branch | on | off |

What `all` has more than `base`:

| Change | Commit |
|---|---|
| Decode gains: experts in memory start first, the first read before its slot is chosen, rejected drafts' experts are kept | `9e6aa4fc667` |
| Pair counts by row and request, longer counts, the idle time's reads, and what a prompt evicts | `8262b18c686` |
| The hold with the share of the window, one eviction rule beside prompts, pair weights by rows, wide steps by the answers' rule | `f015b1dd696` |
| The plan for long prompts, as r15 has it for one Spark: only the setting. The other order of the last chunk (`42804f6b4a7`, the arm `last` of its record) is not in it | `exp/2026-12-28-two-spark-prompt-plan` |
| Expert tiles from 205, 568 and 1,280 rows: only the limits by rows | from `baec2492a8f` |
| Window blocks shared by layers, ends of conversations on the drive | `7c5b8fb938d` |

**Not merged as a whole: `baec2492a8f`.** Its branch also carries the freed memory of `569d197ceb2`, which is not to be used with 64 KiB pages. The tests of the limits came along. Two pointers of the
fused expert kernel stay without `__restrict__`, as in r15.

## Order

`base-1 gains-1 all-1 all-2 gains-2 base-2 no-pairs-1 no-plan-1`. Both comparisons share the boots of `base`, and a drift of the nodes hits every arm alike. If fewer than 112 minutes are left after the
unit tests, only `base-1 gains-1 gains-2 base-2`, because the decode gains wait for this window to go into candidate-91. The last two arms have one boot each and no spread: a hint at what a part does, not
a result.

## What is measured

`client.py`, about nine minutes a boot, everything at temperature 0 and without saved prompts:

- decode with one, four and eight requests, and with two copies beside two answers;
- first token of prompts of about 300, 1,500 and 4,000 tokens (four each), 16,000, 40,000 and 100,000 (two each), after a short chat each. 40,000 is there because the plan's record expects prompts of that
  length to lose: its last chunk finds fewer experts of layers 20 to 39 in memory;
- four short code questions at once, four times: the case in which a simulation of the pair counts misses more experts in the first step;
- reads of both nodes, by request;
- the first four questions once more at the end;
- when every piece of an answer arrives. With the reads of both nodes this gives the time of a step by its rows and missing experts, which two Sparks have no formula for yet.

**Both ranks:** the engine has no comparison of the two ranks, and only the first one answers. If they computed different tokens, their expert sums would no longer belong together and answers would change.
So the check is indirect: the same question has to get the same answer, twice in a boot and in all boots.

## Rules, set before the first boot

1. The unit tests of this branch pass in the image. Otherwise nothing boots. Any boot that fails ends the window.
2. Every question gets the same answer twice in each boot, and the same in every arm, except where the two boots of `base` differ.
3. `gains` against `base` decides about the decode gains on two Sparks: no kind of answer slower in both boots than both of `base`. Then they are proven there too.
4. `all` against `base`, kind by kind. Better in both boots than both of `base`: a gain. Worse in both: the change that acts there is found with `no-pairs`, `no-plan` or a later window, and `all` is not
   recommended before that. In between: open.
5. First token of the four short code questions: if `all` is later in both boots, pair eviction needs another rule for a first step before it is turned on.
6. If the plan loses at 40,000 tokens (3 chunks of 16,384) and wins at 100,000 (7), `no-plan` against `all` at both lengths gives the loss of the last chunk and the gain of each chunk before it, and from
   them the number of chunks from which on it wins. The plan can then start only there.
7. `MemAvailable` stays above 3 GiB on both nodes.
8. `pair_eviction` and `prefill_next_use` stop being settings if `all` is level or better in every group: then each is the only way, and the old one goes, with its tests and recipe key. If a group
   loses, the cause is found and repaired instead of keeping two ways. A setting stays only if the shapes really need different behaviour, with the number that shows it.

## What to expect

Only counts of missing experts are simulated, with routes and draft lengths of one Spark; there is no formula for a step's time on two.

| | Expected | From |
|---|---|---|
| Decode, missing experts a step | 9% fewer with one request, 11 to 12% with two to eight answers, 12% with two copies beside two answers, by the pair weights alone | `2026-12-29-pair-weights-by-rows` |
| First token, 205 to 511 rows | 9 to 46 ms sooner in the kernels | `2026-12-29-expert-tiles-two-sparks` |
| First token, 1,280 rows and more | 1 to 23 ms | the same |
| First token at 100,000 tokens | level or a little sooner; the plan wins from about 70,000 to 110,000 tokens on | `2026-12-28-two-spark-prompt-plan` |
| First token at 40,000 tokens | up to 2 s later | the same |

## Run

When `~/spark-hold.json` on both nodes names "one-spark work: two-spark-window" and no container runs there:

    B=origin/exp/2026-12-29-two-spark-test-build; git show $B:experiments/2026-12-29-two-spark-window/window.sh | ssh dgx1 'cat > ~/one-spark-work/two-spark-window.sh'
    ssh dgx1 "nohup bash ~/one-spark-work/two-spark-window.sh $(git rev-parse $B) > ~/two-spark-window.txt 2>&1 < /dev/null &"

It copies the image from dgx2 to dgx1 if needed, makes `~/projects/two-spark-window` on both nodes, runs the unit tests on both (about 10 minutes) and then the arms, about 17 minutes each. It starts no boot
with less than 22 minutes left, checks both holds before each, compares after each, and ends with no engine running. All eight boots need about two and a half hours. `touch ~/two-spark-out/stop` on dgx1 ends it after the running boot.

## Cluster shapes

Two Sparks only. `tp2-switched` takes the same changes but was not measured. What each part does elsewhere is in its own record.
