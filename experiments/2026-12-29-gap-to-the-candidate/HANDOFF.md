# Handoff: is the candidate as fast as our best build on one Spark?

Written 2026-12-29, 08:35 UTC, for somebody who knows nothing of this work. All work was stopped then to save usage; no fault stopped it. Nothing of it runs or waits on a node.
The question: before candidate-91 is called complete, show with two counted starts each that it is nowhere slower than the best build we can make. **That closing comparison has not run.** Everything for it is written.

Read next: `README.md` here (all results), `closing-plan.md` (the two sides, expected values and limits, written before the run).

## Proven, with its number

Decode, first token and prompt speed are always apart. All on dgx3, one Spark, checkpoint 1214, temperature 0.

| Finding | Number | Rests on |
|---|---|---|
| Our best build of this morning (`445c3f4be4d`) is faster than the candidate line of the night | +1.8 to +4.7% decode in every group | two counted starts each |
| Candidate round six (`8705c124767`) against that best, tokens/s | one prose 20.48 / 20.32, one code 25.38 / 24.93, eight prose 31.64 / 31.49, **eight code 31.05 / 32.31**, copying 37.31 / 37.86 and 46.79 / 47.43 | one short start each |
| The price of a drafted row (0.20, before 0.38) is why round six is slower with eight code requests | former price: eight code +1.8%, copying -0.1 / +1.7%, but one prose -1.2%, one code -3.2% | one short start; 28 of 28 answers the same |
| About 2.2% to best with eight code requests stays without a named cause | | difference of the two rows above |
| Holding the experts of the last step would save little | of 347 experts read a step, 35 (10%) were evicted by the step before, 3 of them recently used | one recording, eight code requests |
| A reboot does not make one Spark faster | +0.18 and +0.39% (the limit written before was +0.8%) although the engine's memory came to 80% in whole 512 MiB blocks, before 0% | two short starts after it |
| r19 (`60eac444d41`) runs on one Spark what round six ran | package and `tp1.json` without a difference, only the image is new | `same_as.sh` |

**Not proven:** the joined best side `1a5ad7611dd`. It merged without a conflict and compiles; its unit tests have not run and it has never started. Speeds of r19 are calculated, not measured.

## Branches (all pushed, no changed files left)

| Branch | Tip | What it is |
|---|---|---|
| `exp/2026-12-29-gap-to-the-candidate` | this file | scripts, results, plan |
| `exp/2026-12-29-closing-best` | `1a5ad7611dd` | best side: r19 + `4da892fabea` (`exp/2026-12-29-one-spark-memory`, 5,927 slots) + `aae0007ffbc` (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`). For testing only |
| `exp/2026-12-29-closing-best-read-ahead-only` | `dca8f5401f4` | reserve: r19 + read-ahead. For testing only |
| `exp/2026-12-29-round-six-former-draft-price` | `db04b99189e` | round six with the former price. For testing only, done |

Mac checkouts: `/Users/<owner>/projects/spark-ds41f/worktrees/{gap-to-the-candidate,closing-best,former-draft-price}`.

## The closing comparison, first command to last

Node dgx3. About 2 hours: tests 10 minutes, comparison 105, the rest 5. `D` is this folder in a checkout, `W` on the node is `~/side-by-side/gap`.

**0. Before it (decides what the best side is).** Two results of other branches were still open:
- the read-ahead's second pair of boots (dgx3, about 17 minutes, own base build; see its branch);
- the memory branch's boot on dgx1: at least 2.6 GiB available at the lowest while serving.

| Result | `BEST` |
|---|---|
| both good | `1a5ad7611dd` |
| read-ahead fails | `4da892fabea` (memory alone) |
| memory fails | `dca8f5401f4` (read-ahead alone) |
| both fail | no comparison needed for r19: best and candidate would be the same code |

Write the choice into `closing-plan.md` before the first start.

**1. The candidate.** `CANDIDATE` is the locked revision of `exp/2026-12-27-candidate-91`: r19 at 08:30 UTC, r20 was being built. In a checkout:
```bash
git ls-remote origin refs/heads/exp/2026-12-27-candidate-91
bash D/same_as.sh CANDIDATE 8705c124767
```
"the same" everywhere: the limits hold as they are. If the lock or the image differs in more than `spark_ds41`, first merge the candidate into the best branch, push, and use that commit as `BEST`; both sides run in the candidate's image. Add the output to `closing-plan.md`.
If the candidate already contains one of the two changes, the expected gap shrinks by it; say so in the plan before the start.

**2. The node.** Take it only if there is no hold and no request of others (AGENTS.md, "Shared cluster windows"):
```bash
for n in dgx1 dgx3; do ssh "${n}" 'hostname; cat ~/spark-hold.json ~/spark-request.json; uptime -s; docker ps --format "{{.Names}}"'; done
```
At 08:28 UTC `candidate-91-r20` held dgx3 until 10:30. Then write dgx3's `~/spark-hold.json` with holder `one-spark work: side-by-side, closing` (the scripts look for the word `side-by-side`, the heartbeat for `one-spark work`), `since`, `expected_end`, `heartbeat`, `nodes: ["dgx3"]`, `rule`, and `at_the_end: "remove this file and start nothing"`. Heartbeat (time without Z):
```bash
ssh dgx3 'cd ~/one-spark-work && setsid nohup python3 beat.py 2026-12-29T13:00:00 > /dev/null 2>&1 < /dev/null &'
```

**3. Scripts to the node.** The ones there are older than this branch:
```bash
scp D/*.sh D/*.py dgx3:side-by-side/gap-scripts/
```

**4. Make room for the names.** This morning's best lies under the names that the run uses; `run.sh` skips an arm that is already done, so without this step the old results would be taken for new ones:
```bash
cd ~/side-by-side/gap; rm -f after-best-*.sh after-candidate-*.sh between.sh
for a in best-0 best-1 best-2; do mv out/$a out/morning-$a; done; mv builds/best builds/morning-best
```

**5. Unit tests of the joined commit**, 10 minutes. Exit 0 only if every file passed; results in `~/side-by-side/gap/tests`. Do not go on after a failure:
```bash
W=~/side-by-side/gap HOLD=side-by-side bash ~/side-by-side/gap-scripts/closing-tests.sh BEST CANDIDATE
```

**6. The comparison**, 105 minutes, `END` with Z and at least 106 minutes away:
```bash
W=~/side-by-side/gap HOLD=side-by-side END=2026-12-29T13:00:00Z setsid -f bash ~/side-by-side/gap-scripts/closing.sh CANDIDATE BEST > ~/side-by-side/closing.txt 2>&1 < /dev/null
```
It builds both sides, notes the free memory and starts, in this order:

| Start | Minutes | Counted |
|---|---|---|
| `best-0`, `candidate-0` | 5 each | no, they compile kernels and write files |
| `best-1` | 23 | yes |
| `candidate-1` | 23 | yes |
| `candidate-2` | 23 | yes |
| `best-2` | 23 | yes |

It stops by itself if the hold is gone, an engine runs, less than 110 GiB are free, the node restarted in between, or the candidate would not run the package of its own image.
Progress: `~/side-by-side/gap/logs/progress.txt`. After a stop, the same command goes on with the arms that are missing.

**7. Evaluation.** `closing.sh` writes `table.txt` (every group), `steps.txt` (what a step costs) and `accepted.txt` (the verdict) into `~/side-by-side/gap`. By hand:
```bash
W=~/side-by-side/gap; cd ~/side-by-side/gap-scripts; T=$(ls ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/tokenizer.json | head -1)
$W/venv/bin/python3 compare.py $W/out $T best candidate > $W/table.txt; python3 steps.py $W/out best candidate > $W/steps.txt; python3 accept.py $W/table.txt $W/out best candidate
```
Third column, recorded only: `morning-best`.

**8. The end.** Remove the hold (not `window close`), start nothing. Copy `gap/out/{best,candidate}-*` to the evidence folder on the Mac, `client.json` without its texts to `results/runs/` here, the tables and the verdict into `README.md`; commit and push.

## Limits written before the run (full text in `closing-plan.md`)

1. Passed only as `accept.py` says: no group slower than best beyond the scatter (at least 0.5% decode, 1% first token), all answers the same, no errors.
2. The two changes explain the gap if every failing group lies within 1% of these ranges, candidate against best: decode 0.6 to 2.3% slower; decode after 32,000 and 120,000 tokens level to 2% slower; first token level up to 8,000 tokens, 15 to 20% later at 32,000, 8 to 10% later at 120,000.
3. The image is right if r19 decodes within 1% (eight requests 1.5%) of: one prose 20.2, one code 26.0, eight 32.3 and 31.2, copying 38.6 and 47.7 tokens/s.
4. Lowest memory while serving: best 2.6 GiB, candidate 3.2 GiB.
5. Heat counters of the drive 0; GPU clock 2,420 to 2,530 MHz.

r19 is expected **not** to pass, because it lacks the two changes. The comparison that must pass is the one after both are in the candidate.
**If one of them is left out of the best side:** without the read-ahead, first tokens should be level at every length and only the decode ranges stay; without the memory, decode should be level (after long prompts up to 1% in the candidate's favour) and only the first-token ranges stay. Limit 4 for best is then 3.2 GiB without the memory change.

## What must not be done, and why

- Never start release 1221, never `window close` (it starts 1221): owner's decision.
- Nothing on a node while somebody else holds it or has asked for it, not even copies or tests: it spoils their times.
- No image copies or builds on dgx3 during the run, for the same reason.
- No comparison of builds across a restart of the node. `closing.sh` refuses it.
- Do not put the former draft price back for everything: it gains 1.8% with eight code requests and loses 1.2 to 3.2% with one request.
- Do not merge `closing-best`, its reserve or `former-draft-price` into the candidate. Each change goes in from its own branch, so that it can be reviewed for other cluster shapes.
- Do not run recorded builds again; compare with the records. Drop no unfavourable run.
- Do not compare speeds of a start with a recorder in it (`price-p1`, hooks `after-*.sh`) with counted ones after the recorder began.
- Do not start an engine below 110 GiB free: a start right after a stopped engine has taken a node down.
- Do not delete `~/side-by-side/ds41-pack-tp1` on dgx3 (473 GiB). It belongs to another measurement and takes long to make.

## Files outside Git

| Where | What |
|---|---|
| dgx3 `~/side-by-side/gap/out/` | all starts: `best-*`, `line2-*`, `round6-*`, `price-p1`, `base-p1`, `head-p1`, `copied-p1` |
| dgx3 `~/side-by-side/gap/{builds,logs,reboot,venv}`, `gap/prompts.json` (sha256 `db943119...`) | the builds, progress, memory states, prompts; 120 GB in all |
| dgx3 `~/side-by-side/gap-scripts/` | copy of this folder's scripts, older than this commit |
| Mac `/Users/<owner>/projects/spark-ds41f-evidence/2026-12-29-side-by-side/` | `gap-out/` (the same starts), `reboot/`, and private records with a handoff of their own |

dgx3 was restarted at 07:59:50 UTC, kernel 7.0.0-1027-nvidia-64k, driver 580.196.07, no limit on the GPU clock.

## Small open points

- `cluster start` holds free memory as huge pages for under a second while it tidies; MemAvailable then reads 3.3 to 3.8 GiB. Harmless, and not the engine's lowest value: `run.sh` lists that phase apart.
- The 2.2% with eight code requests (table above) has no owner. First look: `steps.txt` of the closing comparison, eight code requests, rows and experts read per step.
