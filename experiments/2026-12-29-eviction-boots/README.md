# Boots of all eviction rules together, on one Spark

**State: parked on 29 December, not run.** Finished work goes into the candidate first. The arm `whole` below has been taken out of the turn on dgx4, which now boots only `without`, `with` and `held`, for the record
`2026-12-28-draft-price-boots`. To take it up again: `eight.sh` and `start-eight.sh` of `52f35d0f782` boot all four arms. What follows describes those. Its arm `whole` (`fe768cd23e8`) carries `5aff3c52cf7`, whose idle
thread ends some minutes after the start; `338894b2e36` takes that back and has to be merged into it first. This branch has it. This branch (`exp/2026-12-29-eviction-boots`) is for tests only; each change has a branch and a record of its own.

- Base of the comparison: `4de50690145`, the arm `held` of `2026-12-28-draft-price-boots`: r14 with the fixed price of a drafted row and the hold of the step before's experts.
- With all rules: `de4215bc6aa`, the same with

| Change | Branch |
| --- | --- |
| a prompt evicts the experts least likely to be read again; pair counts over 8,192 rows; the idle time's reads after an answer | `exp/2026-12-28-prompt-victims` and the ones it builds on |
| the newer half of the slots counts only while steps are narrow | `exp/2026-12-29-window-by-step-width` |
| a prompt step ends the hold; the answers' latest step is held while a prompt runs | `exp/2026-12-29-one-eviction-rule` |
| pair weights averaged by the rows of the requests | `exp/2026-12-29-pair-weights-by-rows` |
| wide steps of answers evict by the answers' rule | `exp/2026-12-29-wide-steps-by-answer-rule` |

**All arms carry `16c1ccecd16`** (`exp/2026-12-29-reads-after-moves`): after a prompt step of 1,024 rows or more, an expert that was just read could be overwritten by a late move of another one. The fault is
in r14 and r15 too, and it could change answers and times by chance. With it the arms are `03bfb28891e` (without), `b0af621d580` (with), `488b7fe83fe` (held)
and `fe768cd23e8` (whole). The commits named above are the same without it.

They are booted together, because each alone is within the spread of two boots and they meet in the same function. If a group loses, the arm is split.


**29 December, 03:07 UTC: without the hold.** The tests of `held`'s package ended with 225 passed and one failed in both of its forms: `test_pool_prefill_current_chunk_recency_prevents_cross_layer_ping_pong`. No boot had started.
The hold keeps what has been used since the running layer ran before. A layer that never ran has the time 0 there, and the slots filled at a start carry the time 1. So in the first step after a start everything counts as held,
the protection says nothing, and a layer evicts what the layer before it has just read. The repair is to use the old rule, the last ticks of as many layers as there are, for a layer that has not run yet. The hold waits for it.
The price does not need the hold: `four.sh` (`RUN=four.sh start-eight.sh ...`) runs that test on the packages of `without` and `with`, then `without-1 with-1 with-2 without-2`. Rules 1 to 5 of the draft price hold unchanged, rules 6 to 8 are open.

**03:32 UTC: the start of `with-1` was ended by the start's memory guard**, at 2.90 GiB available (limit 3), before it served anything. `without-1` had come to 3.42 GiB. Both logs show the same memory figures up to that point, so it is
not the price. It is likely the free memory that waits on the CPUs' own lists after a process has ended, up to 0.8 GiB for each CPU: `with-1` started 23 seconds after `without-1` ended, and two and a half minutes later 0.15 GiB was left
on the lists. They were not read at the failed start. Both arms lack the repair of this (`a34616dabea`, in candidate-91 since r18). From then on `arm.sh` waits before each start until less than 0.5 GiB is left on them
(`cpu_lists.py`, reads only) and notes it in `summary.txt`; the arms are unchanged. The boots went on with `BOOTS="with-1 with-2 without-2"`; the ended start is kept as `with-1-start-ended`.

**04:27 UTC: all four boots are done.** Results: `2026-12-28-draft-price-boots`.

## Run

One turn on dgx4 serves this record and `2026-12-28-draft-price-boots`: eight boots, `without-1 held-1 with-1 whole-1 whole-2 with-2 held-2 without-2`, the same read backwards. The two `held` boots are
**shared**: that record compares `without`, `with` and `held`, this one `held` and `whole`. All eight are in both records.

    B=origin/exp/2026-12-29-eviction-boots; git show ${B}:experiments/2026-12-29-eviction-boots/start-eight.sh | ssh dgx4 'cat > ~/one-spark-work/start-eight.sh'
    ssh dgx4 "bash ~/one-spark-work/start-eight.sh $(git rev-parse $B)"

`start-eight.sh` needs the hold "one-spark work: draft-price", no running container and 178 minutes before 06:15 UTC. The results are in `~/draft-price-out-dgx4`. `eight.sh` then

1. proves the code of each arm (`prove.py`): its package is unpacked where the profile mounts it, and the check of `exp/2026-12-29-start-checks-package` has to find the git tree of the arm's commit there;
2. runs the unit tests of both packages, that of `held` and that of `whole`; if one fails, nothing boots;
3. boots. `arm.sh` writes the arm's commit and package tree into the boot's `summary.txt`, and compares the tree with what the running engine has. If a boot fails, the rest does not follow;
4. decides on a third `held`, and compares.

`held` and `whole` run this folder's client: the one of the draft price boots and two groups after it, so that everything before stays comparable: `copy-eight`, and `beside`, a prompt of about 26,000 tokens
that comes while two answers run, twice. The first comparison leaves these two groups out.

### When the shared arm gets a third boot

Both comparisons lean on `held`, so its two boots have to be sound. The rule was written before the first boot; `third.py` applies it. `held-3` runs at the end if

- the two `held` boots differ by more than the pair of every other arm, in the mean of the groups or in the group that differs most (groups of 200 tokens and more);
- the drive throttled during one of them (a thermal management count rose), or another container ran or started beside its client;
- the memory guard ended one of them. That is the one failure after which the other boots go on; a second one stops the turn.

It has to fit before 06:15 UTC with 25 minutes. All three then count in both comparisons; none is left out.

## What the boots should show, set before they run

Decode against `held`, from a replay of both arms (`replays.txt`; its time formula has missed boots by 1 to 3% so far, differences less):

| Group | Expected | |
| --- | ---: | --- |
| `straight-prose`, `straight-code` | 0 | the replay is without the longer pair counts and the prompts' order |
| `four-*`, `after-four-*` | +1.0% | within the spread |
| `eight` | +1.9% | |
| `copy-two` | 0 | |
| `copy-four` | +1.0% | |
| `mix-four` | +4.1% | the one group that has to be clear of the spread |
| `copy-eight` | +0.6% | |
| first token of prompts from 1,400 tokens | 15 to 25% fewer gigabytes read before it | from the record of the prompts' order |
| `beside`: a step of the answers during the prompt | shorter | 116 missing experts instead of 131 at 30,000 tokens |
| `beside`: the 24 steps after it | shorter | 248 instead of 284 |

Rules:

1. All unit tests pass.
2. No group's decode is more than 1.5% below `held`. If one is, the change that acts on it is taken out and booted alone.
3. `mix-four` gains in both boots. If it does not, the weights by rows are not taken over before the cause is known.
4. In `beside` neither the prompt's first token nor the answers' steps get slower.
5. Answers of single requests at temperature 0 are the same, except where `held` differs between its own two boots.

## Cluster shapes

One Spark only. What each change does on two Sparks and what to test there is in its record. Three and four Sparks have no expert slots.
