# Two Sparks: everything that waits for them, in one window

**State: the eight boots of the series and two single ones ran between 03:50 and 05:32 UTC without an error; results below. The boots with chunks of 32,768 tokens are open.** This branch (`exp/2026-12-29-two-spark-test-build`) is for tests only; each change has a branch and a record of its own.

- **Nodes:** dgx1 and dgx2 on their direct link (`tp2-direct`), 64 KiB pages, on 29 December 2026 from about 03:50 to 07:30 UTC.
- **Base commit:** `5a3b86bea1e`, candidate-91 r15 with the locked host memory. Image `spark-ds41f:exp-candidate-91-r15-locked` for every arm; no two-Spark boot without it.
- **Every arm mounts its own `spark_ds41`** over the image's, the base too. `arm.sh` checks on both nodes that the engine runs the arm's files and settings.

## Arms

| Arm | Package | `pair_eviction` | `prefill_next_use` |
|---|---|---|---|
| `base` | `5a3b86bea1e` | - | - |
| `proven` | `537981faad1`, the package of `exp/2026-12-29-proven-for-candidate-91` as handed over at 02:47 UTC (until 02:57 this script had `f56dd19caed`): r17 with the decode gains, the pair counts and prompt victims, the display's reserve in pieces and the fixes of its table. Its profile for two Sparks is that of r15 | - | - |
| `all` | this branch | on | on |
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

**Taken back before the window: `5aff3c52cf7`** (reading in idle times also after an answer that read ahead). It let the idle thread start queued reads, but the ring takes reads only from the thread that
made it. The idle thread ended with "io_uring_submit failed: File exists" about five and a half minutes after the start, and nothing was read in idle times from then on (`338894b2e36`). `base` and `proven`
never had it.

**Not merged as a whole: `baec2492a8f`.** Its branch also carries the freed memory of `569d197ceb2`, which is not to be used with 64 KiB pages. The tests of the limits came along. Two pointers of the
fused expert kernel stay without `__restrict__`, as in r15.

## Order

`base-1 base-2 proven-1 proven-2 all-1 all-2`, then `base-3 no-pairs-1` or `no-pairs-1 base-3`: finished work first. `no-plan-1` was left out at 03:09 UTC, when the start moved from 03:15 to about 03:50. What does not fit before 07:30 falls away from the end.

- `base` comes first, because the locked host memory waits only for its two boots to go into candidate-91.
- `proven` is what goes into the candidate next. It acts on two Sparks and has run on one only. The third boot of `base` shows a drift of the nodes. It comes before `no-pairs-1` only if `base-1` and `base-2` differ by more than 2% in the decode rate of any kind of answer (`apart.py`, set before the first boot).
- `all` was built before `537981faad1` and does not have what came to the proven branch after `f56dd19caed`, so it is compared with `base`, not with `proven`.
- `all`, with the prompt plan and the eviction by pairs, follows. `no-pairs` has one boot and no spread: a hint at what a part does, not a result. Without `no-plan`, rule 6 has nothing to read the first chunks' loss from; if the plan loses at 40,000 tokens, that boot follows in a later window.
- If fewer than 122 minutes are left after the unit tests, only `base-1 base-2 proven-1 proven-2`.
- `base-2` ends with the prompts of rising length (below), four minutes. If the window runs late, the last arms fall away before that test does.
- The boots of 32K chunks (below) run only if everything before them is clear.

**03:46 UTC, before the first boot: two unit tests of `all` failed**, the two forms of `test_pool_prefill_current_chunk_recency_prevents_cross_layer_ping_pong`; 528 others passed. It is the hold of the step before's experts. A layer that has never run
held everything ever used, so the slots filled at the start counted like the experts that the layer before had just read, and those were evicted. `base` and `proven` do not have the hold (`held_since` is not in their code). The repair
(`d62773ca095`) is merged. The order stays, but with `BOOTS_FIRST=1` `base` and `proven` boot before the tests, and the tests of the repaired package run before `all-1`. dgx2's kernel tests are left out then: they ran on `42837ecbaf6`, and
only the expert slots have changed since.

**Added at 04:14 UTC: one boot without the locked host memory, `no-lock-1`.** It is `base` with SparkNet as candidate-91 has it, 14 patches instead of 17: the image of r12, whose labels differ from the test image's only in SparkNet and in the package
that every arm mounts itself. It answers whether the lock costs speed (the two `base` boots differ by 0.1 to 0.7% in decode, so one boot shows 1%) and whether the answers are those without it. The containers may not swap, so memory that is
not locked is safe there. It runs after the series, before the 32K chunks, by `arm.sh no-lock-1 5a3b86bea1e ~/two-spark-out`; a second one follows if the first shows a cost.

**Added at 05:06 UTC: the plan alone on the code that goes into the candidate, `plan-1`.** `no-pairs-1` showed that the plan for long prompts has no loss without pair eviction. So it goes in alone, as the only way:
`exp/2026-12-29-prompt-plan-for-candidate-91` (`263b46c2805`), on round four of the proven changes. Its unit tests run on both nodes first, then this one boot. Round four needs two tokenizer files of vLLM patch 0061, which `arm.sh`
unpacks for this arm. It is compared with `proven` and `no-pairs`, and its answers with those of all other arms. The 32K chunks wait for it.

## Results

All 109 answers are the same in all eight boots, and each boot gave its four repeated questions the same answer again. The three boots of `base` differ by at most 0.8% in decode. `results/compare.txt` has every group and boot, `results/<boot>/`
the client's record, the free memory and the pool's own times. Means of the boots:

| | `base` (3) | `proven` (2) | `all` (2) | `no-pairs` (1) |
|---|---:|---:|---:|---:|
| Decode, one request, prose (tok/s) | 41.7 | 43.9 | 43.4 | 43.8 |
| Decode, one request, code | 58.5 | 61.5 | 61.1 | 61.4 |
| Decode, four, prose | 76.0 | 78.5 | 79.3 | 78.5 |
| Decode, four, code | 99.3 | 102.2 | 106.2 | 102.6 |
| Decode, eight | 103.1 | 105.9 | 107.2 | 106.3 |
| Decode, two copies beside two answers | 137.5 | 140.7 | 147.8 | 141.5 |
| First token, one request, prose (s) | 0.250 | 0.263 | 0.264 | 0.262 |
| First token, four of prose at once | 0.723 | 0.713 | **0.819** | 0.713 |
| First token, four short code questions at once | 0.340 | 0.335 | 0.232 | 0.333 |
| First token, 300 tokens | 1.264 | 1.177 | 1.138 | 1.176 |
| First token, 1,500 tokens | 2.121 | 1.676 | 1.558 | 1.672 |
| First token, 4,000 tokens | 2.744 | 2.223 | 2.144 | 2.230 |
| First token, 16,000 tokens | 3.539 | 3.350 | 3.292 | 3.371 |
| First token, 40,000 tokens | 9.016 | 8.715 | 8.295 | 8.401 |
| First token, 100,000 tokens | 17.26 | 17.40 | 16.75 | 16.71 |

**`proven` is better in every kind of decode, by 2.4 to 5.7%, and in most first tokens.** Two groups are later: one short question alone by 13 to 17 ms (it reads 8 to 11% more experts before the first token) and 100,000 tokens by 0.8% (5,992 experts instead of
5,021). By rule 3, which looks at decode, it goes in.

**The plan for long prompts alone (`no-pairs`) has no loss.** Its decode is level with `proven`, with the same missing experts in every step. At 40,000 tokens it takes 3.6% off `proven`'s first token and at 100,000 tokens 4.0%, with 3,785 experts read instead of 5,992.
So it wins from three chunks of 16,384 on, where a loss of up to 2 s was expected, and the later first token of `proven` at 100,000 tokens is gone. Up to one chunk no plan runs. By rule 8 the setting goes.

**Pair eviction gains in answers and where the kind of text stays, and loses where it changes.** It misses 23 to 32% fewer experts than `proven` in answers with four requests, and four short code questions at once, one group after the other, get their first token 32% sooner (rule 5 is met). But four prose questions right after
an answer in code read 660 experts before the first token instead of 543, and after four code answers 1,060 instead of 928: while code is written, prose's experts are evicted more thoroughly. By rule 8 it waits for a repair.

### Round four with the plan (`plan-1`, 05:12 to 05:22 UTC)

`263b46c2805`, one boot. No error, 109 of 109 answers the same. First token 7.98 s at 40,000 tokens and 16.16 s at 100,000 tokens, with 3,858 and 3,837 experts read. That is 8.4 and 7.1% sooner than `proven`, which lacks round four as well as the plan; the plan's own share is the 3.6 and 4.0% above. All other groups are level with `proven`: decode 43.8 and 61.3 tokens a second
with one request, 78.5 and 102.3 with four, 105.9 with eight. It is also the first boot of round four's package on two Sparks. Record: `2026-12-29-prompt-plan-only-way`.

### Without the lock on host memory (`no-lock-1`, 05:23 to 05:31 UTC)

One boot of `base` with SparkNet as in r12, without the three new patches; its container was allowed no swap. No error, 109 of 109 answers the same as with the lock.

- Decode is 0.2 to 0.6% above the mean of the three `base` boots in all eight groups, and up to 0.4% above the fastest of them. So the lock costs at most about 0.4%, and one boot cannot tell that from zero. A second one was planned only from 1% on.
- First tokens are level: 9.01 against 9.02 s at 40,000 tokens, 17.25 against 17.26 s at 100,000.
- A first start at 05:22 was refused by the preflight: the lock file named the source manifest of the locked image. `no-lock-source-manifest.json` is the right one.

### What a missing expert costs on two Sparks

All arms run the same steps, so the pool's own times can be compared. Steps 1,537 to 1,792 of the boots, mostly four requests, ms a step:

| | `no-pairs` | `all` |
|---|---:|---:|
| Waiting for the drive (w13 and w2) | 33.0 | 25.2 |
| Waiting for the GPU's routes | 63.8 | 70.7 |
| Host work between routes and launch | 19.5 | 19.9 |
| Missing experts | 60.6 | 49.1 |
| Layers that wait for the drive | 25.3 | 21.9 |
| Experts that the look-ahead read in time | 24.4 | 19.1 |

- With four requests the GPU sets the pace. The drive is waited for 7.8 ms less, and the host then waits 6.9 ms longer for the GPU: the reads were hidden behind the experts in memory. **A saved expert is worth about 0.2 ms a step with four to eight requests, and about 0.4 ms
  with one.** Before a first token it is about 0.8 ms.
- Half of the experts that pairs save were read ahead in time before.
- With one request pair eviction adds 0.8 to 1.0 ms of host work to a step of 53 ms, more than the drive gives back. That is why `all` is 1% below `no-pairs` with one prose request although it reads 4% less. The part that counts the pairs moves behind the
  launch (`exp/2026-12-29-pair-counts-after-launch`).
- A comparison of short stretches of steps gave 0.65 ms for an expert. That is wrong: a shifted border moves time and reads together.

### Memory

- Lowest available memory after the first prompt: 6.6 to 7.2 GiB on dgx1 and 8.5 to 9.2 GiB on dgx2 in all boots; no arm needs more than `base`.
- Prompts of rising length after `base-2`: 40 lengths up to 4,095 tokens and three prompts with scores left the available memory where it was (7.42 GiB on dgx1, 9.37 GiB on dgx2 before and after). What one Spark showed does not happen here.
- Free memory on the CPUs' own lists before a start: 0.1 to 0.3 GiB. Only after the unit tests it was 1.07 GiB, which took 24 s to drain, and after the tests of 05:07 2.74 GiB, which took 102 s.

### Not settled

- `all` was built before `537981faad1`, so its 1% below `proven` with one prose request is not a clean comparison; `no-pairs` explains it by the host's work.

## What is measured

`client.py`, about ten minutes a boot, everything at temperature 0 and without saved prompts:

- first, before anything is timed, one prompt of 120,000 tokens, the same in every arm: the most memory that a prompt takes is then asked for before the first measurement. PyTorch keeps the blocks that a
  prompt step frees, and a longer prompt needs new ones. Two Sparks give them back only after a prompt with a step above 4,096 rows, at the next step without a prompt; the lengths up to 4,000 tokens may
  therefore keep some memory until the next long prompt;
- decode with one, four and eight requests, and with two copies beside two answers;
- first token of prompts of about 300, 1,500 and 4,000 tokens (four each), 16,000, 40,000 and 100,000 (two each), after a short chat each. 40,000 is there because the plan's record expects prompts of that
  length to lose: its last chunk finds fewer experts of layers 20 to 39 in memory;
- four short code questions at once, four times: the case in which a simulation of the pair counts misses more experts in the first step;
- reads of both nodes, by request;
- the first four questions once more at the end;
- the free memory of both nodes at every request, its lowest value and what is left after it (`memory.txt` of each boot);
- the host memory that each node's engine holds locked, in bytes and by mapping (`locked.py`, in `summary.txt`); a boot with none on a node counts as failed. Linux does not list what is registered with
  CUDA, but the engine does not start if that fails for memory that kernels read;
- when every piece of an answer arrives. With the reads of both nodes this gives the time of a step by its rows and missing experts, which two Sparks have no formula for yet.

**Prompts of rising length, once, at the end of `base-2`.** One Spark showed that prompts which are each a little longer than the last take more and more memory
(`exp/2026-12-29-memory-of-many-lengths`). For two Sparks that is only read from the code. `two_nodes.py`, unchanged from that branch, sends 40 lengths from 50 to 4,095 tokens between
prompts of 6,000 tokens, after which the engine empties PyTorch's cache, and three prompts with scores. `state.py` notes on both nodes, twice a second, the available memory, the pages on the CPUs' own lists, the page
tables and Linux's largest free blocks (`base-2/rising/`). It starts after everything that is timed and after the boot's own samples are closed, so it changes neither the times nor the lowest free memory of the boot.
It stops itself at 2.75 GiB. If an engine ends in it, that is a result of this test and not a failed boot: both engines are stopped, and the next boot waits until 110 GiB are available on each node.

**Both ranks:** the engine has no comparison of the two ranks, and only the first one answers. If they computed different tokens, their expert sums would no longer belong together and answers would change.
So the check is indirect: the same question has to get the same answer, twice in a boot and in all boots.

## Rules, set before the first boot

1. The unit tests of this branch pass in the image. Otherwise `all` and its parts do not boot (until 03:47 UTC: nothing boots; see below). Any boot that fails ends the window; an engine that ends in the prompts of rising length after `base-2` does not (above).
2. Every question gets the same answer twice in each boot, and the same in every arm, except where the two boots of `base` differ.
3. `proven` against `base` decides whether the proven branch can go in for two Sparks: no kind of answer slower in both boots than all of `base`, and rule 2 for its answers.
4. `all` against `base`, kind by kind. Better in both boots than both of `base`: a gain. Worse in both: the change that acts there is found with `no-pairs`, `no-plan` or a later window, and `all` is not
   recommended before that. In between: open.
5. First token of the four short code questions: if `all` is later in both boots, pair eviction needs another rule for a first step before it is turned on.
6. If the plan loses at 40,000 tokens (3 chunks of 16,384) and wins at 100,000 (7), `no-plan` against `all` at both lengths gives the loss of the last chunk and the gain of each chunk before it, and from
   them the number of chunks from which on it wins. The plan can then start only there.
7. `MemAvailable` stays above 3 GiB on both nodes. Below 2 GiB a guard on that node ends the engine, and with it the window.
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

Before each boot `arm.sh` waits on both nodes, five minutes at most, until less than 0.5 GiB of free memory is left on the CPUs' own lists (`cpu_lists.py`, reads only; in `summary.txt`). It was added at 03:42 UTC, during the unit tests, when 3.5 GiB were on dgx1's lists and 1.8 GiB on dgx2's: on one
Spark the memory guard had ended a start 23 seconds after another engine had stopped, and `base` and `all` do not have the start's repair of this (`a34616dabea`) either.

The first start, at 03:49 UTC, ended before any container ran: `cluster start --empty-kv-cache` looks for the list of saved conversations only under the `/cache` mount, and these profiles mount a folder of their own at `/cache/ds41_kv_nvme`. The dry
run has a stand-in for the start and did not show it. `arm.sh` now deletes that list itself on both nodes.

It copies the image from dgx2 to dgx1 if needed, makes `~/projects/two-spark-window` on both nodes, runs the unit tests on both (about 10 minutes) and then the arms, about 18 minutes each. It starts no boot
with less than 23 minutes left, checks both holds before each, compares after each, and ends with no engine running. The eight boots need about two and a half hours. `touch ~/two-spark-out/stop` on dgx1 ends it after the running boot.

**Dry run.** `dry/dry.sh` runs both scripts from the first to the last line on one machine without a GPU, with two directories as the two nodes. The checkouts, the client, the guards, the samplers and the
comparisons are the real ones; `ssh`, `docker`, the start, the stop and the engine are stand-ins. Done on 29 December before the window:

With the prompts of rising length (`db0dd8562e1`, 02:47 to 02:55 UTC): `base-1 base-2 proven-1` ran through, the extra test only in `base-2`, with both nodes' `state.py` files, and the boots' own lowest memory was the same with and
without it. In the case `rising`, dgx2 fell below 2 GiB during these prompts: the guard ended its engine, `base-2` counted as failed although its timed part was complete, and the window stopped before `proven-1`.
The stand-in server knows nothing of PyTorch's cache, so the dry run says nothing about the client's result.
An engine that ends in that test then became a result instead of a failed boot. The case `rising` with that rule (`780f1deab05`): dgx2's engine ended in `base-2`, both were stopped, `proven-1` followed, `WINDOW DONE`. dgx1's hold with the
lab's prefix is accepted. With the order chosen after `base-2` (`fad9160b09f`): the stand-in's two `base` boots differed by up to 4.4%, so `base-3` stayed before `no-pairs-1`.

| Case | Result |
| --- | --- |
| dgx2 falls to 1.4 GiB in the second boot | its guard ends the engine, the client stops at once although the other engine only hangs, both engines are stopped, no further boot |
| the same on dgx1 in the first boot | the same |
| dgx2's engine holds no locked memory | the boot counts as failed before the first request, no further boot |
| dgx2 cannot start its guard | the boot counts as failed before the first request, no further boot |
| a unit test fails on dgx2 | no boot |
| dgx2 runs another package than dgx1 | the boot counts as failed before the first request, no further boot |
| nothing fails | all nine boots in the order above, each comparison, `WINDOW DONE`; then `chunks.sh` refuses with 4,600 MiB as the lowest value of `all-2` and runs its four boots with the real one |

The case without locked memory and the one without a fault were run with `c89455c0236`, the others before the locked memory was counted. Two mistakes were found and repaired: a boot failed if the check for the guards came before they had found their
engine, and a client would have waited up to 20 minutes for an engine that hung.

It says nothing about the real image, the engine's start, the direct link's speed or the paths on the nodes. `window.sh` checks the image, the files and the holds on both nodes before its first test.

## After the window: eviction by expert pairs as it is

**State: prepared, not run.** Planned for about 11:45 UTC, behind the candidate. A replay found no constant that repairs the four prose questions (record of `exp/2026-12-29-pair-eviction-for-candidate-91`), and pair eviction is a net gain with one and with several requests, so it goes in with this
loss; reads in the pause before a question are its repair. These boots are its proof on the code of rounds four to seven.

    experiments/2026-12-29-two-spark-window/pairs.sh COMMIT HOLDER END      # on dgx1: pairs-1 seven-1 seven-2 pairs-2, about 38 minutes

COMMIT is the tip of that branch, `seven` its base `9a99713388c`, which has not run on two Sparks either. Expected, set before the boots:

1. All 109 answers are the same in all boots, and the same as before.
2. One request is not slower than the slower `seven` boot in either text, now that the pairs are counted behind the launch.
3. Four requests in code and two copies beside two answers are faster than in both `seven` boots.
4. The first token of the four prose questions is at most 15% later, the loss that is known.

If 1 fails, it does not go in before the cause is found. If 2 or 3 fails, or 4 is worse, the numbers go back to whoever decides.

## After the window: prompt chunks of 32,768 tokens

**State: prepared, not run.** The boots stand on round four's package with the plan (`263b46c2805`, the arm `plan`), not on `all` as first planned: that is the code that goes into the candidate. They are planned for about 11:45 UTC, after the shared boot on the same nodes. `chunks.sh END` boots
`chunk32k-1 chunk16k-1 chunk16k-2 chunk32k-2`, as many as fit before END, and needs at least 22 minutes. The calculation below was made for `all`; `plan` leaves 0.1 to 0.4 GiB more.

    ssh dgx1 'nohup bash ~/projects/two-spark-window/experiments/2026-12-29-two-spark-window/chunks.sh > ~/two-spark-chunks.txt 2>&1 < /dev/null &'

Chunks of this size were prepared for two Sparks on 26 December and never timed: 480 of the 10,240 slots were to pay for their buffers for good. One Spark has since learned to lend: `prefill_scratch_in_slots`
puts the experts' scratch of a prompt step into the last slots, which come back at the next decode step. On two Sparks the setting has not run before.

- `chunk16k`: the profile `plan`. `chunk32k`: the same with `max_num_batched_tokens` 32,816, `prefill_scratch_in_slots`, and 704 instead of 320 MiB for the network buffer, so that
  32,816 rows still go through it in one piece (167.6 MiB of 176 for the gathered inputs, 320.5 of 352 for the exchanged outputs). All 10,240 slots stay.
- The client starts with the same prompt of 120,000 tokens, asks four single questions and two groups of four, then prompts of about 8,000, 20,000, 30,000 and 120,000 tokens with 128 tokens after each.

### Slots and memory, calculated before the boots

For each node, hidden size 5,120, six experts a row, an expert's half 1,152 wide:

| A prompt step's scratch for the experts | 16,432 rows | 32,816 rows |
| --- | ---: | ---: |
| one row per route, in the order of the routes (61,440 bytes a row) | 0.94 GiB | 1.88 GiB |
| output of the second product in two strips (30,720 bytes a row) | 0.47 GiB | 0.94 GiB |
| its input, with the unused rows of each expert's last tile | 0.14 GiB | 0.26 GiB |
| together | 1.55 GiB | 3.08 GiB |
| slots lent, 5.63 MiB of each | - | 561 of 10,240 |

| Memory against `all`, a node | |
| --- | ---: |
| that scratch leaves the workspace that is kept for good | -1.2 to -0.9 GiB |
| buffers with a row for every token: at most half of one Spark's 1.91 GiB at 32K | +0.6 to +1.0 GiB |
| hidden states of the chunk, half on each node; from 2.5 and 5.1 GiB for 16K and 32K on one Spark | +1.3 to +1.7 GiB |
| network buffer | +0.4 GiB |
| **together** | **+1.1 to +2.1 GiB** |

So it fits without giving up a slot if `all` leaves 4.6 GiB or more. Recorded lowest values of candidate-91 on two Sparks with 4 KiB pages are 4.2 to 5.0 GiB on one node and 6.4 on the other; one Spark had 2.4 to 3.0 GiB more on
these nodes' 64 KiB pages. `chunks.sh` reads the lowest value of the boot `plan-1` on both nodes, from after its prompt of 120,000 tokens, and runs nothing below 4.6 GiB. It is 7.3 GiB on dgx1 and 9.3 GiB on dgx2.

9,679 slots hold experts while a chunk runs. A chunk needs layers 0 to 19, 7,680 experts at most, so all of them still fit beside the scratch.

### Expected, and the rule

With the plan (`prefill_next_use`) both sizes read each expert of a prompt about once, so 32K chunks save no reads. They gain where the first chunk waits for the drive: about 5 s of reads against 2.2 s of GPU work at 16K and
4.4 s at 32K. That is an estimate from recorded rates, not a replay.

| First token | Chunks, 16K and 32K | Expected |
| --- | --- | ---: |
| 8,000 tokens | 1 and 1 | 0 |
| 20,000 and 30,000 | 2 and 1 | -15 to -25% |
| 120,000 | 8 and 4 | -5 to -10% |

Most of the gain should lie between 16,384 and 32,768 tokens: there one chunk replaces two. 20,000 and 30,000 are the two lengths measured in that range.

1. No node goes below 2.5 GiB available.
2. The first token at 20,000, 30,000 and 120,000 tokens is earlier in both boots against both, and not later at 8,000.
3. The 128 tokens after a prompt and the short requests are not slower than the slower `chunk16k` boot. The lent slots come back empty: at most 561 experts, 0.5 s of reads, spread over the first steps.
4. Answers: the chunk's size changes the shapes that the attention kernels see, so a prompt above 16,384 tokens may give another answer. Those below, and all short requests, have to be the same.

Not measured here: answers that run beside a long prompt. A part of a 32K chunk takes twice as long, so their steps wait longer between parts. One Spark's profile sets `prefill_layer_segments.max_tokens` 8,192, two Sparks have no such value.

## Cluster shapes

Two Sparks only. `tp2-switched` takes the same changes but was not measured. What each part does elsewhere is in its own record.
