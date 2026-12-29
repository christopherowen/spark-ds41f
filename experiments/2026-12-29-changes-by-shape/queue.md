# Queue for candidate-91

<!-- counts -->
**In the candidate 5, next 28, parked 36, dropped 9.** Counted against candidate-91 r16 (`3e4970b73d0`).
<!-- /counts -->

One row for each improvement or fix that was written since 27 December, or asked for, and what it still lacks. The first branch of a row is the one to merge. "Engine", "kernel", "replay", "unit test" and "calculated" say where a figure comes from; a row without such a word has no figure. Times are UTC. `not agreed` means that nobody has named a time, and the check counts that as a fault.

[`check_queue.py`](check_queue.py) fails when a commit under `packages/` or `patches/` is in no row. [`queue-commits.tsv`](queue-commits.tsv) has the row of every commit. Run it at each new tip of the candidate:

```bash
git fetch origin exp/2026-12-29-changes-by-shape && mkdir -p /tmp/queue && git archive FETCH_HEAD experiments/2026-12-29-changes-by-shape | tar -x -C /tmp/queue
python3 /tmp/queue/experiments/2026-12-29-changes-by-shape/check_queue.py   # in a clone; --write renews the counts above
```

More on each branch: [`ledger.md`](ledger.md).

## Next

On the way into the candidate. Every row has one step left.

| | Name | State | Branch and commit | Gives | Shapes | Still lacks | Who | By when |
|---:|---|---|---|---|---|---|---|---|
| 1 | `reads-after-moves` No new expert is overwritten in its slot by a late move | next | `2026-12-29-reads-after-moves` `16c1ccecd16` | Repairs wrong answers, in the candidate since 26 December (unit test) | one | Merge into the candidate, asked for at 01:52 UTC | candidate | r17 |
| 2 | `decode-gains` Experts in memory start first, the first read starts early, experts of rejected drafts are kept | next | `2026-12-29-one-spark-decode-gains` `9e6aa4fc667` | Decode +7.6 to +9.9% with one request, +4.8 to +6.1% with four (engine) | one; two to be booted tonight | Merge into the candidate, asked for at 01:52 UTC | candidate | r17 |
| 3 | `prompt-victims` What a prompt evicts | next | `2026-12-29-prompt-victims-for-candidate-91` `8262b18c686` | First token 13 to 17% sooner at 1,500 to 4,000 tokens (engine, two boots with it, one without) | one | Unit tests, running since 02:03 UTC; then the pair of boots on the proven branch | eviction work, dgx4 | not agreed |
| 4 | `pair-counts` Expert pairs counted by row, with a memory of 8,192 rows, common experts held at 1/6 | next | `2026-12-29-prompt-victims-for-candidate-91` `6a06432fe29` `602feeb9b19` `840ec68f5be` | Decode +2.3 to +2.7% with one request, +4.2 to +9.9% with four, four copies -5.2% (engine, the counts alone in an earlier form) | one | Comes with the row above, on the same branch. The share of the 8,192 rows and of the 1/6 is not measured | eviction work | not agreed |
| 5 | `even-misses` A long prompt's missing experts are spread over the layers | next | `2026-12-29-one-spark-decode-gains` `45182f57d33` | First token 4.6 to 8.2% sooner above 100,000 tokens (engine) | one | Merge into the candidate, asked for at 01:52 UTC | candidate | r17 |
| 6 | `freed-memory` Unused memory becomes 141 more expert slots | next | `2026-12-29-freed-memory-for-candidate-91` `2dadb30a48f` | Decode +1.2 to +2.1% with one request, +4.0 to +4.3% with four (engine, first form) | one | One boot in this form | memory work, dgx4 | 29 Dec 02:42 |
| 7 | `shared-window-blocks` Window blocks shared by the layers, ends of finished requests on the drive | next | `2026-12-29-shared-window-blocks-on-proven` `ccae1396575` | Decode +0.7 to +1.2% with one request, +1.8 to +2.6% with four (engine, first form) | all | Unit tests and one boot of this merge | KV work | not agreed, after the engine run of `start-token-rows` |
| 8 | `memory-on-one-cpu` Free memory comes back from the CPUs' lists during the start | next | `2026-12-29-memory-on-one-cpu` `443f9e94ab8` | 0.55 to 1.0 GiB more free at the lowest point, first start 62 s shorter (engine) | one, two | Merge into the proven branch | memory work | not agreed |
| 9 | `prompt-gaps` Less time between a prompt layer's routes and its expert kernels | next | `2026-12-29-prompt-gaps-for-candidate-91` `a65149c3195` | First token 0.6 to 0.8% sooner from 48,000 tokens (engine) | one | Unit tests and the last decode repeats, under way | long-prompt work | not agreed |
| 10 | `locked-host-memory` Host memory that kernels read is locked | next | `2026-12-29-locked-host-memory-r16` `0c647fdd1da` | No wrong words from host memory, same speed within 1% (kernel) | two to four | First two boots of the two-Spark window | two-Spark window | 29 Dec 07:30 |
| 11 | `start-token-rows` The row of a start token that the model wrote is not computed again | next | `2026-12-29-start-token-rows` `74562f30d7f` | Repairs text after the end token (unit test) | all | One boot of one Spark | one-Spark boots | 29 Dec 06:00 |
| 12 | `many-prompt-lengths` Memory of prompt steps comes from one block, whatever their length | next | `2026-12-29-memory-of-many-lengths` `d63ddff56a0` | `prompt_logprobs` requests of rising length keep 0.55 GiB instead of 9.8 (replay) | all | One boot | memory work, dgx4 | 29 Dec 02:42 |
| 13 | `display-reserve` Vocabulary tables in several pieces of the memory reserved for the display | next | `2026-12-29-display-reserve-in-pieces` `5e13a3d8015` | All tables stay in fast memory beside a screen of up to 32 MiB (kernel, pretended screen) | all, on a node with a screen | `reserve.sh` on dgx1 with its real screen, 20 seconds | memory work, dgx1 | 29 Dec 02:10 |
| 14 | `kernel-limits` Kernel limits by shape | next | `2026-12-29-kernel-limits-for-candidate-91` `7ccd30479d9` | 0.4 to 1 ms a decode step on three and four Sparks, under 1% of a step on one (calculated from kernel times) | all | Unit tests of this merge, then one boot | kernel work | not agreed |
| 15 | `expert-tiles-one-spark` Taller expert tiles on one Spark | next | `2026-12-29-expert-tiles-one-spark-for-candidate-91` `a54fadff90d` | Expert kernels +0.7 to +18.6% from 96 rows (kernel) | one | Unit tests of this merge, then one boot | kernel work | not agreed |
| 16 | `expert-tiles-two-sparks` Taller expert tiles on two Sparks | next | `2026-12-29-expert-tiles-two-sparks-for-candidate-91` `a32b5813ab1` | Expert kernels +1.0 to +14.6% at 205 to 1,023 rows (kernel) | two | First token at 205 to 2,000 rows, arm `all` | two-Spark window | 29 Dec 07:30 |
| 17 | `attention-limits` The splitting attention kernel up to 8, 18, 24 and 32 rows | next | `2026-12-29-attention-limits-for-candidate-91` `a386d625901` | At most 0.4 to 1 ms a step (calculated from kernel times) | all, most on four | Unit tests of this merge, then boots | kernel work | not agreed |
| 18 | `index-scorer` Three faults of the index scorer repaired, four blocks instead of five | next | `2026-12-29-index-scorer` `b40975f301b` | 128 to 14 us at 12 rows and 4,000 tokens (kernel, an earlier copy) | all, from two requests on | Timing of this form | kernel work, dgx1 | 29 Dec 03:15 |
| 19 | `draft-price` A fixed price for a draft row | next | `2026-12-28-fix-draft-price` `a63c35b9f47` | +1.9% with one request (replay) | one | Two boots with it, two without | dgx4, turn of eight boots | 29 Dec 06:15 |
| 20 | `hold-last-step` Experts of the step before are evicted last | next | `2026-12-28-hold-last-step` `c0c41aece75` | +2.6% with eight requests, +4.6% with copies among answers, one to four alone unchanged (replay) | one | Arm `held` of the same turn | dgx4, turn of eight boots | 29 Dec 06:15 |
| 21 | `pair-eviction-two` Eviction by pairs on two Sparks as well, without a setting | next | `2026-12-29-pair-eviction-only-way` `8fadd7c299a` | Fewer missing experts in every group (replay) | two; one has it | Arms `all` and `no-pairs` | two-Spark window | 29 Dec 07:30 |
| 22 | `prompt-plan-two` Every long prompt is planned, on two Sparks as well, with one rule for its last chunk | next | `2026-12-29-prompt-plan-only-way` `79fbd19cd5a` | 0.3 to 0.6 s of a 2.6 s chunk (calculated) | two; one has it | Arms `all` and `no-plan` at 40,000 and 100,000 tokens | two-Spark window | 29 Dec 07:30 |
| 23 | `slots-in-gpu-memory` The setting `slot_memory` and slots in host memory are gone | next | `2026-12-29-slots-in-gpu-memory` `b2f0913fb00` | One way instead of two, nothing served changes (unit test) | one, two | First boot of the proven branch | one-Spark boots | 29 Dec 03:05 |
| 24 | `slot-count` The slot count is right after a failed move | next | `2026-12-29-slot-count-of-a-failed-move` `b76f61c2829` | No effect today, needed by `middle-prompts` (unit test) | one | Merge into the candidate, asked for at 01:52 UTC | candidate | r17 |
| 25 | `drop-buffers` A dropped prompt buffer waits for the GPU | next | `2026-12-29-drop-buffers-when-idle` `b1d67e59724` | No illegal access when a LoRA needs a larger buffer (unit test) | one, two | Merge into the candidate, asked for at 01:52 UTC | candidate | r17 |
| 26 | `tests-wait` Tests wait for the GPU before they let memory go | next | `2026-12-29-tests-wait-for-the-gpu` `4f74fddee2c` | 0 of 216 cases fail beside a load, 48 of 54 before (unit test) | all | Merge into the candidate with the proven branch | candidate | not agreed |
| 27 | `slots-before-scraps` Expert slots are allocated before the small free pieces are released | next | `2026-12-29-slots-before-scraps` `530e1d15f8a` | Slots no longer take the small pieces, 10.6 GiB in one start; gain in speed not measured | one, two | Unit tests in the image | memory work | not agreed |
| 28 | `remove-sparse-pool` The unused pool of KV values shared by all conversations is gone | next | `2026-12-29-remove-sparse-pool` `6c74dac48eb` | About 1,300 lines less, nothing served changes (unit test) | all | Merge into the proven branch | KV work | not agreed |

## Parked

Nobody works on it now, or it waits for another row. The last column says what starts it again.

| | Name | State | Branch and commit | Gives | Shapes | Still lacks | Who | Starts again |
|---:|---|---|---|---|---|---|---|---|
| 29 | `idle-reads` Idle reads after every answer | parked | `2026-12-29-idle-thread-off-the-ring` `338894b2e36` | **Fault:** `5aff3c52cf7` ends the idle thread, nothing is read in idle times any more (engine, four of four boots); answers stay the same | one | A repair with a test on a real ring. Until then every branch with `5aff3c52cf7` needs `338894b2e36`, which takes it back | eviction work | after `prompt-victims` |
| 30 | `victims-eight-ahead` Victims are chosen for 8 rows ahead instead of 60 | parked | - (no branch, one constant) | Prompts of 1,500 to 1,900 tokens miss 1% fewer experts, of 4,000 tokens 5% (replay) | one | Code, tests, two boots each way | eviction work | after `prompt-victims` |
| 31 | `sixteen-requests` Sixteen requests at a time on one Spark | parked | `2026-12-28-one-spark-16-seats` (a profile, no code) | A short question behind eight long answers: first token after 3.2 to 3.6 s instead of 209 s, for 1.8 to 5.1% less speed with four and sixteen requests (engine) | one | 8 and 16 seats with the same number of slots, two boots each | memory work | no plan |
| 32 | `two-pass-head` The output head in two passes, one candidate a row | parked | `2026-12-28-two-pass-head` `43cc108a1cf` | About 1.3 ms a step (engine, one boot) | one | A second boot; its branch conflicts in `vocab.py` | kernel work | after the turn of eight boots |
| 33 | `prefetch-pace` Weights are asked for no faster than memory gives them | parked | `2026-12-28-prefetch-fill-rate` | +0.9% with four requests on one Spark, level with one (engine) | all | `tools/dgx.sh ring`, 70 minutes of all four Sparks | ring | first free ring |
| 34 | `copy-kernel` Experts are copied to their slots by a kernel | parked | `2026-12-28-send-guesses-copy-kernel` | 20.111 tok/s against 20.019 (engine, one short screen) | one, two | Two boots with it and two without, on a new base | long-prompt work | once the cause of the late copies is known |
| 35 | `longer-copies` Copies of up to 20, 24 or 30 drafts | parked | `2026-12-29-copy-length` (a measurement, no code) | Copying 4 to 6% faster at 30 (engine, 27 December) | one; three and four have 30 | Boots with 15, 20, 24 and 30 | copy work, dgx4 | after the turn of eight boots |
| 36 | `middle-prompts` Prompts of 1,024 to 4,095 tokens borrow memory from 59 slots | parked | `2026-12-29-memory-of-middle-prompts` | About 0.8 GiB more free at the tightest point (calculated); 526 slots stayed away for 80 s after such a prompt (engine) | one | `visit.sh`, 20 minutes; it conflicts with `memory-on-one-cpu` | memory work | first free node |
| 37 | `tiles-in-bands` Split prompt steps go in bands up to 768 rows | parked | `2026-12-29-split-steps-in-bands` | Up to +8.6% on three and +5.1% on four Sparks (kernel) | three, four | The exchange between Sparks, so a ring; one test file conflicts | kernel work | first free ring |
| 38 | `mma-throughput` The compiler directive for matrix kernels | parked | `2026-12-28-mma-throughput` | 38 kernels up to +17%, under 0.3% of a step on one Spark (kernel) | all, most on four | Two boots with it and two without on four Sparks | ring | first free ring |
| 39 | `index-request-groups` A group of the index scorer holds the rows of one request | parked | `2026-12-29-index-request-groups` | Not timed; scoring all positions instead was 8 to 32% faster (kernel) | all, from two requests on | Its timing | kernel work, dgx1 | with or after the timing of `index-scorer` |
| 40 | `index-six-rows` Six rows of one request are scored over all positions | parked | `2026-12-29-index-six-rows` | 5 to 25 us a step (kernel) | all | An engine run; not needed if `index-request-groups` is as fast | kernel work | after that timing |
| 41 | `own-use-counts` Own use counts for each request in the eviction order | parked | `2026-12-29-know-the-next-step` (a record, no code) | +7.3% decode with four requests, +3.6% with two, one unchanged (replay) | one, two | The build, on the proven branch | eviction work | first of the parked ones to build |
| 42 | `eviction-rules` Eviction rules for wide and mixed steps: one rule, window by width, pair weights by rows | parked | `2026-12-29-one-eviction-rule`, `2026-12-29-window-by-step-width`, `2026-12-29-pair-weights-by-rows`, `2026-12-29-wide-steps-by-answer-rule` | +0.3 to +0.6% with two to eight requests, +1.9 to +3.7% beside a copy (replay) | one, two | Two boots with them and two without on one Spark | eviction work | after `prompt-victims` and `hold-last-step`; on two Sparks in the arm `all` tonight |
| 43 | `copied-draft-odds` Better odds for copied drafts | parked | `2026-12-29-eviction-boots` (a record, no code) | +3.5 to +4.0% for eight requests with one copy, 0 to +0.8% for two and four (replay) | one | A replay with the engine's own estimate | eviction work | after `draft-price` |
| 44 | `names-while-waiting` Names from the next layer's attention while a layer waits | parked | `2026-12-29-know-the-next-step` (a record, no code) | +2.6 to +3.7% with one request, hit rates assumed (replay) | one, two | A recording of 20 minutes that measures the hit rate | next-step work | after `own-use-counts` |
| 45 | `fitted-names` Guesses from hidden states, fitted offline | parked | `2026-12-29-know-the-next-step` (a record, no code) | +1.3% with one request from the look-ahead, +12.4% with four from the eviction order (replay) | one, two | Its GPU time, and what is left of it on top of `own-use-counts` | next-step work | after `own-use-counts` |
| 46 | `copies-apart` What copied rows count for is kept apart | parked | `2026-12-29-counts-of-copies` | 3.1 to 3.6% fewer misses after a copy (replay) | one | Its unit tests, then an arm of the boots of `longer-copies` | copy work, dgx4 | with those boots |
| 47 | `reads-beside-steps` Likely experts are read beside each step | parked | `2026-12-29-reads-beside-steps` | 3 to 8 fewer misses a step, the first step of a prompt 13 to 60 more (replay) | one | Any boot | eviction work | after `prompt-victims`, which it builds on |
| 48 | `copied-text-ahead` Experts of copied text are read ahead | parked | `2026-12-28-copied-text-on-decode` | About 8% while copying (calculated) | one | Its two boots | copy work | after `longer-copies` |
| 49 | `read-ahead` The next layer's experts are read during a prompt layer's attention | parked | `2026-12-29-read-ahead-in-attention` | At most 2.8 of 15.3 s at 27,600 tokens, 5 of 35.3 s at 100,000 (calculated) | one | The cause of the late copies (`2026-12-29-late-copies`, next `chain_queue.cu`, one minute) | long-prompt work | dgx4, no time agreed |
| 50 | `two-chunks` Two prompt chunks read a layer's experts once | parked | `2026-12-29-two-chunks-on-read-ahead` | 0.5 to 3 of 35 s at 100,000 tokens, 3 to 9 of 97 s at 350,000 (calculated) | one | Unit tests in this form | long-prompt work | after `read-ahead` |
| 51 | `drive-slots` Slots that the drive writes itself | parked | `2026-12-28-copies-during-prompts` | 1.3 to 1.5 of a 9.7 s chunk, before `even-misses` (calculated) | one | Any boot, on a new base | long-prompt work | after `read-ahead` |
| 52 | `chunks-32k-two` Prompt chunks of 32,000 tokens on two Sparks | parked | `2026-12-29-two-spark-test-build` (a profile, no code) | First token 15 to 25% sooner at 20,000 to 30,000 tokens (calculated) | two | Four boots | two-Spark window | tonight, only if all before them is clear |
| 53 | `next-turn-ready` The next turn is prepared while the person reads | parked | `2026-12-29-prepare-next-turn` (a record, no code) | 4 to 7 s down to about 1 s with thinking on and no tools (calculated) | all | The client's test, 5 to 7 minutes in a boot | KV work | among the first to start again |
| 54 | `smaller-kv-two` Smaller KV memory on two Sparks | parked | - (no branch) | About 240 more half-expert slots a node, +2.4% (calculated) | two | A profile and a boot | KV work | after `shared-window-blocks` |
| 55 | `lend-kv-blocks` KV blocks that only a long context needs are lent to the experts | parked | `2026-12-28-kv-memory-for-experts` | 52 more slots (calculated) | one | One boot, on a new base | KV work | after `shared-window-blocks` |
| 56 | `compile-memory` One GiB is counted for a compile process | parked | `2026-12-29-compile-process-memory` | About a minute of a first start of 345 s (calculated) | one, two | A start with an empty kernel cache | memory work | with `middle-prompts`, after `memory-on-one-cpu` |
| 57 | `two-pass-layer` A decode layer in two passes that throws no work away | parked | `2026-12-28-start-kernels-before-reads` | Not known; the first form lost 1.9 to 4.6% (engine) | one | Compiling and tests | decode work | no plan |
| 58 | `shared-expert-first` The shared expert starts before the routes are read | parked | `2026-12-28-shared-expert-before-routes` | At most 2 ms a step (calculated) | one, two | An event in the native reader's wait | decode work | no plan |
| 59 | `weights-in-l2` The next layer's weights go into the L2 while a layer waits | parked | `2026-12-28-weights-in-the-l2` | Not known, never timed | one | A timing | kernel work | after `prefetch-pace` |
| 60 | `head-middle-pass` A middle pass in the output head | parked | `2026-12-28-head-middle-pass` | 2.7 instead of 10.3 MB read after the first pass (calculated) | one | 512 fitted directions | kernel work | after `two-pass-head` |
| 61 | `attention-pair` The live rows choose the attention kernel | parked | `2026-12-29-attention-pair` (its base is unsafe, **clean branch missing**) | 0.28 ms a step on four Sparks (calculated) | all | A clean branch on `attention-limits`, then compiling | kernel work | after `attention-limits` |
| 62 | `second-half-test` Test: no kernel reads a missing expert's second half early | parked | `2026-12-29-second-half-after-its-wait` | A test only | one, two | Its first run | decode work | with the next unit tests of the proven branch |
| 63 | `slot-handles` The handles of lent slot memory are kept | parked | - (no branch) | No gain measured; 8.6 GiB are given back and taken again around long prompts | one, two | The code, on `middle-prompts` | memory work | after `middle-prompts` |
| 64 | `pool-of-large-blocks` The memory pool takes the large blocks there are, not all or none | parked | - (no branch) | No gain measured; no node had a free block of 512 MiB since 01:41 UTC | three, four | A measurement that block size matters | memory work | no plan |

## Dropped

With the measured reason. The last column says when to look again.

| | Name | State | Branch and commit | Gives | Shapes | Reason | Who | Look again |
|---:|---|---|---|---|---|---|---|---|
| 65 | `learned-draft-price` A learned price for draft rows and copied rows | dropped | `2026-12-28-draft-price`, `2026-12-28-copy-price-on-decode` | +1.5% (engine, one boot) | one | First token 0.06 s later in that boot; the fixed price took its place | - | - |
| 66 | `slots-by-half` Expert slots laid out by memory half | dropped | `2026-12-28-slots-after-dense-weights` | Kernels up to 1.3 ms a step faster (kernel) | one | No gain in the engine: 20.42 tok/s, 20.17 and 20.46 without | - | try again when layers wait less for the drive |
| 67 | `layer-in-one-half` Weights and experts of a layer in one memory half | dropped | `2026-12-27-layer-memory-layout` | 0 to 0.4% (engine) | three | Too small beside the sort of free memory, which is in the candidate | - | - |
| 68 | `two-pass-layer-first` First form of the decode layer in two passes | dropped | `2026-12-28-start-kernels-before-reads` | -1.9% with one request, -4.6% with four (engine) | one | Slower: it threw work away | - | - |
| 69 | `tables-in-files` Token rows read from the checkpoint file, position tables in files | dropped | `2026-12-28-memory-for-experts-r12` | 0.92 GiB | one | A kernel that reads a file page can hang the GPU on 64 KiB pages; the rest of that work is in `freed-memory` | - | if the rows can be read another way |
| 70 | `staging-huge-pages` Staging in huge pages | dropped | `2026-12-28-staging-in-huge-pages` | 49 instead of 92 us of the CPU for 8 MiB with 4 KiB pages (kernel) | one, two | No huge pages and the same read times with 64 KiB pages, which we serve | - | only for 4 KiB pages |
| 71 | `cuda-staging` CUDA allocates the staging memory of the KV offload | dropped | `2026-12-28-kv-staging-memory` | A guard against wrong words | all | Not needed: no wrong word in 5.5 million GPU copies | - | if one is ever found |
| 72 | `drafter-head-blocks` Two blocks an SM in the drafter's head, inputs marked as not overlapping | dropped | `2026-12-28-compiler-pragmas` | Nothing (kernel) | all | No faster at the 160 rows we serve | - | - |
| 73 | `measurement-code` Switches, logs and joins that only serve a measurement | dropped | `2026-12-29-continued-turns-one-boot` and others | Nothing for the user | - | Never meant for the candidate; no change of its own in it | - | - |

## In the candidate

Rows that arrived since r15, and rows whose older forms still lie on branches.

| | Name | State | Branch and commit | Gives | Shapes | Still lacks | Who | Since |
|---:|---|---|---|---|---|---|---|---|
| 74 | `continued-turns` A next turn sees its whole window | in the candidate | `2026-12-29-fix-continued-turns` `b6ea48ddfba` | Repairs answers of next turns (engine) | all | - | candidate | r16 |
| 75 | `two-phase-load` The unused two-phase load of saved conversations is gone | in the candidate | `2026-12-29-remove-two-phase-load` `e22e926fca2` | 1,407 lines less (unit test) | all | A boot that loads a saved conversation | candidate | r16 |
| 76 | `start-check` A start with another package than the checkout's is refused | in the candidate | `2026-12-29-start-checks-package` `eaddb98d868` | No boot measures the wrong code (unit test) | all | - | candidate | r16 |
| 77 | `guesses` Guesses for the next layer are sent while the CPU waits | in the candidate | `2026-12-28-send-guesses-merge` `734dfadaa6c` | Older forms are left on three branches | one, two | - | candidate | r15 or before |
| 78 | `memory-moves` Memory that moves between slots and prompts stays off other CPUs' lists | in the candidate | `2026-12-28-fix-memory-count` `b43785f1423` | Older forms are left on two branches | one | - | candidate | r15 or before |
