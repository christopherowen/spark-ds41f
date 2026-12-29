# Ledger of the branches from 26 to 29 December

Every branch `origin/exp/2026-12-26-*` to `origin/exp/2026-12-29-*` has exactly one line here, 234 in all. **As of 03:48 UTC on 29 December 2026.**
Branch names leave out `exp/`. Numbers come from the records on the branches; "not measured" means that there is none.

**What is missing in the candidate, and who does what by when: [`queue.md`](queue.md).** This page is about branches.

`check_ledger.py` in this folder compares this page with origin. It names branches without a line, lines whose tip has changed, and branches called "in the candidate" that have code outside it, and branches with unsafe memory code whose line does not say so.
Whoever pushes to a branch changes its line, or the script names it.

| State | Branches |
|---|---:|
| 1. In the candidate | 52 |
| 2. Proven, on its way | 3 |
| 3. Open | 74 |
| 4. Replaced | 34 |
| 5. Did not work, or not taken | 20 |
| 6. Combined, for tests only | 37 |
| 7. Records or data only | 12 |
| 8. New, not read yet | 2 |
| All | 234 |

## Do not merge: unsafe memory code

These 16 branches let GPU kernels read a table from a file (`class MappedTable`). On 64 KiB pages the GPU can hang on such memory or read wrong words. Their lines carry the mark "do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6)", and `check_ledger.py` tests that.

| Branch | Take instead |
|---|---|
| `2026-12-28-kernel-limits-next` | `2026-12-29-kernel-limits-for-candidate-91`, `-attention-limits-for-candidate-91`, `-expert-tiles-one-spark-alone-for-candidate-91`, `-expert-tiles-two-sparks-for-candidate-91`, `2026-12-29-split-steps-in-bands`, `2026-12-29-index-all-positions-alone-for-candidate-91`. **Clean branch missing** for its pairs of attention kernels (`fbef59fc571`, `3764fa45d8a`), parked until the kernel limits are in the candidate |
| `2026-12-29-attention-pair` | **Clean branch missing** for `f44c0998005`, parked until the kernel limits are in the candidate |
| `2026-12-28-attention-route` | `2026-12-29-attention-limits-for-candidate-91` |
| `2026-12-28-even-misses` | `2026-12-29-one-spark-decode-gains` |
| `2026-12-28-kernel-limits-on-gains` | `2026-12-29-kernel-limits-for-candidate-91`. Its folder `2026-12-28-kernel-limits-engine` (scripts, never run) is on no clean branch and parked until the kernel limits are in the candidate; `2026-12-29-kernel-limits-boots` has scripts of its own |
| `2026-12-28-memory-for-experts` | `2026-12-29-freed-memory-for-candidate-91` |
| `2026-12-28-memory-for-experts-r12` | `2026-12-29-freed-memory-for-candidate-91` |
| `2026-12-28-one-candidate-per-row` | `2026-12-28-two-pass-head` |
| `2026-12-28-one-spark-gains` | `2026-12-29-one-spark-decode-gains` and `2026-12-29-freed-memory-for-candidate-91` |
| `2026-12-28-one-spark-gains-slot-halves` | `2026-12-28-slots-after-dense-weights` |
| `2026-12-28-prompt-gaps` | `2026-12-29-prompt-gaps-for-candidate-91` |
| `2026-12-28-prompt-stack` | `2026-12-28-prompt-stack-r13` |
| `2026-12-28-shared-kv-blocks` | `2026-12-29-shared-window-blocks-on-proven` |
| `2026-12-29-attention-limits` | `2026-12-29-attention-limits-for-candidate-91` |
| `2026-12-29-expert-tiles-one-spark` | `2026-12-29-expert-tiles-one-spark-alone-for-candidate-91` |
| `2026-12-29-expert-tiles-two-sparks` | `2026-12-29-expert-tiles-two-sparks-for-candidate-91` |

## Not to forget

Good parts that no later branch has, or that were built and never run. Nothing of this is in the candidate.

### Faults without a finished repair

| | Fault | Where | What is known | Next step | When |
|---:|---|---|---|---|---|
| F1 | A start token inside an answer was taken for a collapsed row and computed again without the sink experts | The candidate to r17, every shape. Only text after the end token, so requests that ignore the end | **Repaired in r18** by `37a959b6c05` of `2026-12-29-start-token-rows`. It was the last open case of the continued turns | An engine run | 29 December, about 06:00 UTC |
| F2 | Every `prompt_logprobs` request that is longer than all before it, up to 1,024 tokens, takes a new block of 505 KiB a token, and nothing gives it back until the engine is stopped. **By calculation about six such prompts in a row end the engine of one Spark;** nobody has tried it | Every build so far, also r18 and the third hand-over. By the code on every shape. Measured on one Spark: 14 prompts of 100 to 787 tokens took 4.7 GiB, three took 0.77 | **Repair written**, `8a04d7281bc` of `2026-12-29-prompt-scores-in-pieces`: pieces of 256 rows, the same scores to the bit, 56 unit tests passed. The logits of up to 1,024 rows were made in one block of the prompt's own size, and PyTorch keeps it | The boot of `2026-12-29-round-four` on dgx4 at about 06:20 UTC, then its hand-over | 29 December, by 07:30 UTC |
| F3 | A connected screen can push a whole table out of the memory reserved for the display into ordinary memory | dgx1, 0.5 GiB, to r17 | **Repaired in r18** by `2026-12-29-display-reserve-in-pieces`: all tables fit beside dgx1's real screen, and the screen did not write into them in 19 comparisons | None in the code. Two and three Sparks have not run it | - |
| F4 | A late move could overwrite an expert that was just read into its slot; `test_a_planned_prompt_reads_less_and_computes_the_same` failed once because of it | The candidate from 26 December to r16, one Spark | **Repaired in r17** by `16c1ccecd16`. How often it happened in service is not known | None in the code. The boot on dgx1 had it | - |
| F5 | Reads that are started from the idle thread end that thread, and nothing is read in idle times any more | Not in the candidate. 26 branches had `5aff3c52cf7` at 02:03 UTC | `338894b2e36` of `2026-12-29-idle-thread-off-the-ring` takes it back. `check_queue.py` refuses a planned branch that has the one without the other | A repair with a test on a real ring | After the order of a prompt's victims |
| F6 | A unit test process gave no output for 4.5 minutes and was stopped | dgx2, 01:44:27 to 01:49:05 UTC, `test_expert_pool_moves.py` at r15, beside another run with the same kernel cache | Probably a slow kernel build, not shown: kernels were still stored until 01:47:53, the last 72 s are open. It did not come back in five later runs | None. To try again: `beside.sh` and `once.sh` of `2026-12-29-reads-after-moves` | Nobody looks for it now |
| F7 | A step's drafter could read the sampling settings of a later step | The candidate, every shape. By reading, no answer could change so far | **Repair written**, `61a0b4cc2ca` of `2026-12-29-settings-buffers-for-candidate-91`: one buffer more. This was the suspicion on this page | To arrive in the candidate, with `84301477269`; its boot passed | Handed over at 03:45 UTC on 29 December |
| F8 | When a layer takes over more than 64 queued reads at once, the others are dropped without an error and their slots are called ready, with the expert that was there before | The candidate, one and two Sparks. **Nothing served meets it today:** at most 64 guesses are under way. A larger number in `cache.py` would | **Repair written**, `6bebe3eac1d` of `2026-12-29-reader-takes-over-all-reads-for-candidate-91` | To arrive in the candidate, with `84301477269`; its boot passed | Handed over at 03:45 UTC on 29 December |
| F9 | A first start of one Spark with an empty kernel cache is stopped by the memory guard, at 2.98 GiB | dgx1 at 02:09 UTC with the proven changes on r16, 32 of 52 graphs; dgx2 with `f56dd19caed`, after about 50. Whether the candidate's own r17 stops too is not measured | **Repaired in r18** by `2026-12-29-memory-on-one-cpu`. Shown with 5,869 slots on dgx1: ready in 113 s with 633 kernels compiled, lowest 4.14 GiB | None | - |
| F10 | A kernel of the output head reads its input `products` as if it did not overlap with what the kernel before it writes, which may still be writing | Not in the candidate and not in the proven branch. In `bc9c20312fd`, the safe stack and the test build, with the two-pass head | **Repair written**, `96e45aeb9f1` of `2026-12-29-two-pass-head-for-candidate-91`: the input is no longer declared as free of overlap (`vocab_halves.py`) | Its unit tests | 29 December, by 07:30 UTC |
| F11 | Weights of copied text grow without end: in steps of more than 32 rows the reading ahead of copied text multiplies the pair weights of its experts by 64, up to twice a step, and nothing sets them back. Until the next ordinary step has gone through all layers, those experts cannot leave their slots. Speed only, no answer changes; not measured, found by reading | Not in the candidate and not in the proven branch. Since `078a99576d2`, 28 December, in ten branches, among them the safe stack, both test builds, `2026-12-29-freed-memory-on-the-stack` and `2026-12-29-copy-length` | **Repair written**, `917f98738c9` of `2026-12-29-copied-text-ahead-for-candidate-91`. `check_queue.py` refuses a planned branch that has the one without the other | Its new test, on dgx1 | 29 December, from about 03:05 UTC |
| F12 | After a prompt of 4,096 tokens and more the 563 slots that lent their memory can come back late, because free memory on the lists of other CPUs is not counted. Speed only: until then the engine serves with 563 slots fewer | One Spark. Found in the common boot on dgx1, 03:29 to 03:36 UTC: up to 107 s after a full prompt, nine refusals, by at most 0.1 GiB. A boot of 28 December had the same message with 526 slots. r18 and the third hand-over have it | **Repair written**, `c1ec049de0b` of `2026-12-29-slots-back-with-all-lists`: it brings those lists back first if they decide | Its unit test, not run yet; then the boot of `2026-12-29-round-four` on dgx4 at about 06:20 UTC and its hand-over | 29 December, by 07:30 UTC |
| F13 | Tools of ours copy a checkpoint tensor to the GPU straight from the mapped file. On 64 KiB pages such a copy can hang for good | **Tools only, not the engine and not `scripts/`, `bin/` or `spark_ds41f/`** (by reading). It hung on dgx1 on 28 December and on dgx2 on the 29th, each time in a timing tool. Still so: `common.py` of `2026-12-29-know-the-next-step`, in use now; `bench.py`, `count.py` and `directions.py` of `2026-12-28-two-pass-head`; `head_planes.py` of `2026-12-28-memory-for-experts`, also in the candidate; three benches of 22 and 24 December (`head-4bit`, `sampled-rows`, `six`). Files from before 20 December are not checked | Repaired in `expert_tiers.py` and `exceptions.py` on `2026-12-29-kernel-limits-for-candidate-91` and `2026-12-29-dead-expert-rows`; 24 branches have the old `expert_tiers.py` | One word where a tool is used again: `.clone()` before `.to(...)`, or `safe_open` on the CPU. First `common.py` | Before the next run of each tool |

### Asked for by the owner

| What | State | Next step | When |
|---|---|---|---|
| Memory as contiguous as possible, on every shape | No free block of 512 MiB on any of the four nodes since 01:41 UTC on 29 December. `2026-12-29-contiguous-memory` says which kernel objects hold them. First change: `2026-12-29-slots-before-scraps` | Its boot on dgx4 | 29 December, about 06:35 UTC |
| A warning of the doctor for connected screens | Not needed for F3: the code makes room beside a screen, and the start's log says how much does not fit | The code is in r18 | - |

### Built, but never run or never timed

| | What | Branch | Commit | State | Next step | When |
|---:|---|---|---|---|---|---|
| 1 | Slots that the drive writes itself | `2026-12-28-copies-during-prompts` | `c1c081abcf3` | Built, never run in an engine. Its record expects 1.3 to 1.5 s less of a 9.7 s chunk; even misses have taken a part of that since. With two chunks a layer on r13: `9163505bc2c` on `2026-12-28-prompt-stack-r13`. | Join the long-prompt work | After the long-prompt window on dgx4, 29 December |
| 2 | Two prompt chunks a layer | `2026-12-28-two-chunks-a-layer` | `17f6ca4d443` | 110 unit tests passed, never run in an engine. Moved to the newest state on `2026-12-29-two-chunks-on-read-ahead` (`ff50a822383`). Chunks of 60,000 tokens, an earlier form, made prompts above 100,000 tokens start 7 to 11% sooner. | In the form of `2026-12-29-two-chunks-on-read-ahead` | After the long-prompt window on dgx4, 29 December |
| 3 | Lending the KV blocks that only a long context needs | `2026-12-28-kv-memory-for-experts` | `53102506ad3`, `bfa1287b4c1` | 52 more expert slots. Unit tests passed, never run in an engine. The branches with the shared blocks do not have it. Their table of conversation ends also still holds only 256 (`MAX_ENDS`). | One boot with 52 more slots against none | After the shared window blocks are on the proven branch |
| 4 | Staging in huge pages | `2026-12-28-staging-in-huge-pages` | `bf2cd6c9bce` | The CPU hands 8 MiB of reads to the drive in 49 us instead of 92. Its unit test and an engine run are missing. | None: with 64 KiB pages it gives no huge pages and the same read times | Only for 4 KiB pages |
| 5 | Copying experts to their slots by a kernel | `2026-12-28-send-guesses-copy-kernel` | `fc0faffed7c` | 20.111 tok/s against 20.019 in one short screen. Four boots were planned and never made. Open for prompts too, where the copy engine is slow beside kernels. | Two boots with it and two without | Once the cause of the late copies is known |
| 6 | The shared expert before the routes | `2026-12-28-shared-expert-before-routes` | `5e473454b79` | Tests passed, never timed, at most 2 ms a step. Since r12 the wait is in the native reader, so it needs an event there. | Move it into the native reader's wait and time it | With the reads beside a decode step |
| 7 | The next layer's weights into the L2 while a layer waits for the drive | `2026-12-28-weights-in-the-l2` | `be5109df3e4`, `db0eb35acf2` | With a test, never timed. On no other branch. Worth a look once the new pace of the prefetch is in. | Time it in the kernel work | Kernel work on dgx1 or dgx2, 29 December, after the two-Spark window (about 07:30 UTC) |
| 8 | A middle pass in the output head | `2026-12-28-head-middle-pass` | `dc0a229f609` | Reads after the first pass fall from 10.3 to 2.7 MB by calculation. Never compiled or run. The code was taken out of `2026-12-28-two-pass-head` again. Needs 512 fitted directions. | Fit 512 directions, compile, test | After the eviction boots |
| 9 | Second version of the third step: a decode layer in two passes | `2026-12-28-start-kernels-before-reads` | `9efb14c779b`, `5d9cc412feb` | The first version lost 1.9 to 4.6% because it threw work away. This one throws nothing away. Never compiled for the GPU or run. | Compile and test it | With the reads beside a decode step |
| 10 | Test: kernels read the second half of a missing expert only after its wait | `2026-12-28-missing-experts-sooner` | `3d42e37c867` | Removed there in `11cd2baf1d5` together with the idea. Brought back on `2026-12-29-second-half-after-its-wait` (`74b9fd73223`). Not run yet. | Goes in with `2026-12-29-proven-additions`, once it has run | With that branch |

### Gained in part, or worth another try

| | What | Branch | Commit | State | Next step | When |
|---:|---|---|---|---|---|---|
| 11 | The index scorer's groups begin with each request | `2026-12-28-kernel-limits-next` | `cc29f6b46e5`, `f09d2057f56` | **Corrected: not the live rows decide, but a request's rows against the rows of a group.** The scorer takes groups of four, a request has six, so every second group mixes two requests and reads the keys row by row. With requests of six rows, scoring all positions is 8 to 32% faster at 12 to 48 rows with half of them live, and up to 71% at 48 full rows and 256K tokens (against the repaired scorer with five blocks, layers 2, 8 and 14). With 16 or more rows a request it mostly loses from 16K on. Record: `615cafab761` on `2026-12-29-index-six-rows`, which has the six-row steps. Built on `2026-12-29-index-request-groups`, 56 tests passed. | Answered: `2026-12-29-index-all-positions-alone-for-candidate-91` is faster | Closed |
| 12 | Index scorer compiled for four blocks | `2026-12-28-compiler-pragmas` | `77e4e1ee75d` | 4 to 12% faster with 48 and more rows from 128,000 tokens. Dropped for 0.5% in one of four runs at 24 rows and 4,000 tokens. That was less than one step of the GPU's timer, and three larger faults were underneath. Both are on `2026-12-29-index-scorer` now. | None: four blocks are level where they would still act | Closed |
| 13 | Six bits instead of eight in the output head on three and four Sparks | `2026-12-28-two-pass-head` | `43cc108a1cf` | 0.07 to 0.14 ms a step on paper, once the head is asked for one candidate a row. Not built. | Build the table, time one candidate a row | After the eviction boots |
| 14 | Copy limits of 20, 24 and 30 drafts | `2026-12-28-long-copies` | - | The profiles `copy20.json`, `copy24.json` and `copy30.json` are ready and never ran. Copying itself was 4 to 5% faster at 30 on 27 December; what was slower afterwards has fixes now (pair counts, draft price, hold). | The boots of `2026-12-29-copy-length` | No time. It is not in the order of dgx4 to 07:20 UTC |
| 15 | Slots laid out by memory half | `2026-12-28-slots-after-dense-weights` | `90d46dc9553` | Kernels up to 1.3 ms a step faster, no gain in the engine, because layers wait for the drive. Try again when most layers no longer wait. | The kernel timings again, then a boot | When layers wait less for the drive |
| 16 | The merged form of the shared blocks' test | `2026-12-29-shared-window-blocks-on-proven` | `ccae1396575` | The stand-in engine needs it when shared blocks and the repair of continued turns meet. It is there now. | Goes in with that branch | 29 December, after the engine run at about 06:00 UTC |

### Records and documents

| | What | Branch | Commit | State | Next step | When |
|---:|---|---|---|---|---|---|
| 17 | Memory writeup | `2026-12-29-memory-writeup-start` | `1b637e7129a` | `docs/memory-management.md` is not in the candidate. | Goes in with `2026-12-29-proven-additions` | With that branch |
| 18 | The end of the record of the guesses | `2026-12-28-send-guesses-well` | `b73790f85cd`, `eecd3e3acf3` | Why four requests were slow in one boot (the drive slows down when hot) and what was still open. The candidate has the record without it. | Goes in with `2026-12-29-proven-additions` | With that branch |
| 19 | Token rows from the checkpoint file | `2026-12-28-one-spark-gains-64k` | `84e637e5e11` | 0.92 GiB, taken out because the GPU can hang on file pages. Open again if the rows can be read another way. | None | Closed until file pages can be read safely |

### Ideas that are only in records

| Idea | Branch | File | What speaks for it |
|---|---|---|---|
| Eight requests in two groups that take turns | `2026-12-28-better-draft-choice` | `experiments/2026-12-28-better-draft-choice/README.md`, `replay/groups.py` | Replay: 24.5 tok/s in all with turns of 64 steps, 23.0 with all eight at once (+6%). An answer stands still while the other group runs |
| Loading what similar earlier answers used | `2026-12-28-one-spark-checks` | `experiments/2026-12-28-load-by-earlier-answers/README.md` | Replay: a step 2.8% shorter on prose, 1.0% longer on code. An upper estimate, by its record |
| A KV pool of 8,000 blocks | `2026-12-28-shared-window-blocks` | `experiments/2026-12-28-shared-window-blocks/README.md` | Simulation: after a prompt of 100,000 tokens 60 of 60 conversations go on, instead of 3. It leaves 51 more expert slots instead of 88 |
| Fewer receive queues on unused network ports | `2026-12-28-memory-for-experts` | `experiments/2026-12-28-memory-for-experts/README.md` | They hold about 1.8 GiB a node, about 1.2 of it could be freed. A setting of the node, so a decision for the owner |

## Dropped without a known cause

An idea is not finished because it lost somewhere. It is finished when it is known why. The index scorer with four blocks (item 12 above) shows it: it was dropped for 0.5% at 24 rows and 4,000 tokens in one run of four,
which is less than one step of the GPU's timer, and the kernel had three larger faults that were found only later. They are repaired on `2026-12-29-index-scorer`.

These are the other ideas of 26 to 29 December that were dropped, and whose loss has no shown cause. Sorted by what they could bring, the largest first; the order is a judgement, the numbers are from the records.
GPU events move in steps of 1.024 us. The first kernel timings averaged trains of about 60 us, so there a difference below 3 to 4% can be the timer alone. Percentages are speed, + is faster.

**Taken up on 29 December:** D2, D3, D6, D8, D15, D17, D18 and D19, and the loss with sorted memory. The kernel timings among them (D6, D8, D15, D17, D18) come after the two-Spark window.
D2 is prepared, the replays of D19 run, and D3 has its replays.
D1, D5, D10 and D16 wait for the measurement that their line names. **Nobody has taken up yet:** D4, D7, D9, D11, D12, D13 and D14.

| | Idea | Branch | Commit | Could bring | Won | Lost, and against what | What settles it |
|---:|---|---|---|---|---|---|---|
| D1 | Room for 1 GiB of reads ahead during a prompt, with copies of high priority | `2026-12-26-expert-read-options` | `57bb118dfd0` | Prompts above 32K tokens: up to 1 s of a chunk of 7.7 s, calculated (`2026-12-29-late-copies`) | A larger buffer before it let the drive read 55 experts ahead instead of 14, and the CPU waited 1.2 s less a chunk | "No gain": the GPU's time fell by 0.1 s only. Two changes in one boot. Copies finish up to 310 ms late, and why was never found. A first record of 29 December ruled out four causes and leaves three | Variants 8 and 16 of `2026-12-29-late-copies` (a stream that only the reader has), and its probe with chained kernels |
| D2 | Prompt chunks of 32K tokens on two Sparks | `2026-12-26-tp1-tp2-prefill-batch` | `f279b39f941` | First token of 20,000 to 30,000 tokens 15 to 25% sooner, of 120,000 tokens 5 to 10%, estimated in the record of the two-Spark window | Never timed. One Spark gained 50.6 to 89.1% on prompts from 4K to 16K | Not a measured loss: "not adopted" because it costs 480 of 10,240 slots. One Spark's loss in decode for the same reason (4.7 to 8.3%) went away when prompts borrowed the slots | Prepared: `chunks.sh` on `2026-12-29-two-spark-test-build`, four boots with 16K and 32K and borrowed slots, after the two-Spark window if 48 minutes are left |
| D3 | Copied text up to 30 drafts long | `2026-12-28-long-copies` | `9dbbe3a3e57` | 4 to 6% while an answer copies | Copying: one request +4.6 and +4.6%, four +6.3 and +4.5% | Four code requests after the copying -7 to -11%, four prose -1.4 and -1.6%. Boots without it differ by about 2%. **Explained by a replay since:** the pair counts by step left 13% more missing experts after 31 rows than after 16, counted by row there is no difference. Not shown by a boot yet | The boots of `2026-12-29-copy-length` with 15, 20, 24 and 30 and all three repairs, dgx4, after about 06:10 UTC |
| D4 | Sixteen requests at a time on one Spark | `2026-12-28-one-spark-16-seats` | `1a838a27a60` | Short questions behind long answers | First token of a short question 209 to 3.2 and 3.6 s, of the later eight of sixteen 142 to 9.3 s | Sixteen requests -5.1%, four -1.8 and -2.5%; boots differ by 0.4 to 1.7%. The record blames 48 slots fewer, which by a later replay (`2026-12-29-one-eviction-rule`) are worth about 1.2% with four. Other boots gave -0.5 and +0.2% with sixteen (candidate-91's record) | 8 against 16 seats with the same number of slots, out of the freed memory, and the new eviction rules: two boots each |
| D5 | A decode layer starts before its routes are known | `2026-12-28-start-kernels-before-reads` | `f734f7318f0` | A part of the 80 us that a layer without a missing expert waits after its routes | Nowhere. Prompts level | One request -1.9% (prose -1.4, code -2.6), four -4.6%; boots differ by at most 0.3 and 1.1%. The GPU works 3 ms a step longer, with four requests 12 to 15. Thrown-away work is the likely cause, "no trace was taken" | Item 9, the version that throws nothing away: two boots with one trace |
| D6 | Taller expert tiles at 192 to 384 rows, two to four Sparks | `2026-12-28-kernel-limits-next` | `8ba26ef8c13` | Short prompts, and steps of 32 to 64 requests on four Sparks | Prompt text: four Sparks +1.1 to +9.6%, three +5.2 and +5.2% (192 rows), two +2.1 and +5.6% (192 rows) | Steps like decode: four -3.3 and -2.0% (192 and 384 rows), three +1.0 [-6.3, +8.0], two -2.7 [-4.8, +1.1]. No cause given | The same timing with routes recorded from 32 and 64 requests. If text and decode still differ, choose by the number of tiles and not of rows |
| D7 | Loading what similar earlier answers used | `2026-12-28-one-spark-checks` | `433e0f70f9f` | Prose up to 2.8% a step, an upper estimate from a replay | Replay: prose 2.8% shorter steps | Replay: code 1.0% longer. Not looked into; the record says that code needs a higher chance or a limit of its own | The replay on another recording, with a limit that follows how often the loads were right, on top of the reads beside a step |
| D8 | Expert kernels with two pipeline stages when one of six rows is live, four Sparks | `2026-12-28-kernel-limits-by-shape` | `81a411315f5`, `61a3d9bec5e` | 0.5 ms a step, calculated: 40 layers of 12.5 us | One live row: 148.6 to 136.1 us a layer, +9 to +10% [+3.6, +23.0]. The fused kernel +4.5 to +5.1% | Three and six live rows: -0.5%. One Spark: level to -4.4%. One run, launches above 130 us, so not the timer. **The larger question is open:** the served kernel takes 130.9 us for one row alone, 148.5 with five dead rows beside it | Six launched rows with one and two live, repeated, and one timing that shows what the dead rows cost |
| D9 | The drafter waits for its missing experts | `2026-12-26-drafter-waits` | `2400d0aefc6` | 0.5% more tokens a step | Tokens a step 1.96 to 1.97 (prose), 3.55 to 3.57 (code) | Speed 16.71 against 16.84 and 16.77, 21.47 against 21.61 and 21.51: one boot. It also ran without a captured graph, and what that costs was not separated | One boot that only drops the graph, beside one that also waits |
| D10 | Slots by memory half | `2026-12-28-slots-after-dense-weights` | `90d46dc9553` | 0.3 to 0.4% of a step, estimated in the record | Kernels up to 1.3 ms a step shorter. Time against both boots without it -0.49% +-0.26 | 20.42 tok/s between 20.17 and 20.46 without. Those two differ by 1.4%, so the boots could not show it. Explained in part: most of the gain lies in layers that wait for the drive | Item 15: two pairs of boots, when fewer layers wait |
| D11 | No late admission while one request runs, four Sparks | `2026-12-26-solo-concurrency-noops` | `19252c48423` | 0.4 to 0.6% with one request | +0.38, +0.60 and +0.63%, all three groups | Prose at 32 requests -1.5%, code at 16 -1.4%, inside the spread of +-1.6%, and the change does not act there. The reason given (the next step is queued 5.7 ms ahead) is reasoning, no trace | One trace on four Sparks: is the GPU ever idle between two steps with one request |
| D12 | Fewer reads split over experts: each expert in one run from the drive | `2026-12-28-one-spark-checks` | `433e0f70f9f` | 2.7% of the time that a layer waits for two or three experts | Two and three experts complete 2.8 and 2.7% sooner (868 batches) | One expert +0.3% later. Dropped because the W13 halves come later, "and a layer starts with those"; that cost was never timed. `2026-12-28-missing-experts-sooner` later found that the drive's last byte ends such a layer | `layer_bench.py` with 2, 3 and 5 missing experts, one run each only from two on |
| D13 | More drafts laid out than the last step asked for | `2026-12-26-draft-row-layout` | `4fb4e239318` | About 0.6% with four prose requests | Four prose requests +0.6% | Four code requests -1.6%. One boot; boots without it differ by 1.3% | Two boots on the repaired draft price |
| D14 | Kernels read missing experts where they arrive ("frames") | `2026-12-28-missing-experts-sooner` | `b8a02c9adf6`, `1f89ebc8fa6` | 0.3 ms a step on average | 36 us a layer with two experts to read and no guess under way. Prose 17.41 to 17.45 tok/s | Code 21.10 to 21.05, one boot each. Costs 146 MiB. The record says itself that it is not refuted for two or three missing experts | Two boots in which it acts only with two or three missing |
| D15 | The drafter's head with two blocks an SM from 240 rows | `2026-12-28-compiler-pragmas` | `77e4e1ee75d` | About 0.1 to 0.3 ms a step with 48 and more requests on four Sparks, calculated | 240 to 480 rows +10 to +17% (0.9 to 1.9 ms a launch) | 160 rows: -3.4 [-5.3, -0.6] in one run, +0.7 [-1.4, +1.3] in the other. Dropped as "not served" with 32 requests; four Sparks have 64 seats in the candidate. The head has since got a repair for its padding rows | 240 and 320 rows with two blocks on the repaired kernel |
| D16 | Index scorer in groups of six rows | `2026-12-28-kernel-limits-next` | `cc29f6b46e5` | A part of the index selection with several requests at long contexts | One request of 24 rows from 64K tokens +5 to +23%. Eight full requests at 256K: its loss against scoring all positions falls from 71 to about 4% | -10 to -33% in many other cases, most of them at 4,000 and 16,000 tokens; the -47% of the record is one request of six rows against scoring all positions. Why larger groups lose at short texts is not given | Item 11: groups that begin with each request, so that no size has to fit all |
| D17 | `mma_throughput` where it wins at some rows or only warm | `2026-12-28-mma-throughput` | `101393b6d39` | Tens of us a step | The drafter's partial scores on two Sparks, 24 to 32 rows, warm: +7.4% on average. The grouped 8-bit projection from 1,024 rows +1.6 to +3.1% (2.3 ms a launch) | The first one cold: -4.6% on average, three runs of 62 to 70 us, no cause. The second at 64 to 512 rows -0.1 to -0.9%. The index scorer at decode -4.7 to -6.2%: "the static schedule does not explain it" | Whether the drafter's 16 MB of weights are in the L2 when it runs; the projection with it only from 1,024 rows |
| D18 | Fewer blocks an SM for three small kernels | `2026-12-28-compiler-pragmas` | `77e4e1ee75d` | A few us a step | `mhc_post_collapse_norm` 64 rows, warm +5.5 to +10.8%. `engram_post_gate_blocked` 97 rows, warm +5.6 to +14.3%. `mhc_finalize_prefill` 200 to 207 rows, cold +3.8 and +4.9% | The norm at 1 to 8 rows -8 to -18% (cause known: one block a row). Engram at 6 rows on four Sparks -3.9 [-37.0, -3.3]. Finalize at 300 to 342 rows, warm -8 to -12%. **All in short trains of launches of 5 to 40 us, where one step of the timer is 3 to 4%** | Trains of 500 us at 6, 64, 97, 200 and 342 rows, then the limit only where it wins |
| D19 | The draft price in two parts, and no discount above 32 rows | `2026-12-28-draft-price-boots` | `744a9e4cc81` | 0.5 to 1.3% in single groups, by replay | Two copies +1.3%, two ordinary requests +0.5%, eight mixed +0.8 +-1.3%. Without the discount eight that partly copy +0.7% | Each setting costs other groups as much or more; without the discount eight copies -5%. Why is not given | A replay that chooses by the share of copied rows |

**In use or on its way, though something got slower and nobody knows why:**

| What | Branch | Gain | Unexplained loss | What settles it |
|---|---|---|---|---|
| Free memory sorted by half, three Sparks | `2026-12-28-freed-pages-on-cpu-lists` (`61dfd9e967e`) | Decode +0.7 to +1.3% | Long prompts take 0.7 to 0.9% longer, in all three repeats | `read_write_halves.sh`, two minutes on one node. Never compiled or run. Planned on dgx4, 29 December, about 05:15 UTC |
| Prompt gaps | `2026-12-28-prompt-gaps-r13` (`ea3d4662c8c`) | Prompts from 48K tokens 0.6 to 0.8% sooner | Four code requests decode 1.3 and 2.0% slower, in both boots. Four prompts of 10K tokens at once: last first token after 36.2 to 65.1 s, with and without it | Arms `even-code-1` and `gaps-code-1`, planned for the long-prompt window on dgx4 |

**Left out, because the cause is shown:** all drafter experts in memory (192 slots fewer, more reads); each layer's weights or experts in one half (`2026-12-27-layer-memory-layout`, `2026-12-28-layer-experts-in-one-half`);
sorted memory on one Spark; the draft price by experts (accepted drafts' experts are needed anyway); lending the KV memory (gains only by dropping conversations); the CPU's page lists (works, a change in code was preferred);
three of the four changes for missing experts (the drive sets the pace); chunks of 60,000 tokens (446 experts fewer; two chunks a layer replace them); the half-life of the counts (best case 0.2%, confirmed by later replays);
sending every step of up to 60 rows over all positions (item 11 has the reason); copy drafts that learn edits (they repeat by chance; new recorded traffic would reopen it).

### Without a line in the overview

Open changes that `README.md` in this folder does not list yet: `2026-12-28-attention-route`, `2026-12-28-one-spark-tile-starts`, `2026-12-29-copied-text-ahead-for-candidate-91`, `2026-12-29-counts-of-copies`, `2026-12-29-dead-expert-rows`, `2026-12-29-draft-price-for-candidate-91`, `2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`, `2026-12-29-idle-thread-error-on-proven`, `2026-12-29-idle-thread-off-the-ring`, `2026-12-29-kernel-limits-for-candidate-91`, `2026-12-29-l2-marks-in-stream`, `2026-12-29-locked-host-memory-r16`, `2026-12-29-long-last-chunk`, `2026-12-29-memory-of-many-lengths`, `2026-12-29-memory-tests-beside-others`, `2026-12-29-middle-prompts-on-proven`, `2026-12-29-prepare-next-turn`, `2026-12-29-prompt-gaps-for-candidate-91`, `2026-12-29-prompt-gaps-on-victims`, `2026-12-29-prompt-scores-in-pieces`, `2026-12-29-prompt-victims-last-step`, `2026-12-29-proven-additions`, `2026-12-29-proven-next`, `2026-12-29-proven-without-sparse-pool`, `2026-12-29-read-ahead-in-attention-for-candidate-91`, `2026-12-29-reader-takes-over-all-reads-for-candidate-91`, `2026-12-29-remove-sparse-pool`, `2026-12-29-settings-buffers`, `2026-12-29-settings-buffers-for-candidate-91`, `2026-12-29-slots-back-with-all-lists`, `2026-12-29-slots-before-scraps`, `2026-12-29-slots-before-scraps-on-freed-memory`, `2026-12-29-two-pass-head-for-candidate-91`.

## 1. In the candidate

All their code is in `exp/2026-12-27-candidate-91`. The commits named are the ones there.

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-26-draft-row-price` | `2c9a62f55d2` | in the candidate | `76e761076a0`. A draft row is priced by what it reads. The fixed price of `2026-12-28-fix-draft-price` is to follow it |
| `2026-12-26-expert-read-options` | `b40f7011ef6` | in the candidate | `fd9ff7f4456`. A prompt of 117,000 tokens 119 to 50 s, decode +3 to +15% |
| `2026-12-26-one-spark-seats` | `d1f446b3c8f` | in the candidate | `a59e866f6ad`, `d1f446b3c8f`. Eight seats on one Spark |
| `2026-12-26-prompt-memory-slots` | `05c109ef184` | in the candidate | `ce02c24c12e`. The experts get the memory that long prompts leave |
| `2026-12-26-resident-experts-gpu-memory` | `7d75d5554a4` | in the candidate | `453555c82c6`. Expert slots in GPU memory; two Sparks read long prompts about 25% faster |
| `2026-12-26-tp1-tp2-prefill-batch` | `f279b39f941` | in the candidate | `f279b39f941`, results in `dc3f0229c6f`. Chunks of 16,000 tokens on one Spark: prompts 1.5 to 1.9 times as fast, decode 5 to 8% slower; replaced there by lent slots. Two Sparks stay at 16,000. See "Proof" |
| `2026-12-27-bos-distance` | `8b40703b0a7` | in the candidate | `8b40703b0a7`. Records: the collapse at the first token has no safe distance |
| `2026-12-27-bos-expert-block` | `e415bf3152f` | in the candidate | `967db350594`. A collapsed row is computed again |
| `2026-12-27-candidate-91` | `274d3c7a116` | in the candidate | The candidate itself, r18 (`274d3c7a116`) |
| `2026-12-27-grammar-mask-wire` | `29c33f6f93f` | in the candidate | `da489945061`, `29c33f6f93f`. The grammar mask does not delay steps at 10 Gb/s |
| `2026-12-27-one-spark-limits` | `9dbbe3a3e57` | in the candidate | `9dbbe3a3e57`. Measurements: a copy limit of 30 and chunks of 60,000 tokens were not taken. For both see "Not to forget" |
| `2026-12-27-page-kind-sort` | `3f2a389ebd7` | in the candidate | `098aa630edf`. Free memory is handed out one half at a time; four Sparks +0.6 to +1.0% decode |
| `2026-12-27-redraw-refused-tokens` | `aaf4101a537` | in the candidate | `da489945061`, `aaf4101a537`. Tokens that the grammar refuses are drawn again |
| `2026-12-27-skip-prepared-experts` | `ced4988a56e` | in the candidate | `93d1df5b0a2`. A start reads the prepared expert files only |
| `2026-12-27-stop-drafts-at-end` | `0eddb5d2a14` | in the candidate | `08090aa256b`. Drafts end at the end token |
| `2026-12-27-temp0-repeatability` | `74cc24bd406` | in the candidate | `d7b62e9215f`, `885ee43ab3f`. The rare change of answers on two Sparks is cured |
| `2026-12-28-candidate-91-fixes` | `f47377a9336` | in the candidate | `f47377a9336`, merged by `6a1560a3d70`. Tests and fixes for r15 |
| `2026-12-28-drive-save-imports` | `71b076bbc25` | in the candidate | `3e6e094f695`. Nothing is imported on the thread of a drive transfer. One later commit, `71b076bbc25`, is a record only and not in the candidate |
| `2026-12-28-early-constant-reads` | `6c86d696c80` | in the candidate | `710e9b79f92`. No constant reads of buffers that the kernel before just wrote. See "Proof" |
| `2026-12-28-even-misses-r13` | `1ffdec0efaa` | in the candidate | `45182f57d33`. First token 4.6 to 8.2% sooner above 100,000 tokens on one Spark |
| `2026-12-28-faster-start` | `497b0ec05d5` | in the candidate | `8dd3f5d831d`, `3d45fb1a292`, results in `5392aa579d8`. A warm start is 8.4 to 10.9 s shorter on one and two Sparks. See "Proof" |
| `2026-12-28-fix-memory-count` | `b43785f1423` | in the candidate | `b43785f1423`. Memory that moves between slots and prompts stays off other CPUs' lists |
| `2026-12-28-fix-tall-expert-kernels` | `c9fdc342ef1` | in the candidate | `85ff3fa85fd`, `c9fdc342ef1`. The 96-row expert kernels run again on one and two Sparks. See "Proof" |
| `2026-12-28-idle-expert-loads` | `e6be0c05195` | in the candidate | `1b314e34d5d`, `78ff03687e6`. Common experts are read back while nothing runs |
| `2026-12-28-idle-reads-after-an-answer` | `5aff3c52cf7` | in the candidate | `5aff3c52cf7` came in together with `2fe5b7949ad`, which takes it back, so it does nothing. **Its fault:** its reads start on a thread that the ring does not accept. Merge it nowhere without `338894b2e36` |
| `2026-12-28-offload-test-context` | `7aefdc53d2e` | in the candidate | `8187fc640e3`, `970a1a1f806`. Repairs tests; 19 of them passed in the image. See "Proof" |
| `2026-12-28-one-spark-decode` | `46ee1b2cb28` | in the candidate | `9e6aa4fc667`. One Spark: +7.6 to +9.9% with one request, +4.8 to +6.1% with four. Two Sparks: boots to come |
| `2026-12-28-pair-counts-8192-rows` | `602feeb9b19` | in the candidate | `602feeb9b19`. The pair counts remember 8,192 rows. By replay 1% fewer misses; never booted alone, only with the rest of the proven branch |
| `2026-12-28-pair-counts-on-decode` | `cd732d1bfbc` | in the candidate | `51e9076626d`. The pair counts by row. Boots of the earlier form `f929ebe81e6`: faster in nine of eleven groups; four copying requests 5.2% slower |
| `2026-12-28-prompt-buffers` | `8c1349b4b39` | in the candidate | `1972a1d57b8`. Prompt buffers are kept for 4,096 rows; 126 more experts |
| `2026-12-28-prompt-experts-weight` | `840ec68f5be` | in the candidate | `840ec68f5be`. Common experts are held at 1/6. By replay; never booted alone, only with the rest of the proven branch |
| `2026-12-28-prompt-victims` | `31d684bda55` | in the candidate | What a prompt evicts (`8262b18c686`), as `2026-12-29-prompt-victims-for-candidate-91`. Its record goes on: a pair of boots on dgx4 by 06:35 UTC on 29 December |
| `2026-12-28-retire-nccl` | `2ee205cfc40` | in the candidate | `0d3b1c3969b`. The custom NCCL build is gone |
| `2026-12-28-send-guesses-merge` | `70ec6b61c2d` | in the candidate | `734dfadaa6c`, `70ec6b61c2d`. Guesses for the next layer are sent while the CPU waits |
| `2026-12-28-start-check-copy` | `b4cd13b7a3b` | in the candidate | `33af6fe66c8`. Checked experts are copied into memory that the CPU has written first |
| `2026-12-28-tall-prompt-kernels` | `039893c7bb0` | in the candidate | Under other commits: `85ff3fa85fd` and `c9fdc342ef1` are the same patches. Prompts from 29,000 tokens 0.9 to 2.0% sooner |
| `2026-12-28-wait-for-shared-rows` | `308771bcfcd` | in the candidate | `308771bcfcd`. Waits for the second half of the shared expert. See "Proof" |
| `2026-12-29-display-reserve-in-pieces` | `3645d57d730` | in the candidate | `a73fc663093`, `75989dd1482`, `5e13a3d8015`. The vocabulary tables may lie in several pieces of the memory reserved for the display (F3). On dgx1 with its real screen all tables fit, before 442 MiB did not. No word of the tables changed in 19 comparisons while the screen was used. An engine started with it on dgx1: 0.51 GiB less ordinary memory |
| `2026-12-29-drop-buffers-when-idle` | `3651ab80de7` | in the candidate | `b1d67e59724`, record `3651ab80de7`. A dropped prompt buffer waits for the GPU. Unit tests show the fault without it |
| `2026-12-29-fix-continued-turns` | `d9f20f03f4d` | in the candidate | `b6ea48ddfba`. A next turn's rows see their whole window. All 15 new rows attend to the positions of the model's own code, without it 1 of 15; 18 of 50 tests fail without it, none with it; two boots at the same speed. Its first rule, answers clearly nearer to the reference, was **not met** (13 of 19 nearer) and was replaced by this check, because the distance measures mostly something else. A stricter comparison is ready on `2026-12-29-continued-turns-one-boot`. In r16. One later commit, `d9f20f03f4d`, repairs a test and is **not in the candidate**; the second tip of the proven branch has it |
| `2026-12-29-freed-memory-for-candidate-91` | `b749cfca4b8` | in the candidate | `48d4f7a4829`: 5,781 slots, memory that kernels read is locked and registered. In its first form (`dc0597a3b74`), two boots each: one request +1.2 to +2.1%, four +4.0 to +4.3%, same answers. As one build with the proven branch: one boot on dgx4, 41 of 41 answers as recorded. **Not shown: its speed on this base, and a first start with an empty kernel cache;** a prompt of 41,227 tokens took 22.3 s instead of 19.9. Two ideas for more slots are counted in `b749cfca4b8` |
| `2026-12-29-memory-on-one-cpu` | `e184efd5057` | in the candidate | `fc2160b3216`, merged as `a34616dabea` on the second tip. One Spark, two boots: 0.55 to 1.0 GiB more free at the lowest point, first start 62 s shorter. **Without it a first start with an empty kernel cache was stopped by the memory guard on dgx1 and on dgx2** (`bcdd23f663f`); with it and the display's reserve it came up on dgx1 |
| `2026-12-29-one-spark-decode-gains` | `df7f0fe0914` | in the candidate | `df7f0fe0914`: `2026-12-28-one-spark-decode` and `2026-12-28-even-misses-r13` alone on r15, alone. |
| `2026-12-29-prompt-victims-for-candidate-91` | `2fe5b7949ad` | in the candidate | `2fe5b7949ad`. What a prompt evicts, on the proven branch, with the pair counts by row, their 8,192 rows and the weight 1/6. One Spark, two boots with it and one without: first token 13 to 17% sooner at 1,500 to 4,000 tokens. **Price:** answers after it decode slower, by 1.3 to 6.2% after 3,000 to 30,000 tokens. 292 unit tests passed |
| `2026-12-29-proven-second-tip` | `5275374613e` | in the candidate | The proven branch with `2026-12-29-memory-on-one-cpu`, `-slot-count-of-a-failed-move` and `-drop-buffers-when-idle`, and three repairs of tests (`2998284687f`, `af6ae1f1084`, `d9f20f03f4d`) |
| `2026-12-29-reads-after-moves` | `804dda3aca1` | in the candidate | `16c1ccecd16`. A newly read expert goes into a slot only after the move that fills it. Before, a late move could overwrite it, and the slot kept a wrong expert: in the candidate from `bae5b789e48`, 26 December, to r16. This was F4. The new test fails without it and passes with it. In r17. **No engine has run it** |
| `2026-12-29-remove-two-phase-load` | `e22e926fca2` | in the candidate | `656a494623c`, merged as `e22e926fca2`. Takes out 1,407 lines that no served profile uses. 301 unit tests alone, 376 with the window blocks. In r16. **No engine has run it on its own** |
| `2026-12-29-slot-count-of-a-failed-move` | `3a95a3b2cfe` | in the candidate | `b76f61c2829`, record `3a95a3b2cfe`. The slot count is right after a failed move. No effect on what is served today |
| `2026-12-29-slots-in-gpu-memory` | `65695624919` | in the candidate | `1fc90644672`, `b2f0913fb00`, merged as `74b3f5010d3`. The setting `slot_memory` and the slots in locked host memory are gone; what is served stays the same. Unit tests as on the base; the kernels' own tests were stopped before their end. No engine had run it alone |
| `2026-12-29-start-checks-package` | `eaddb98d868` | in the candidate | `1ffb8e50a8e`, merged as `eaddb98d868`. A start is refused when the engine would run another package than the checkout's, and the code that runs is recorded. 1,393 host tests. In r16. No engine was started with it |
| `2026-12-29-start-token-rows` | `37a959b6c05` | in the candidate | `74562f30d7f`, merged as `37a959b6c05`. The row of a start token that the model wrote is no longer computed again (F1). 165 unit tests passed. No engine had run it alone |
| `2026-12-29-tests-wait-for-the-gpu` | `b75231f60f7` | in the candidate | `4f74fddee2c`. Tests, and the engine before it shortens a prompt's buffers, wait for the GPU. Beside a load 0 of 216 cases failed, 48 of 54 before |

## In the candidate: where proof is thin

**Correction.** The first version of this page said that the first and the third change below had no results, and that the tests of the second had never run in the image. That was wrong. It had read the older copies of
their records on their own branches; the candidate has the newer ones. All three are proven for what is served. What is still missing is small:

| Change | Proof in the candidate | Missing | What can supply it |
|---|---|---|---|
| `2026-12-28-faster-start` | Warm start, two boots each with and without: one Spark 84.3 to 75.7 s and 77.9 to 69.5 s (64 KiB pages); two Sparks 85.7 to 74.8 s, one boot each | The gain on two Sparks with 64 KiB pages, and on three and four | The arm `base` of the two-Spark window gives the time of such a start, not the gain: no arm there is without the change |
| `2026-12-28-offload-test-context` | 19 passed in the image of r12 with this code over it (dgx1, 28 December). The 30 tests of `test_kv_saved_slots.py` passed on the node itself | `test_kv_saved_slots.py` in the image, where it can load since `970a1a1f806` | No boot needed: `run.sh` of `2026-12-29-remove-two-phase-load`, about 2 minutes, runs all three files |
| `2026-12-26-tp1-tp2-prefill-batch` | One Spark, two boots each: prompts +50.6 to +89.1%, decode -4.7 to -8.3%. Lent slots took its place there. Two Sparks stay at chunks of 16,000 tokens | Nothing for what is served | - |

Three others have less behind them than these:

| Change | Proof in the candidate | Missing | What can supply it |
|---|---|---|---|
| `2026-12-28-early-constant-reads` | Kernel tests with the sizes of all shapes, same bytes | Any engine run | Every boot on r15: `base` of the two-Spark window, `old` of `visit.sh` (`2026-12-29-memory-of-middle-prompts`) on one |
| `2026-12-28-fix-tall-expert-kernels` | One Spark: prompts from 29,000 tokens 0.9 to 2.0% sooner | First token on two Sparks above 2,048 rows | `base` of the two-Spark window gives the times, not the gain: no arm there is without the change |
| `2026-12-28-wait-for-shared-rows` | Unit tests: 17 passed, and they fail without it | An engine run on two Sparks | The two-Spark window: every question is asked twice in a boot and has to get the same answer |

By its record, r15 as a whole still waits for its image and the full test suites.

## 2. Proven, on its way

On `exp/2026-12-29-proven-for-candidate-91`, not in the candidate yet. "No engine" means that the tests are done and the one boot that the branch's rule asks for is not.

| Branch | Tip | State | What is known | Next step | When |
|---|---|---|---|---|---|
| `2026-12-29-proven-additions` | `f5168850641` | proven | Small things for the proven branch: the test of the second half of a missing expert, the memory writeup, the end of the record of the guesses | Its tests, then onto the proven branch | No time agreed |
| `2026-12-29-proven-for-candidate-91` | `84301477269` | proven | **Handed over for the third time on 29 December at 03:45 UTC, as `84301477269`:** r18 and the shared window blocks, the pool of KV values removed, the prompt gaps, the settings buffers, the reader's repair, repairs of tests, documents; the profile of one Spark has 5,869 slots. Its code booted on dgx1 as `1e6f109fa1a`, two starts, 55 of 55 recorded answers. The first two hand-overs, `537981faad1` and `5476c4f6747`, are r18 | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-proven-next` | `84301477269` | proven | The branch on which the rounds are joined. `84301477269` of it is handed over; the next is `2026-12-29-round-four` | `2026-12-29-round-four` comes on it | 29 December, by 07:30 UTC |

## 3. Open

Measured or tested in part, or not at all. The next step is what is missing. "No date" means that no record names one. "Replay" is a simulation with recorded routes.

| Branch | Tip | State | What is known | Next step | When |
|---|---|---|---|---|---|
| `2026-12-28-attention-route` | `e7657ca7cef` | open | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-attention-limits-for-candidate-91`. Kernels: at most 0.4 to 1 ms a step. No engine has run it. | In its clean form | See there |
| `2026-12-28-copied-text-on-decode` | `bd8c19fcc55` | open | Experts of copied text are read ahead (`8192954d4fe`). Unit tests. No engine has run it alone. It has the faults F5 and F11 | In its form for the candidate, `2026-12-29-copied-text-ahead-for-candidate-91` | See there |
| `2026-12-28-copies-during-prompts` | `0149619ed2d` | open | Slots that the drive writes (`c1c081abcf3`). No engine has run it. | Item 1 of "Not to forget" | After the long-prompt window on dgx4, 29 December |
| `2026-12-28-fix-draft-price` | `a63c35b9f47` | open | Fixed price of a draft row (`a63c35b9f47`). Replays and unit tests. | As `2026-12-29-draft-price-for-candidate-91` | See there |
| `2026-12-28-fix-gpu-host-reads` | `baf63c64b72` | open | Locked host memory for SparkNet (`8e590b602fd`). Its image `exp-candidate-91-r15-locked` is built on dgx2 and tested on one node: 133 of SparkNet's tests and 16 of the package. No engine has run it | As `2026-12-29-locked-host-memory-r16` | 29 December, by 04:10 UTC |
| `2026-12-28-head-middle-pass` | `6265fcda949` | open | A middle pass in the output head (`dc0a229f609`). Never compiled or run. | Item 8: fit 512 directions, compile, test | After the eviction boots |
| `2026-12-28-hold-last-step` | `d62773ca095` | open | Experts of the step before are evicted last (`c0c41aece75`). Replays. `d62773ca095` repairs a fault: a layer that had not run yet held everything. | Its own form with the repair on the common tip of the next round, then two boots with it and two without | 29 December, by 12:00 UTC |
| `2026-12-28-kernel-limits-by-shape` | `16632be0d96` | open | `7ccd30479d9`. Kernels of all shapes timed. For the candidate: `2026-12-29-kernel-limits-for-candidate-91`. No engine has run it. | In its form for the candidate | See there |
| `2026-12-28-kv-staging-memory` | `125755e1230` | open | `125755e1230`. Not measured. So far not needed: 5.5 million GPU copies had no wrong word | None | Only if a copy from ordinary memory is ever found wrong |
| `2026-12-28-mma-throughput` | `a44688d3d80` | open | `101393b6d39`. 38 kernel configurations faster, same bytes. No engine has run it. | Two boots with and two without on four Sparks | No date. First free time of all four Sparks |
| `2026-12-28-one-spark-tile-starts` | `47fc2b80e3b` | open | `2026-12-29-expert-tiles-one-spark` in the form for the combined branch. No boot yet. | First boot of `2026-12-29-one-spark-test-build` | No date. After the unit tests of that build |
| `2026-12-28-prefetch-fill-rate` | `43ba32396bb` | open | `f673afb8e80`. One Spark, two boots: level with one request, +0.9% with four. | `tools/dgx.sh ring`, about 70 minutes | No date. First free time of all four Sparks |
| `2026-12-28-prompt-gaps-r13` | `e8cc3726750` | open | `9898f30a6fa`. Two boots: 0.6 to 0.8% sooner from 48,000 tokens. For the candidate: `2026-12-29-prompt-gaps-for-candidate-91`. Missing: four code requests were 1 to 2% slower in both, not explained | Four code requests repeated in one boot each: arms `even-code-1` and `gaps-code-1` | Long-prompt window on dgx4, 29 December |
| `2026-12-28-send-guesses-copy-kernel` | `fc0faffed7c` | open | Experts are copied by a kernel (`fc0faffed7c`). One short screen: 20.111 tok/s against 20.019. | Item 5: two boots with and two without | Once the cause of the late copies is known |
| `2026-12-28-shared-expert-before-routes` | `5e473454b79` | open | `5e473454b79`. Passed its tests on r10, never timed; at most 2 ms a step. | Item 6: the same with an event in the native reader | With the boots of the reads beside a decode step |
| `2026-12-28-shared-kv-blocks-no-memory` | `d97761c1a02` | open | `7c5b8fb938d`. Two boots each: decode +0.7 to +1.2% with one request, +1.8 to +2.6% with four. For merging: `2026-12-29-shared-window-blocks-on-proven`. | Two Sparks: arm `all`. Four: `ring.sh four`. For the candidate: `2026-12-29-shared-window-blocks-on-proven` | Two-Spark window, dgx1 and dgx2, 29 December, about 03:15 to 07:30 UTC; ring: no date |
| `2026-12-28-staging-in-huge-pages` | `bf2cd6c9bce` | open | `bf2cd6c9bce`. With 4 KiB pages handing 8 MiB to the drive takes 49 us instead of 92. **With 64 KiB pages, which we serve, no huge pages and the same read times** | None on nodes with 64 KiB pages | Only for 4 KiB pages |
| `2026-12-28-two-chunks-a-layer` | `bdb020dc6e6` | open | `17f6ca4d443`. 110 unit tests passed. No engine has run it. | Item 2 of "Not to forget" | After the long-prompt window on dgx4, 29 December |
| `2026-12-28-two-pass-head` | `4fb835315f5` | open | `43cc108a1cf`. The head in two halves, read in two passes, one candidate a row: 0.9% of a step on one Spark (1.3 of about 142 ms), one boot, not visible in tokens a second, same answers. In our recorded stack `bc9c20312fd`, not in the candidate. For the candidate: `2026-12-29-two-pass-head-for-candidate-91` | In its form for the candidate, `2026-12-29-two-pass-head-for-candidate-91` | See there |
| `2026-12-28-two-spark-prompt-plan` | `653cf0ef7ee` | open | `42804f6b4a7`. Arithmetic only. No test, no boot. | The plan itself: arms `all` and `no-plan`. The order of its last chunk is not in them | Two-Spark window, dgx1 and dgx2, 29 December, about 03:15 to 07:30 UTC |
| `2026-12-29-attention-limits` | `2c7a7ae3682` | open | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-attention-limits-for-candidate-91`. `2c7a7ae3682`. Kernels timed and tested. No engine has run it. | In its clean form | See there |
| `2026-12-29-attention-limits-for-candidate-91` | `15c77185c31` | open | `a386d625901`. The clean form of `2026-12-29-attention-limits` and `2026-12-28-attention-route`, on the proven branch and the kernel limits. Kernels timed, unit tests passed, level on one Spark. | A proof on three or four Sparks. On one Spark decode is level | 29 December, the first ring slot after 08:00 UTC, by 12:00 |
| `2026-12-29-attention-pair` | `c3946b0503a` | open | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: **clean branch missing** for `f44c0998005`, parked until the kernel limits are in the candidate. `f44c0998005`. The live rows choose the attention kernel. Unit tests passed, not timed | A clean branch on `2026-12-29-attention-limits-for-candidate-91`, then time it | Parked. Starts again once the kernel limits are in the candidate |
| `2026-12-29-compile-process-memory` | `aefc8f2fe68` | open | `471c2f45789`. One GiB is counted for a compile process, so nine can run. | The boot of `2026-12-29-memory-round-two`, which has it | 29 December, dgx3, about 06:15 to 07:10 UTC, by 07:50 at the latest |
| `2026-12-29-copied-text-ahead-for-candidate-91` | `a657d55e901` | open | `917f98738c9`. Experts of copied text are read ahead, in the form for the candidate, with `5aff3c52cf7` taken back and F11 repaired. Expected: 0 to 5% with one copying request, level with four. Its unit tests passed (`224d97120ce`); no engine has run it | Its unit tests on this base by 06:00 UTC; then one row of six boots with `prompt-victims-last-step`, each alone against the same base | 29 December, by 10:00 UTC |
| `2026-12-29-copy-length` | `23ceb0d4cad` | open | How long a copy may be (D3). Replays: with pair counts by row the length of a copy no longer costs later work. Client, step log and scripts are ready, no engine has run | Boots with 15, 20, 24 and 30, and one without copying | No time. It is not in the order of dgx4 to 07:20 UTC |
| `2026-12-29-counts-of-copies` | `144b9460a3f` | open | `144b9460a3f`. The rows of copied text are counted apart. Replay: 3.1 to 3.6% fewer misses after copying. | Unit tests, then an arm of the boots of `2026-12-29-copy-length` | With those boots |
| `2026-12-29-dead-expert-rows` | `3036be00ac2` | open | What padding rows cost in the expert kernels: with four Sparks 130.9 us for one row alone, 148.5 with five padding rows beside it, up to 0.7 ms a step by calculation. A kernel change is written (`fe0b7f3c7d3`, `b3978749a04`); nothing timed yet | Compile and time it on dgx4 from about 06:45 UTC, then a ring together with the kernel limits | 29 December, by 12:00 UTC |
| `2026-12-29-draft-price-for-candidate-91` | `9e6b8ef9845` | open | `590d3bfbd3e` merged with r18. The fixed draft price alone. Unit tests passed; its boots run on dgx4, two with it and two without, to about 04:55 UTC | Two boots with it and two without on dgx4 to about 04:55 UTC; if they prove it, it joins `2026-12-29-round-four` | 29 December, by 07:30 UTC |
| `2026-12-29-expert-slots-one-way` | `16375477a27` | open | `2026-12-29-pair-eviction-only-way` and `2026-12-29-prompt-plan-only-way` together. | As the two branches it joins; image and profile change together | After the two-Spark window, if both hold there |
| `2026-12-29-expert-tiles-one-spark` | `f7907dfdfd7` | open | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`. `f7907dfdfd7`. Kernels +0.7 to +18.6%. No boot yet. | In its clean form | See there |
| `2026-12-29-expert-tiles-one-spark-alone-for-candidate-91` | `05d7cdb0092` | open | `45bd6f129d8`, on the common tip of the next round. Kernels +0.7 to +18.6%; level in the engine on one Spark. No boot yet. | The boot of `2026-12-29-round-four` on dgx4 at about 06:20 UTC, then its hand-over | 29 December, by 07:30 UTC |
| `2026-12-29-expert-tiles-two-sparks` | `baec2492a8f` | open | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-expert-tiles-two-sparks-for-candidate-91`. `baec2492a8f`. Kernels +1.0 to +14.6% at 205 to 1,023 rows. | In its clean form | See there |
| `2026-12-29-expert-tiles-two-sparks-for-candidate-91` | `9ba34a8b6a1` | open | `a32b5813ab1`, `fe94509683c`. The clean form of `2026-12-29-expert-tiles-two-sparks`. Kernels +1.0 to +14.6% at 205 to 1,023 rows. Unit tests passed (239). | Arm `all`, first token at 205 to 2,000 rows | Two-Spark window, dgx1 and dgx2, 29 December, about 03:15 to 07:30 UTC |
| `2026-12-29-idle-thread-error-on-proven` | `9e62dfee5ad` | open | `9e62dfee5ad`. Only that log line, on the proven branch. Its test has not run | Its test | No time agreed |
| `2026-12-29-idle-thread-off-the-ring` | `6b3af52e8ad` | open | `338894b2e36` takes `5aff3c52cf7` back, whose idle thread ended in four of four boots; `6b3af52e8ad` logs such an end. Its test has not run | Its test; merge it wherever `5aff3c52cf7` is | Now |
| `2026-12-29-index-all-positions-alone-for-candidate-91` | `36c8a4c2eeb` | open | `6df629fb3a5`, `deaadc2aa12`. Decode steps of up to 96 rows score the index over all positions, with the repairs of both scorers and their test, without the other kernel limits. Timed on dgx1: with four requests at 256K 1.39 ms a step instead of 2.66. By calculation 0.3 to 0.5% of a step on one Spark, 1.2 to 2.6% on four. Unit tests passed; no engine has run it | The boot of `2026-12-29-round-four` on dgx4 at about 06:20 UTC, then its hand-over | 29 December, by 07:30 UTC |
| `2026-12-29-kernel-limits-for-candidate-91` | `27efa145f7f` | open | `62dfc80dcac`. The kernel limits by shape on the proven branch, conflicts resolved. Level on one Spark, 67 of 67 answers the same. All tests passed. | A proof on three or four Sparks. On one Spark decode is level | 29 December, the first ring slot after 08:00 UTC, by 12:00 |
| `2026-12-29-know-the-next-step` | `74b527be275` | open | Which experts and drafts the next step needs. Replays: own use counts for each request +7.3% with four requests, nothing fitted; names from the next layer's attention +2.6 to +3.7% with one, hit rates assumed; fitted guesses +1.3% with one, +12.4% with four. No code | Build the own use counts on the proven branch | First of the parked ones to build |
| `2026-12-29-l2-marks-in-stream` | `82cd9c0365c` | open | `5911d4ddadf`. In prompts, mHC takes its marks off the L2 cache inside the stream, so copies on other streams no longer wait until attention is over. For one and two Sparks. 277 unit tests passed. | A timing on dgx2 by 03:57 UTC; then a boot on dgx4 | 29 December, by 07:45 UTC |
| `2026-12-29-last-chunk-two-sparks` | `1c05533e137` | open | Joins `2026-12-28-two-spark-prompt-plan` and `2026-12-28-prompt-victims` with one rule for the last chunk (`1c05533e137`). Simulated. | Unit tests, then prompts of 30,000, 60,000 and 120,000 tokens with and without | After the two-Spark window, if the plan holds there |
| `2026-12-29-late-copies` | `1f4dded9f8c` | open | Why copies finish late in a prompt. Measured on dgx4: experts read during attention reach their slots only when attention ends. Ruled out: the main stream's wait, small copies, the memory domain, a shared stream, stream priority. Cause, by a probe without an engine: attention resets the marks of the whole L2 cache, and copies wait for that. The repair is `2026-12-29-l2-marks-in-stream`, whose record names the cause | See `2026-12-29-l2-marks-in-stream` | See there |
| `2026-12-29-locked-host-memory-r16` | `c79dd26f9b1` | open | `c3c21eca498`: `2026-12-28-fix-gpu-host-reads` merged with r17. No engine has run it | Two boots of the two-Spark window | 29 December, by 04:10 UTC |
| `2026-12-29-long-last-chunk` | `8f2c6fd5523` | open | `8f2c6fd5523`. The remainder of a long prompt joins its last whole chunk, on one Spark; on `2026-12-29-read-ahead-in-attention-for-candidate-91`. By calculation 16.8 instead of 20.0 s at 40,000 tokens, 2% sooner at 350,000. Written, no test and no engine has run | Its unit tests by 07:20 UTC; then two boots with it and two without | 29 December, by 11:00 UTC |
| `2026-12-29-memory-of-many-lengths` | `4753ab7e234` | open | `d63ddff56a0`. The memory of prompt steps comes from one block, whatever their length (F2). Replay: 0.55 GiB kept instead of 9.8. **On one Spark not needed:** there the memory falls by 0.83 GiB at most and then stays, and the block costs 0.7 GiB. Two Sparks are still to be measured | Two Sparks: the measurement at the end of boot `base-2`. One Spark: parked | 29 December, by 05:00 UTC |
| `2026-12-29-memory-of-middle-prompts` | `257ccd3ae77` | open | `d7755114d2d`. Unit tests passed. | In the form of `2026-12-29-middle-prompts-on-proven`, by the boot of `2026-12-29-memory-round-two` | 29 December, by 07:50 UTC, on dgx3 or dgx4 |
| `2026-12-29-memory-tests-beside-others` | `a6f6a8832c8` | open | `e5db10e087c`. A test of the node's free memory is left out when another container has changed that memory, and says so. Tests only | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-middle-prompts-on-proven` | `4b09c4f4151` | open | `4b09c4f4151`. The memory of middle prompts (`2026-12-29-memory-of-middle-prompts`) on the proven changes and the freed memory. Not run | The boot of `2026-12-29-memory-round-two`, which has it | 29 December, dgx3, about 06:15 to 07:10 UTC, by 07:50 at the latest |
| `2026-12-29-one-eviction-rule` | `1e68e7e569d` | open | `4114a289bc9`. Replays. Not compiled yet. | Two boots with it and two without on one Spark, together with the other eviction rules. The last commit `4114a289bc9` needs its own look | No time agreed; after the hold of the step before |
| `2026-12-29-pair-eviction-only-way` | `47a3fb6cf0d` | open | `8fadd7c299a`. Takes the setting `pair_eviction` out and evicts by pairs wherever experts live in slots. Written. No test, no boot. | Arms `all` and `no-pairs`; then a merge with the candidate, with which it conflicts | Two-Spark window, dgx1 and dgx2, 29 December, about 03:50 to 07:30 UTC |
| `2026-12-29-pair-weights-by-rows` | `13802da9a7a` | open | `4022855548d`. Replays. Not compiled yet. | Arm `all` on two Sparks. On one Spark two boots with it and two without, after the hold of the step before; the arm `whole` is out of tonight's boots | Two-Spark window, dgx1 and dgx2, 29 December, about 03:50 to 07:30 UTC; no time on one Spark |
| `2026-12-29-prepare-next-turn` | `1154f140b0e` | open | A record, no code: the next turn could be computed while the person reads. By estimate 4 to 7 s down to about 1 s with thinking on and no tools | The client's test, 5 to 7 minutes in a boot | Parked; among the first to start again |
| `2026-12-29-prompt-gaps-for-candidate-91` | `4432f17ce20` | open | `3741804dc25`. The prompt gaps on the proven branch, conflicts resolved. **Git merges it wrongly with `2026-12-29-prompt-victims-for-candidate-91` and reports no conflict;** take `2026-12-29-prompt-gaps-on-victims`. Unit tests and the last decode repeats run | The unit tests and decode repeats that run | 29 December, by 03:30 UTC |
| `2026-12-29-prompt-gaps-on-victims` | `67072d2a6e6` | open | `6984e1ac858`, `dc461b7ec17`. Prompt gaps and the order of victims together, with the routes counted once and a test. **The branch to merge for both:** Git merges the two parts wrongly and reports no conflict | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-prompt-plan-only-way` | `59c08e6e049` | open | `79fbd19cd5a`. Takes the setting `prefill_next_use` out and plans every long prompt. Written. No test, no boot. | Arm `all` (`no-plan` was left out); then a merge with the candidate, with which it conflicts | Two-Spark window, dgx1 and dgx2, 29 December, about 03:50 to 07:30 UTC |
| `2026-12-29-prompt-scores-in-pieces` | `f1adb4e8469` | open | `8a04d7281bc`. Prompt scores (`prompt_logprobs`) are made in pieces of 256 rows, so that longer prompts find the same memory (F2). No score can change. 56 unit tests passed. No boot yet. | The boot of `2026-12-29-round-four` on dgx4 at about 06:20 UTC, then its hand-over | 29 December, by 07:30 UTC |
| `2026-12-29-prompt-victims-last-step` | `b568556e24f` | open | `29333e46035`. A prompt step keeps what the next 8 rows of the answer need instead of the next 60, on one Spark. By replay it takes back most of the price of `2026-12-29-prompt-victims-for-candidate-91`. | Its unit tests on this base by 06:00 UTC; then one row of six boots with `copied-text-ahead`, each alone against the same base | 29 December, by 10:00 UTC |
| `2026-12-29-proven-without-sparse-pool` | `1ae25c01fcf` | open | `d5a48a34fcc`. `2026-12-29-remove-sparse-pool` merged on the proven branch as handed over. Merges with r17. No engine has run it | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-read-ahead-in-attention-for-candidate-91` | `4527b01b6f7` | open | `17160276f6e`. A prompt layer's missing experts are read during its attention, with `2026-12-29-l2-marks-in-stream`, the prompt gaps and the reader's repair. Unit tests passed in the earlier form; no engine has run it. Merges with r18 and with the common tip of the next round | A visit of 25 minutes on dgx4 from about 06:55 UTC; then a decision on two boots with it and two without | 29 December, by 07:45 UTC |
| `2026-12-29-reader-takes-over-all-reads-for-candidate-91` | `375604330e8` | open | `6bebe3eac1d`. The reader has room for every queued read that a layer takes over; from the 65th on they were dropped without an error (F8). Nothing served meets it today | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-reads-beside-steps` | `b35472278ea` | open | Likely experts are read beside each step. Replays. No engine has run it. | Boots on one Spark: single prose and code, four at once, first token after a pause | No date. After the eviction boots, whose rules it builds on |
| `2026-12-29-remove-sparse-pool` | `54d39b28109` | open | `6c74dac48eb`. The pool of KV values shared by all conversations is gone, no served profile uses it. All unit tests pass. No engine on its own | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-second-half-after-its-wait` | `44726120504` | open | `74b9fd73223`. A test that no kernel reads the second half of a missing expert too early, on the proven branch. | Run it with the unit tests of the proven branch | With those tests |
| `2026-12-29-settings-buffers` | `2e53fde1ad9` | open | `91040fb8183`. One more buffer for a step's sampling settings: a late drafter could read those of a later step. By reading, no answer could change so far. The new test fails without it and passes with it. No engine has started with it | In its form for the candidate | See there |
| `2026-12-29-settings-buffers-for-candidate-91` | `65daafe6c23` | open | `61a0b4cc2ca`. The same as `2026-12-29-settings-buffers`, on r17. 482 unit tests passed (`674a5fe3018`). No engine has started with it | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-shared-window-blocks-on-proven` | `978373e31f2` | open | The shared window blocks and the ends of finished requests on the drive, merged on the proven branch (`7508dadefdc`, `ccae1396575`) without anything else. Its first form is measured, see `2026-12-28-shared-kv-blocks-no-memory`. This merge is untested | To arrive in the candidate, with `84301477269` | Handed over at 03:45 UTC on 29 December |
| `2026-12-29-slots-back-with-all-lists` | `ca4999f0542` | open | `c1ec049de0b`. Lent slots of one Spark come back sooner after a long prompt (F12). | The boot of `2026-12-29-round-four` on dgx4 at about 06:20 UTC, then its hand-over | 29 December, by 07:30 UTC |
| `2026-12-29-slots-before-scraps` | `504e5f5dfac` | open | `e2159fb8ba1`, `530e1d15f8a`. The expert slots are allocated before the loader gives the small free pieces back; in one start they had taken 10.6 GiB of them. 27 unit tests passed. No boot yet. | `2026-12-29-slots-before-scraps-boot`, 12 minutes on dgx4 | 29 December, about 06:35 UTC |
| `2026-12-29-slots-before-scraps-on-freed-memory` | `e4195b93366` | open | The same three commits on the freed memory. Not run | As that branch | With it |
| `2026-12-29-split-steps-in-bands` | `87ea78a4dab` | open | `87ea78a4dab`. Kernels up to +8.6% on three and +5.1% on four Sparks. | First token at 448, 512, 640 and 768 tokens on four Sparks, then three | No date. First free time of all four Sparks |
| `2026-12-29-two-chunks-on-read-ahead` | `2cf267fb86f` | open | `ff50a822383`. Two prompt chunks read a layer's experts once, on the read-ahead during attention. Nothing has run | Unit tests, then item 2 with it: `chain.sh` measures the prompt changes one on another | After the long-prompt window on dgx4, 29 December |
| `2026-12-29-two-pass-head-for-candidate-91` | `15fb5f501f7` | open | `731ad222926`, `96e45aeb9f1`. The head in two halves, two passes and one candidate a row, on the proven branch. It has all code of `2026-12-28-two-pass-head`, and F10 is repaired. Goes in only with a gain in tokens a second beyond the spread | Its unit tests by 07:30 UTC; then two boots with it and two without | 29 December, by 11:00 UTC |
| `2026-12-29-wide-steps-by-answer-rule` | `e7995587cca` | open | `f015b1dd696`. Replays. Not compiled yet. | Arm `all` on two Sparks. On one Spark two boots with it and two without, after the hold of the step before; the arm `whole` is out of tonight's boots | Two-Spark window, dgx1 and dgx2, 29 December, about 03:50 to 07:30 UTC; no time on one Spark |
| `2026-12-29-window-by-step-width` | `3b04a10a44a` | open | `3b04a10a44a`. Replays: +0.7% with four answers, +1.4% with eight. Not compiled yet. | Arm `all` on two Sparks. On one Spark two boots with it and two without, after the hold of the step before; the arm `whole` is out of tonight's boots | Two-Spark window, dgx1 and dgx2, 29 December, about 03:50 to 07:30 UTC; no time on one Spark |

## 4. Replaced

A later branch has the change or its better form. Checked by ancestry or by comparing the added lines, not by name.

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-28-better-draft-choice` | `46bd4894738` | replaced | By `2026-12-28-one-spark-decode` (experts of rejected drafts are kept) and `2026-12-28-fix-draft-price`. Its replays are only here |
| `2026-12-28-better-draft-choice-on-guesses` | `e33532bdc70` | replaced | As `2026-12-28-better-draft-choice`, on a later base |
| `2026-12-28-copied-text-ahead` | `dddc9e78422` | replaced | By `2026-12-28-copied-text-on-decode` |
| `2026-12-28-copy-price-on-decode` | `63408c3302a` | replaced | By `2026-12-28-fix-draft-price`, which has its finding, and `2026-12-28-prompt-experts-weight` (weight 1/6 instead of 1/16) |
| `2026-12-28-draft-budget` | `eeb8ed5e983` | replaced | By `2026-12-28-fix-draft-price`, same patch |
| `2026-12-28-draft-price` | `8d3fd236415` | replaced | By `2026-12-28-fix-draft-price`: a fixed price instead of a learned one. The learned one gave +1.5% in one boot and a first token 0.06 s later |
| `2026-12-28-draft-price-r12` | `c55785fab2b` | replaced | As `2026-12-28-draft-price`, on r12 |
| `2026-12-28-even-misses` | `d3a1e6b836c` | replaced | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-one-spark-decode-gains`. By `2026-12-28-even-misses-r13`, which is proven |
| `2026-12-28-experts-of-unverified-drafts` | `def6d634195` | replaced | By `2026-12-29-know-the-next-step`. Replay: +4 to +10% if the names were exact |
| `2026-12-28-freed-pages-on-cpu-lists` | `61dfd9e967e` | replaced | By `2026-12-28-fix-memory-count` (in the candidate) and `2026-12-29-memory-on-one-cpu`. Its Linux setting was not taken |
| `2026-12-28-kv-memory-for-experts` | `1ea0d9f557f` | replaced | By `2026-12-28-shared-kv-blocks-no-memory`, but only steps 1 and 3. Step 4 is left behind, see above |
| `2026-12-28-long-copies` | `73a45b58542` | replaced | By `2026-12-28-pair-counts-on-decode`, `-copied-text-on-decode`, `-one-spark-decode` and `-fix-draft-price`. Two boots: +3 to +6.6% in seven of eight groups |
| `2026-12-28-memory-for-experts` | `8ad5261c480` | replaced | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-freed-memory-for-candidate-91`. By `2026-12-28-one-spark-gains-64k`. Two boots with 4 KiB pages: +2.1 to +6.3% |
| `2026-12-28-memory-for-experts-r12` | `7fad8ed24e7` | replaced | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-freed-memory-for-candidate-91`. By `2026-12-28-one-spark-gains-64k` |
| `2026-12-28-memory-on-cpu-lists` | `40fcae348ac` | replaced | By `2026-12-28-fix-memory-count`, same patch, in the candidate |
| `2026-12-28-one-candidate-per-row` | `316556961ab` | replaced | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-28-two-pass-head`. By `2026-12-28-two-pass-head` (`52820df0c5d`) |
| `2026-12-28-one-spark-gains-64k` | `ce7cfb7224a` | replaced | By `2026-12-29-freed-memory-for-candidate-91`, the same without the older memory commit, and `2026-12-29-freed-memory-on-the-stack`. The results are in its record: one request +1.2 to +2.1%, four +4.0 to +4.3% |
| `2026-12-28-pair-counts-by-row` | `3b20ef962fb` | replaced | By `2026-12-28-pair-counts-on-decode` |
| `2026-12-28-prompt-gaps` | `93fee09d0f6` | replaced | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-prompt-gaps-for-candidate-91`. By `2026-12-28-prompt-gaps-r13` |
| `2026-12-28-send-guesses-well` | `eecd3e3acf3` | replaced | By `2026-12-28-send-guesses-merge`, in the candidate. The end of its record is not, see above |
| `2026-12-28-shared-kv-blocks` | `2d91ecdd6d3` | replaced | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-shared-window-blocks-on-proven`. By `2026-12-28-shared-kv-blocks-no-memory`, the same commits without the unsafe freed memory |
| `2026-12-28-shared-window-blocks` | `ebb9d320e37` | replaced | By `2026-12-28-shared-kv-blocks-no-memory` |
| `2026-12-28-start-kernels-before-reads` | `1a47e98d9fe` | replaced | Steps 1 and 2 are in `2026-12-28-one-spark-decode`. Step 3 was slower: -1.9% with one request, -4.6% with four. Its second version never ran, see above |
| `2026-12-28-weights-in-the-l2` | `6d90d0d0c1d` | replaced | By `2026-12-28-prefetch-fill-rate` and `2026-12-28-shared-expert-before-routes`. `be5109df3e4` is left behind, see above |
| `2026-12-29-display-reserve-waits` | `783a9566fd2` | replaced | By `2026-12-29-display-reserve-in-pieces`, which has the same wait and is in the candidate |
| `2026-12-29-draft-price-alone-on-proven` | `590d3bfbd3e` | replaced | By `2026-12-29-draft-price-for-candidate-91`, the same on r18 |
| `2026-12-29-draft-price-on-proven` | `eec1ae8fff9` | replaced | By `2026-12-29-draft-price-for-candidate-91` for the draft price. The hold of the step before gets its own form with its repair `d62773ca095`, which this branch lacks. **Do not merge** |
| `2026-12-29-expert-tiles-one-spark-for-candidate-91` | `10c6fe3c333` | replaced | By `2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`, the same without the other kernel limits. Do not merge both |
| `2026-12-29-index-all-positions-for-candidate-91` | `00a0b7c7c88` | replaced | By `2026-12-29-index-all-positions-alone-for-candidate-91`, the same without the other kernel limits. Do not merge both |
| `2026-12-29-index-six-rows` | `22426f49bea` | replaced | By `2026-12-29-index-all-positions-alone-for-candidate-91`, which does the same for every decode step |
| `2026-12-29-prompt-gaps-with-read-ahead` | `cc6e192e166` | replaced | By `2026-12-29-read-ahead-in-attention-for-candidate-91`, which has the prompt gaps and the three lines of `cc6e192e166` |
| `2026-12-29-read-ahead-in-attention` | `55138e626ef` | replaced | By `2026-12-29-read-ahead-in-attention-for-candidate-91` |
| `2026-12-29-window-blocks-continued-turns` | `a297fa10f55` | replaced | By `2026-12-29-shared-window-blocks-on-proven`, which has its test (`a297fa10f55`) as `ccae1396575` |
| `2026-12-29-window-blocks-on-proven` | `2332a4bc345` | replaced | By `2026-12-29-shared-window-blocks-on-proven`. **Do not merge:** it carries the whole one-Spark test build |

## 5. Did not work, or not taken

With the number from its own record. A D number points to "Dropped without a known cause": such a line is not finished.

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-26-draft-row-layout` | `4fb4e239318` | did not work | +0.6% and -1.6% in one boot. Cause not known: D13 |
| `2026-12-26-drafter-waits` | `29efca7d0be` | did not work | Waiting for the drafter's experts: 16.71 tok/s against 16.77 and 16.84. The record is in the candidate as `2f39ac73742`. Cause not known: D9 |
| `2026-12-26-solo-concurrency-noops` | `19252c48423` | did not work | None of five arms gained. Four commits, records only, are not in the candidate. Cause not known: D11 |
| `2026-12-27-copy-drafts-learn-edits` | `49f27a6e97b` | did not work | 0.28% of the time in a replay. The record is in the candidate |
| `2026-12-27-layer-memory-layout` | `463cd2bd07e` | did not work | 0 to 0.4% over the sort of free memory |
| `2026-12-28-compiler-pragmas` | `77e4e1ee75d` | did not work | No setting passed its rule. One came close, see above. Cause not known: D15, D18 |
| `2026-12-28-cpu-list-limit` | `4bd9acbf7fd` | did not work | Works, not taken: code is preferred to a Linux setting |
| `2026-12-28-draft-price-by-experts` | `2737dac4a6d` | did not work | 0.4 to 0.8%, its rule asked for 2% |
| `2026-12-28-fix-cpu-list-limit` | `fa8bc0e2d73` | did not work | As `2026-12-28-cpu-list-limit`, as a commit for the candidate |
| `2026-12-28-layer-experts-in-one-half` | `e4b96e2234a` | did not work | 0.5 to 0.9 ms a step, its rule asked for 1.3 |
| `2026-12-28-lend-kv-memory` | `7c6cf371cc2` | did not work | +1.0% with one request, +2.7% with four, but only by dropping cached conversations |
| `2026-12-28-missing-experts-sooner` | `268d5d564f9` | did not work | Nothing after an expert's arrival gains, the drive sets the pace. Its test and the staging idea are kept above. Cause not known: D14 |
| `2026-12-28-one-spark-16-seats` | `1a838a27a60` | did not work | 16 requests: total -5.1%. Four requests about -2%. Cause not known: D4 |
| `2026-12-28-one-spark-checks` | `433e0f70f9f` | did not work | Half-life of the counts +0.2%; loads by earlier answers +2.8% on prose, -1.0% on code; other read sizes nothing. All replays or timings. Cause not known: D7, D12 |
| `2026-12-28-slots-after-dense-weights` | `90d46dc9553` | did not work | Kernels up to 1.3 ms a step faster, engine 20.42 tok/s between 20.17 and 20.46 without. Cause not known: D10 |
| `2026-12-28-slots-in-the-fast-half` | `0a88f17af2d` | did not work | The first form of `2026-12-28-slots-after-dense-weights`, same result |
| `2026-12-28-sorted-memory-one-spark` | `8e37c38fb2b` | did not work | +0.06%, within +-0.16 |
| `2026-12-29-index-request-groups` | `67649d5f676` | did not work | Groups of the index scorer that begin with each request. As a route slower than all positions, and it does not repair the slower case of copied text: that is the selection, not the groups. Kept as a record |
| `2026-12-29-index-scorer` | `d0e9ba4f919` | did not work | Four blocks an SM instead of five would act only on prompt chunks of 97 to 128 rows now, and there they are level. The three repairs (`97aca91a64e`) and their test (`2e2010fee5d`) are on `2026-12-29-kernel-limits-for-candidate-91` |
| `2026-12-29-index-scorer-for-candidate-91` | `fa910c681db` | did not work | As `2026-12-29-index-scorer`, merged on the kernel limits. Do not merge |

## 6. Combined, for tests only

Every part has its own branch, and that is the one to merge.

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-28-draft-price-boots` | `df7e2e85d84` | combined | The fixed price of a draft row: arms `without` and `with`, two boots each on dgx4. The arm `held` was taken out |
| `2026-12-28-kernel-limits-next` | `c9ec99e3797` | combined | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-kernel-limits-for-candidate-91`, `-attention-limits-for-candidate-91`, `-expert-tiles-one-spark-alone-for-candidate-91`, `-expert-tiles-two-sparks-for-candidate-91`, `2026-12-29-split-steps-in-bands`, `2026-12-29-index-all-positions-alone-for-candidate-91`. **Clean branch missing** for its pairs of attention kernels (`fbef59fc571`, `3764fa45d8a`), parked until the kernel limits are in the candidate. Tools, all runs and the kernel changes together. Each ready change has its own branch |
| `2026-12-28-kernel-limits-on-gains` | `6576f1c4b0c` | combined | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-kernel-limits-for-candidate-91`. Its folder `2026-12-28-kernel-limits-engine` (scripts, never run) is on no clean branch and parked until the kernel limits are in the candidate; `2026-12-29-kernel-limits-boots` has scripts of its own. Kernel limits on the one-Spark gains. The only branch with the folder `2026-12-28-kernel-limits-engine`: scripts ready, nothing has run |
| `2026-12-28-kernel-limits-set` | `b73c19f1394` | combined | Kernel limits on r13 with the decode gains |
| `2026-12-28-one-spark-gains` | `22cf6915478` | combined | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-29-one-spark-decode-gains` and `2026-12-29-freed-memory-for-candidate-91`. r13 with the decode gains and the unsafe freed memory |
| `2026-12-28-one-spark-gains-no-memory` | `f952a8872d0` | combined | The same without the freed memory |
| `2026-12-28-one-spark-gains-slot-halves` | `4239fa08c54` | combined | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-28-slots-after-dense-weights`. With the slots after the dense weights |
| `2026-12-28-one-spark-safe-stack` | `307279b9079` | combined | One Spark on r14: decode, even misses, shared blocks, kernel limits |
| `2026-12-28-prompt-stack` | `1cfa7b24a86` | combined | **do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** Take instead: `2026-12-28-prompt-stack-r13`. Even misses, prompt gaps, drive slots and two chunks on r10 |
| `2026-12-28-prompt-stack-r13` | `9163505bc2c` | combined | Drive slots and two chunks on r13 in one commit (`9163505bc2c`). No test has run |
| `2026-12-28-two-pass-head-alone` | `ba9d33ac5d8` | combined | The two-pass head with the drafter's own copy, for timing |
| `2026-12-29-common-boot` | `1e6f109fa1a` | combined | The code of the third hand-over (`1e6f109fa1a`), as it booted. All unit tests passed (experts 440, runner 2,765). Take `2026-12-29-proven-for-candidate-91` instead, which has the profile too |
| `2026-12-29-continued-turns-one-boot` | `6178a61ae7f` | combined | The proven changes with two switches, so that one boot can compare the old and the new rule for the window and for start tokens. For that boot only, not for merging |
| `2026-12-29-display-reserve-on-freed-memory` | `f507af7bfe9` | combined | The display's reserve in pieces with the freed memory |
| `2026-12-29-draft-price-on-proven-next` | `b40ba17415a` | combined | The fixed draft price merged on the proven branch's newest tip, which has the next round (`98d500976f9`). Merges with r18. No engine has run it in this form |
| `2026-12-29-eviction-boots` | `36dc4adb532` | combined | All eviction rules (arm `whole`), and the scripts of the boots on dgx4. Tonight only the draft price runs there, two boots with it and two without |
| `2026-12-29-freed-memory-on-the-stack` | `6e8d079fe84` | combined | The freed memory on the one-Spark stack, 5,816 slots, with an image name of its own |
| `2026-12-29-index-and-tiles-boot` | `79f0ba6684f` | combined | The index over all positions and the taller expert tiles on `84301477269`, for a boot of their own. That boot is dropped: both are in `2026-12-29-round-four` |
| `2026-12-29-kernel-limits-boots` | `136a1a60249` | combined | The three clean kernel branches together against the proven branch, on one Spark (dgx2), one boot each: level. Decode +0.5, -0.1, -0.3 and +0.2%, first token 0.0 to +0.4%, 67 of 67 answers the same |
| `2026-12-29-many-lengths-boots` | `78d4783484c` | combined | The freed memory on r16, then the same with one block for prompt steps, one boot each. No result yet |
| `2026-12-29-memory-changes-on-proven` | `790c42b84ae` | combined | The five memory changes on the proven branch |
| `2026-12-29-memory-fixes-together` | `76c1eeadc38` | combined | The memory fixes before r15 |
| `2026-12-29-memory-round-two` | `c3a12788c31` | combined | The next round with its 5,869 slots, `2026-12-29-middle-prompts-on-proven` (58 more slots, only together with the next), `2026-12-29-prompt-scores-in-pieces` and `2026-12-29-compile-process-memory`. Expected: decode +0.5 to +1.5% (calculated). Nothing has run |
| `2026-12-29-one-spark-5869-slots` | `eac61015171` | combined | The profile of one Spark with 5,869 slots and the record of the boot (`eac61015171`). All of it is in `2026-12-29-proven-next` |
| `2026-12-29-one-spark-test-build` | `f9426257f90` | combined | Everything of both days for one Spark. For speed tests only: the finished repairs of continued turns and start tokens are on the proven branch, not here |
| `2026-12-29-one-spark-test-build-2` | `445c3f4be4d` | combined | The one-Spark test build without `5aff3c52cf7` and with `16c1ccecd16`. For speed tests only |
| `2026-12-29-prompt-changes-on-r15` | `fe2deb02e8a` | combined | Even misses, read-ahead, prompt gaps and two chunks on r15 with `16c1ccecd16`. Not tested |
| `2026-12-29-proven-next-prompt-gaps` | `35d8600ec93` | combined | The next round of the proven branch with the shared window blocks and the prompt gaps. No engine has run it yet |
| `2026-12-29-proven-next-window-blocks` | `b443c3e75bc` | combined | The next round of the proven branch with the shared window blocks, for the one boot on dgx4 by 07:20 UTC on 29 December. No result yet |
| `2026-12-29-proven-next-with-freed-memory` | `5476c4f6747` | combined | The proven branch with the freed memory: handed over as `5476c4f6747`. It needs a new image (vLLM patch 0061) and `bin/spark build prepare --lock` before its first start |
| `2026-12-29-round-four` | `68e3197bef7` | combined | The round after `84301477269`, one merge each: the lent slots that come back sooner, the prompt scores in pieces, the index over all positions, the taller expert tiles; the draft price joins if it is proven by 04:55 UTC. Boot on dgx4 at about 06:20 UTC, hand-over by 07:30 |
| `2026-12-29-second-boot` | `47002bbedac` | combined | The second tip of the proven branch, the display's reserve and the prompt victims. Booted on dgx1 on 29 December; what is handed over serves the same code |
| `2026-12-29-second-tip-with-display-reserve` | `f81a60cdd0b` | combined | The second tip of the proven branch with the display's reserve in pieces |
| `2026-12-29-slots-before-scraps-boot` | `d73c1ac646a` | combined | One boot of the slots before the small free pieces against the freed memory alone. No result yet |
| `2026-12-29-two-phase-load-window-blocks` | `93724436503` | combined | The removed two-phase load merged with the shared window blocks, conflicts resolved (`93724436503`). 376 tests passed |
| `2026-12-29-two-spark-test-build` | `83350fd77e2` | combined | Everything for two Sparks, with the script for the boots, a dry run on one machine, and prompt chunks of 32K tokens for the time after them (D2) |
| `2026-12-29-window-blocks-and-freed-memory` | `4e3918a90aa` | combined | The boot of the next round on dgx1, 03:08 to 03:37 UTC: 5,869 slots, 55 of 55 recorded answers; against the build before +1.7 and +2.9% with one request, +4.2 and +6.7% with four (one start). Lowest free memory 4.14 GiB in the start, 2.47 GiB while serving |

## 7. Records or data only

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-26-draft-price-data` | `19829aa390c` | records | Measurement code: logs each decode step with varied drafts |
| `2026-12-26-host-time-data` | `e73424ef350` | records | Measurement code: host time of a decode layer |
| `2026-12-26-prompt-gpu-timeline` | `54eb3fd02af` | records | Measurement code: GPU time of a prompt layer's passes |
| `2026-12-26-prompt-memory` | `9dffdc01f45` | records | Measurement code: memory of each prompt step |
| `2026-12-28-one-spark-step-time` | `70f7c55a13b` | records | Trace of a step: 114 ms, 76 busy and 38 idle |
| `2026-12-28-read-two-layers-ahead` | `94b64147368` | records | Replays. What they found is in the candidate with the guesses |
| `2026-12-29-changes-by-shape` | this page | records | This page and the overview |
| `2026-12-29-contiguous-memory` | `a05f3a02bf2` | records | Which kernel objects hold the 512 MiB blocks of an empty node, a logger, and the script for the boot of `2026-12-29-slots-before-scraps` |
| `2026-12-29-gap-to-the-candidate` | `1774dacf232` | records | How far the candidate is behind the best one-Spark test build, group by group. Runs on 29 December, no result yet. To be repeated for every new revision |
| `2026-12-29-memory-writeup` | `4c0cc7cfdff` | records | `docs/memory-management.md`, continued on `2026-12-29-memory-writeup-start` |
| `2026-12-29-memory-writeup-start` | `1b637e7129a` | records | `docs/memory-management.md` with the results of the start. Not in the candidate, see above |
| `2026-12-29-prompt-against-decode` | `61efd26fc71` | records | The record of the continued turns: the boots, the positions, the comparison that follows. The repair itself is on `2026-12-29-fix-continued-turns` |

## 8. New, not read yet

They appeared since the last look. The next one gives them their state; until then merge none of them.

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-29-lent-slots-come-back-soon` | `f82300bee25` | not read yet | New. Nobody has read it for this page yet. Its newest commit, 03:47 UTC: Say how the two changes of the lent slots are joined |
| `2026-12-29-round-four-boot` | `749f4eb5417` | not read yet | New. Nobody has read it for this page yet. Its newest commit, 03:45 UTC: Boot of round four: recorded answers, full context, prompt scores and who holds the memory after each part |
