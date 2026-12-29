# Ledger of the branches from 26 to 29 December

Every branch `origin/exp/2026-12-26-*` to `origin/exp/2026-12-29-*` has exactly one line here, 154 in all. **As of 01:01 UTC on 29 December 2026.**
Branch names leave out `exp/`. Numbers come from the records on the branches; "not measured" means that there is none.

`check_ledger.py` in this folder compares this page with origin. It names branches without a line, lines whose tip has changed, and branches called "in the candidate" that have code outside it.
Whoever pushes to a branch changes its line, or the script names it.

| State | Branches |
|---|---:|
| 1. In the candidate | 30 |
| 2. Proven, on its way | 3 |
| 3. Open | 54 |
| 4. Replaced | 23 |
| 5. Did not work, or not taken | 17 |
| 6. Combined, for tests only | 18 |
| 7. Records or data only | 9 |
| All | 154 |

## Not to forget

Good parts that no later branch has, or that were built and never run. Nothing of this is in the candidate.

### Built, but never run or never timed

| | What | Branch | Commit | State | Next step | When |
|---:|---|---|---|---|---|---|
| 1 | Slots that the drive writes itself | `2026-12-28-copies-during-prompts` | `c1c081abcf3` | Built, never run in an engine. Its record expects 1.3 to 1.5 s less of a 9.7 s chunk; even misses have taken a part of that since. With two chunks a layer on r13: `9163505bc2c` on `2026-12-28-prompt-stack-r13`. | Join the long-prompt work | After the long-prompt window on dgx4, 29 December |
| 2 | Two prompt chunks a layer | `2026-12-28-two-chunks-a-layer` | `17f6ca4d443` | 110 unit tests passed, never run in an engine. Chunks of 60,000 tokens, an earlier form, made prompts above 100,000 tokens start 7 to 11% sooner. | Join the long-prompt work | After the long-prompt window on dgx4, 29 December |
| 3 | Lending the KV blocks that only a long context needs | `2026-12-28-kv-memory-for-experts` | `53102506ad3`, `bfa1287b4c1` | 52 more expert slots. Unit tests passed, never run in an engine. The branches with the shared blocks do not have it. Their table of conversation ends also still holds only 256 (`MAX_ENDS`). | One boot with 52 more slots against none | After the two boots of the continued turns |
| 4 | Staging in huge pages | `2026-12-28-staging-in-huge-pages` | `bf2cd6c9bce` | The CPU hands 8 MiB of reads to the drive in 49 us instead of 92. Its unit test and an engine run are missing. | Unit test, then with the long-prompt work | After the long-prompt window on dgx4, 29 December |
| 5 | Copying experts to their slots by a kernel | `2026-12-28-send-guesses-copy-kernel` | `fc0faffed7c` | 20.111 tok/s against 20.019 in one short screen. Four boots were planned and never made. Open for prompts too, where the copy engine is slow beside kernels. | Two boots with it and two without | No date. Once `2026-12-29-late-copies` shows whether the copy engine is what waits |
| 6 | The shared expert before the routes | `2026-12-28-shared-expert-before-routes` | `5e473454b79` | Tests passed, never timed, at most 2 ms a step. Since r12 the wait is in the native reader, so it needs an event there. | Move it into the native reader's wait and time it | With the reads beside a decode step |
| 7 | The next layer's weights into the L2 while a layer waits for the drive | `2026-12-28-weights-in-the-l2` | `be5109df3e4`, `db0eb35acf2` | With a test, never timed. On no other branch. Worth a look once the new pace of the prefetch is in. | Time it in the kernel work | Kernel work on dgx1 or dgx2, 29 December, from about 06:00 UTC |
| 8 | A middle pass in the output head | `2026-12-28-head-middle-pass` | `dc0a229f609` | Reads after the first pass fall from 10.3 to 2.7 MB by calculation. Never compiled or run. The code was taken out of `2026-12-28-two-pass-head` again. Needs 512 fitted directions. | Fit 512 directions, compile, test | After the eviction boots |
| 9 | Second version of the third step: a decode layer in two passes | `2026-12-28-start-kernels-before-reads` | `9efb14c779b`, `5d9cc412feb` | The first version lost 1.9 to 4.6% because it threw work away. This one throws nothing away. Never compiled for the GPU or run. | Compile and test it | With the reads beside a decode step |
| 10 | Test: kernels read the second half of a missing expert only after its wait | `2026-12-28-missing-experts-sooner` | `3d42e37c867` | Removed there in `11cd2baf1d5` together with the idea. Brought back on `2026-12-29-second-half-after-its-wait` (`74b9fd73223`). Not run yet. | Run it with the unit tests of the proven branch | With those tests |

### Gained in part, or worth another try

| | What | Branch | Commit | State | Next step | When |
|---:|---|---|---|---|---|---|
| 11 | The index route chosen by live rows | `2026-12-28-kernel-limits-next` | `cc29f6b46e5`, `f09d2057f56` | At 12 to 60 rows with half of them live, 10 to 30% of the index selection. The first commit sent all whole requests that way and lost with all rows live, the second kept six rows only (`2026-12-29-index-six-rows`). The GPU would have to choose. The tools `tile_heights.py`, `text_routes.py`, `deferred.py`, `index_routes.py`, `slot_table.py` and `attention_pair.py` are only here. | Let the GPU choose the route, then time 12 to 60 rows | Kernel work on dgx1 or dgx2, 29 December, from about 06:00 UTC |
| 12 | Index scorer compiled for four blocks | `2026-12-28-compiler-pragmas` | `77e4e1ee75d` | 4 to 12% faster with 48 and more rows from 128,000 tokens. Dropped for 0.5% in one of four runs at 24 rows and 4,000 tokens. It could act only where it wins. The change is one line, given in the record. | Four blocks only where they win, with the faults of the scorer repaired. Being worked on, on a branch of its own | Kernel work on dgx1 or dgx2, 29 December, from about 06:00 UTC |
| 13 | Six bits instead of eight in the output head on three and four Sparks | `2026-12-28-two-pass-head` | `43cc108a1cf` | 0.07 to 0.14 ms a step on paper, once the head is asked for one candidate a row. Not built. | Build the table, time one candidate a row | After the eviction boots |
| 14 | Copy limits of 20, 24 and 30 drafts | `2026-12-28-long-copies` | - | The profiles `copy20.json`, `copy24.json` and `copy30.json` are ready and never ran. Copying itself was 4 to 5% faster at 30 on 27 December; what was slower afterwards has fixes now (pair counts, draft price, hold). | Boots with 20, 24 and 30 against 15 | When draft price, hold and pair counts are in one build |
| 15 | Slots laid out by memory half | `2026-12-28-slots-after-dense-weights` | `90d46dc9553` | Kernels up to 1.3 ms a step faster, no gain in the engine, because layers wait for the drive. Try again when most layers no longer wait. | The kernel timings again, then a boot | When layers wait less for the drive |
| 16 | The merged form of the shared blocks' test | `2026-12-29-window-blocks-continued-turns` | `a297fa10f55` | The stand-in engine needs it when shared blocks and the repair of continued turns meet in the candidate. | Merge it with them | When the shared window blocks go in |

### Records and documents

| | What | Branch | Commit | State | Next step | When |
|---:|---|---|---|---|---|---|
| 17 | Memory writeup | `2026-12-29-memory-writeup-start` | `1b637e7129a` | `docs/memory-management.md` is not in the candidate. | Put it on the proven branch, as a document | Now |
| 18 | The end of the record of the guesses | `2026-12-28-send-guesses-well` | `b73790f85cd`, `eecd3e3acf3` | Why four requests were slow in one boot (the drive slows down when hot) and what was still open. The candidate has the record without it. | Put it on the proven branch, as a document | Now |
| 19 | Token rows from the checkpoint file | `2026-12-28-one-spark-gains-64k` | `84e637e5e11` | 0.92 GiB, taken out because the GPU can hang on file pages. Open again if the rows can be read another way. | None | Closed until file pages can be read safely |

### Ideas that are only in records

| Idea | Branch | File | What speaks for it |
|---|---|---|---|
| Eight requests in two groups that take turns | `2026-12-28-better-draft-choice` | `experiments/2026-12-28-better-draft-choice/README.md`, `replay/groups.py` | Replay: 24.5 tok/s in all with turns of 64 steps, 23.0 with all eight at once (+6%). An answer stands still while the other group runs |
| Loading what similar earlier answers used | `2026-12-28-one-spark-checks` | `experiments/2026-12-28-load-by-earlier-answers/README.md` | Replay: a step 2.8% shorter on prose, 1.0% longer on code. An upper estimate, by its record |
| A KV pool of 8,000 blocks | `2026-12-28-shared-window-blocks` | `experiments/2026-12-28-shared-window-blocks/README.md` | Simulation: after a prompt of 100,000 tokens 60 of 60 conversations go on, instead of 3. It leaves 51 more expert slots instead of 88 |
| Fewer receive queues on unused network ports | `2026-12-28-memory-for-experts` | `experiments/2026-12-28-memory-for-experts/README.md` | They hold about 1.8 GiB a node, about 1.2 of it could be freed. A setting of the node, so a decision for the owner |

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
| `2026-12-27-candidate-91` | `ae5f6e51511` | in the candidate | The candidate itself, r15 |
| `2026-12-27-grammar-mask-wire` | `29c33f6f93f` | in the candidate | `da489945061`, `29c33f6f93f`. The grammar mask does not delay steps at 10 Gb/s |
| `2026-12-27-one-spark-limits` | `9dbbe3a3e57` | in the candidate | `9dbbe3a3e57`. Measurements: a copy limit of 30 and chunks of 60,000 tokens were not taken. For both see "Not to forget" |
| `2026-12-27-page-kind-sort` | `3f2a389ebd7` | in the candidate | `098aa630edf`. Free memory is handed out one half at a time; four Sparks +0.6 to +1.0% decode |
| `2026-12-27-redraw-refused-tokens` | `aaf4101a537` | in the candidate | `da489945061`, `aaf4101a537`. Tokens that the grammar refuses are drawn again |
| `2026-12-27-skip-prepared-experts` | `ced4988a56e` | in the candidate | `93d1df5b0a2`. A start reads the prepared expert files only |
| `2026-12-27-stop-drafts-at-end` | `0eddb5d2a14` | in the candidate | `08090aa256b`. Drafts end at the end token |
| `2026-12-27-temp0-repeatability` | `74cc24bd406` | in the candidate | `d7b62e9215f`, `885ee43ab3f`. The rare change of answers on two Sparks is cured |
| `2026-12-28-candidate-91-fixes` | `f47377a9336` | in the candidate | `f47377a9336`, merged by `6a1560a3d70`. Tests and fixes for r15 |
| `2026-12-28-drive-save-imports` | `71b076bbc25` | in the candidate | `3e6e094f695`. Nothing is imported on the thread of a drive transfer. See "Proof". One later commit, `71b076bbc25`, is a record only and not in the candidate |
| `2026-12-28-early-constant-reads` | `6c86d696c80` | in the candidate | `710e9b79f92`. No constant reads of buffers that the kernel before just wrote. See "Proof" |
| `2026-12-28-faster-start` | `497b0ec05d5` | in the candidate | `8dd3f5d831d`, `3d45fb1a292`, results in `5392aa579d8`. A warm start is 8.4 to 10.9 s shorter on one and two Sparks. See "Proof" |
| `2026-12-28-fix-memory-count` | `b43785f1423` | in the candidate | `b43785f1423`. Memory that moves between slots and prompts stays off other CPUs' lists |
| `2026-12-28-fix-tall-expert-kernels` | `c9fdc342ef1` | in the candidate | `85ff3fa85fd`, `c9fdc342ef1`. The 96-row expert kernels run again on one and two Sparks. See "Proof" |
| `2026-12-28-idle-expert-loads` | `e6be0c05195` | in the candidate | `1b314e34d5d`, `78ff03687e6`. Common experts are read back while nothing runs |
| `2026-12-28-offload-test-context` | `7aefdc53d2e` | in the candidate | `8187fc640e3`, `970a1a1f806`. Repairs tests; 19 of them passed in the image. See "Proof" |
| `2026-12-28-prompt-buffers` | `8c1349b4b39` | in the candidate | `1972a1d57b8`. Prompt buffers are kept for 4,096 rows; 126 more experts |
| `2026-12-28-retire-nccl` | `2ee205cfc40` | in the candidate | `0d3b1c3969b`. The custom NCCL build is gone |
| `2026-12-28-send-guesses-merge` | `70ec6b61c2d` | in the candidate | `734dfadaa6c`, `70ec6b61c2d`. Guesses for the next layer are sent while the CPU waits |
| `2026-12-28-start-check-copy` | `b4cd13b7a3b` | in the candidate | `33af6fe66c8`. Checked experts are copied into memory that the CPU has written first |
| `2026-12-28-tall-prompt-kernels` | `039893c7bb0` | in the candidate | Under other commits: `85ff3fa85fd` and `c9fdc342ef1` are the same patches. Prompts from 29,000 tokens 0.9 to 2.0% sooner |
| `2026-12-28-wait-for-shared-rows` | `308771bcfcd` | in the candidate | `308771bcfcd`. Waits for the second half of the shared expert. See "Proof" |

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

On `exp/2026-12-29-proven-for-candidate-91`, not in the candidate yet.

| Branch | Tip | State | What is known | Next step | When |
|---|---|---|---|---|---|
| `2026-12-28-even-misses-r13` | `1ffdec0efaa` | proven | `45182f57d33`. First token 4.6 to 8.2% sooner above 100,000 tokens on one Spark | Into the candidate with the proven branch | After the unit tests of the proven branch |
| `2026-12-28-one-spark-decode` | `46ee1b2cb28` | proven | `9e6aa4fc667`. One Spark: +7.6 to +9.9% with one request, +4.8 to +6.1% with four. Two Sparks: boots to come | Into the candidate with the proven branch. Two Sparks: arm `gains` | Two-Spark window, dgx1 and dgx2, 29 December, about 03:15 to 07:30 UTC |
| `2026-12-29-proven-for-candidate-91` | `f0d1bb0ce24` | proven | The way into the candidate: the two changes above on r15 (`df7f0fe0914`). | Its unit tests on r15, then hand it over | No time named in its page |

## 3. Open

Measured or tested in part, or not at all. The next step is what is missing. "No date" means that no record names one. "Replay" is a simulation with recorded routes.

| Branch | Tip | State | What is known | Next step | When |
|---|---|---|---|---|---|
| `2026-12-28-attention-route` | `e7657ca7cef` | open | Kernels: at most 0.4 to 1 ms a step. No engine has run it. | Boots on four Sparks, then three, together with the attention limits | No date. First free time of all four Sparks |
| `2026-12-28-copied-text-on-decode` | `bd8c19fcc55` | open | Experts of copied text are read ahead (`8192954d4fe`). Unit tests. No boot yet. | First boot of `2026-12-29-one-spark-test-build`, which has it; then its own two boots | No date. After the unit tests of that build |
| `2026-12-28-copies-during-prompts` | `0149619ed2d` | open | Slots that the drive writes (`c1c081abcf3`). No engine has run it. | Item 1 of "Not to forget" | After the long-prompt window on dgx4, 29 December |
| `2026-12-28-fix-draft-price` | `a63c35b9f47` | open | Fixed price of a draft row (`a63c35b9f47`). Replays and unit tests. | Six boots of `2026-12-28-draft-price-boots` | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-28-fix-gpu-host-reads` | `3fef0ed8613` | open | Locked host memory for SparkNet (`8e590b602fd`). Tested on one node. | Image `exp-candidate-91-r15-locked`, then the arm `base` of the two-Spark window; after it the ring | Two-Spark window, dgx1 and dgx2, 29 December, about 03:15 to 07:30 UTC |
| `2026-12-28-head-middle-pass` | `6265fcda949` | open | A middle pass in the output head (`dc0a229f609`). Never compiled or run. | Item 8: fit 512 directions, compile, test | After the eviction boots |
| `2026-12-28-hold-last-step` | `c6dd16df650` | open | Experts of the step before are evicted last (`c0c41aece75`). Replays. | Arm `held` of the same six boots | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-28-idle-reads-after-an-answer` | `5aff3c52cf7` | open | `5aff3c52cf7`. Unit tests. No boot yet. | Part of the four eviction boots, and of the arm `all` on two Sparks | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-28-kernel-limits-by-shape` | `16632be0d96` | open | `7ccd30479d9`. Kernels of all shapes timed. No engine has run it. | One Spark: first boot of `2026-12-29-one-spark-test-build`. Then four Sparks | No date. First free time of all four Sparks |
| `2026-12-28-kv-staging-memory` | `125755e1230` | open | `125755e1230`. Not measured. So far not needed: 5.5 million GPU copies had no wrong word | None | Only if a copy from ordinary memory is ever found wrong |
| `2026-12-28-mma-throughput` | `a44688d3d80` | open | `101393b6d39`. 38 kernel configurations faster, same bytes. No engine has run it. | Two boots with and two without on four Sparks | No date. First free time of all four Sparks |
| `2026-12-28-one-spark-gains-64k` | `b80624b0ee9` | open | Freed memory for more slots (`dc0597a3b74`). Before the repair +5.3 to +8.5%. | Timed boots of the repaired form | Under way by the record of the test build (01:00 UTC), no end named |
| `2026-12-28-one-spark-tile-starts` | `47fc2b80e3b` | open | `2026-12-29-expert-tiles-one-spark` in the form for the combined branch. No boot yet. | First boot of `2026-12-29-one-spark-test-build` | No date. After the unit tests of that build |
| `2026-12-28-pair-counts-8192-rows` | `602feeb9b19` | open | `602feeb9b19`. Replays: 1% fewer misses in all. No test result, no boot. | Part of the four eviction boots, and of the arm `all` on two Sparks | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-28-pair-counts-on-decode` | `cd732d1bfbc` | open | `51e9076626d`. Boots of the earlier form `f929ebe81e6`: faster in nine of eleven groups. | Part of the four eviction boots, and of the arm `all` on two Sparks | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-28-prefetch-fill-rate` | `43ba32396bb` | open | `f673afb8e80`. One Spark, two boots: level with one request, +0.9% with four. | `tools/dgx.sh ring`, about 70 minutes | No date. First free time of all four Sparks |
| `2026-12-28-prompt-experts-weight` | `840ec68f5be` | open | `840ec68f5be`. Replays. No test result, no boot. | Part of the four eviction boots, and of the arm `all` on two Sparks | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-28-prompt-gaps-r13` | `ea3d4662c8c` | open | `9898f30a6fa`. Two boots: 0.6 to 0.8% sooner from 48,000 tokens. Missing: four code requests were 1 to 2% slower in both, not explained | Four code requests repeated in one boot each: arms `even-code-1` and `gaps-code-1` | Long-prompt window on dgx4, 29 December |
| `2026-12-28-prompt-victims` | `06b06ab3417` | open | What a prompt evicts (`8262b18c686`). Replays: 23 to 24% fewer misses before the first token. | Its four boots, then the eviction boots | No boot starts after 02:55 UTC on 29 December; then dgx4, 29 December, over by 07:30 UTC |
| `2026-12-28-send-guesses-copy-kernel` | `fc0faffed7c` | open | Experts are copied by a kernel (`fc0faffed7c`). One short screen: 20.111 tok/s against 20.019. | Item 5: two boots with and two without | No date. Once `2026-12-29-late-copies` shows whether the copy engine is what waits |
| `2026-12-28-shared-expert-before-routes` | `5e473454b79` | open | `5e473454b79`. Passed its tests on r10, never timed; at most 2 ms a step. | Item 6: the same with an event in the native reader | With the boots of the reads beside a decode step |
| `2026-12-28-shared-kv-blocks-no-memory` | `d97761c1a02` | open | `7c5b8fb938d`. Two boots each: decode +0.7 to +1.2% with one request, +1.8 to +2.6% with four. | Two Sparks: arm `all`. Four: `ring.sh four`. Into the proven branch together with the continued turns | After the two boots of the continued turns; ring: no date |
| `2026-12-28-staging-in-huge-pages` | `bf2cd6c9bce` | open | `bf2cd6c9bce`. Handing 8 MiB to the drive takes 49 us instead of 92, in a first version. | Item 4 of "Not to forget" | After the long-prompt window on dgx4, 29 December |
| `2026-12-28-two-chunks-a-layer` | `bdb020dc6e6` | open | `17f6ca4d443`. 110 unit tests passed. No engine has run it. | Item 2 of "Not to forget" | After the long-prompt window on dgx4, 29 December |
| `2026-12-28-two-pass-head` | `4fb835315f5` | open | `43cc108a1cf`. About 1.3 ms a step on one Spark. | Second boot, and its unit tests once more | After the eviction boots, with the middle pass |
| `2026-12-28-two-spark-prompt-plan` | `653cf0ef7ee` | open | `42804f6b4a7`. Arithmetic only. No test, no boot. | The plan itself: arms `all` and `no-plan`. The order of its last chunk is not in them | Two-Spark window, dgx1 and dgx2, 29 December, about 03:15 to 07:30 UTC |
| `2026-12-29-attention-limits` | `2c7a7ae3682` | open | `2c7a7ae3682`. Kernels timed and tested. No engine has run it. | One Spark: first boot of `2026-12-29-one-spark-test-build`. Then four Sparks, decode with five requests | No date. First free time of all four Sparks |
| `2026-12-29-attention-pair` | `f44c0998005` | open | `f44c0998005`. The live rows choose the attention kernel. Written; not compiled or tested | Compile, test and time the pair | Kernel work on dgx1 or dgx2, 29 December, from about 06:00 UTC |
| `2026-12-29-compile-process-memory` | `c8b2e7b6f52` | open | `471c2f45789`. One GiB is counted for a compile process, so nine can run. | Arm `new` of `visit.sh` (`2026-12-29-memory-of-middle-prompts`): starts with an empty kernel cache | No date. One node, about 30 minutes |
| `2026-12-29-drop-buffers-when-idle` | `3651ab80de7` | open | `b1d67e59724`. Unit tests show the fault without it. No boot yet. | Unit tests on r15, then arm `new` of the same `visit.sh` | No date. One node, about 30 minutes |
| `2026-12-29-expert-slots-one-way` | `77028b0b833` | open | `2026-12-29-pair-eviction-only-way` and `2026-12-29-prompt-plan-only-way` together. | As the two branches it joins; image and profile change together | After the two-Spark window, if both hold there |
| `2026-12-29-expert-tiles-one-spark` | `f7907dfdfd7` | open | `f7907dfdfd7`. Kernels +0.7 to +18.6%. No boot yet. | In the form of `2026-12-28-one-spark-tile-starts` | As that branch |
| `2026-12-29-expert-tiles-two-sparks` | `baec2492a8f` | open | `baec2492a8f`. Kernels +1.0 to +14.6% at 205 to 1,023 rows. | Arm `all`, first token at 205 to 2,000 rows | Two-Spark window, dgx1 and dgx2, 29 December, about 03:15 to 07:30 UTC |
| `2026-12-29-fix-continued-turns` | `d529ffd7950` | open | `d529ffd7950`. Nine kernel tests fail without it, none with it. | Two boots on one Spark, `node.sh boots`, about 35 minutes. Then `turns.py` on the other shapes | Under way by the record of the test build (01:00 UTC), no end named |
| `2026-12-29-index-six-rows` | `dd400c54f34` | open | `dd400c54f34`. Kernels: 5 to 25 us a step. | With the attention limits | As those |
| `2026-12-29-know-the-next-step` | `42e4d339884` | open | Which experts and drafts the next step needs. Recorded; the fits run. No result yet | Finish the fits, then the replays with them | No date. Its record names none |
| `2026-12-29-last-chunk-two-sparks` | `1c05533e137` | open | Joins `2026-12-28-two-spark-prompt-plan` and `2026-12-28-prompt-victims` with one rule for the last chunk (`1c05533e137`). Simulated. | Unit tests, then prompts of 30,000, 60,000 and 120,000 tokens with and without | After the two-Spark window, if the plan holds there |
| `2026-12-29-late-copies` | `2237b7b9db8` | open | Why copies finish late in a prompt. Measurement written, not run. No result yet | Arm `pieces-1`: why copies finish late | Long-prompt window on dgx4, 29 December |
| `2026-12-29-memory-of-middle-prompts` | `257ccd3ae77` | open | `d7755114d2d`. Unit tests passed. | `visit.sh`: `2026-12-29-memory-changes-on-proven` against the proven branch | No date. One node, about 30 minutes |
| `2026-12-29-memory-on-one-cpu` | `a34616dabea` | open | `fc2160b3216`. Measured on one Spark: 0.55 to 1.0 GiB more at the lowest point, first start 62 s shorter. Its record says ready to merge. | Merge into the proven branch | After that `visit.sh`, which boots it on r15 |
| `2026-12-29-one-eviction-rule` | `dd9dd25024d` | open | `4114a289bc9`. Replays. Not compiled yet. | Part of the four eviction boots. The last commit `4114a289bc9` came after them and needs its own look | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-29-pair-eviction-only-way` | `b54d4b2931d` | open | `8fadd7c299a`. Takes the setting `pair_eviction` out and evicts by pairs wherever experts live in slots. Written. No test, no boot. | Unit tests, then by the arms `all` and `no-pairs`; image and profile change together | After the two-Spark window |
| `2026-12-29-pair-weights-by-rows` | `89e2c5117b4` | open | `4022855548d`. Replays. Not compiled yet. | Part of the four eviction boots, and of the arm `all` on two Sparks | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-29-prompt-against-decode` | `79f055c5690` | open | The record of the fault that `2026-12-29-fix-continued-turns` repairs, with the same repair on the test build. | As `2026-12-29-fix-continued-turns` | As that branch |
| `2026-12-29-prompt-gaps-with-read-ahead` | `cc6e192e166` | open | `cc6e192e166`. No record of its own and no test result. | Write its record. Then the arms `both-unit`, `both-1` and `both-code-1`, which `window.sh` has but does not run by itself | After `ahead-1` in the long-prompt window on dgx4 |
| `2026-12-29-prompt-plan-only-way` | `1b7db464fe7` | open | `79fbd19cd5a`. Takes the setting `prefill_next_use` out and plans every long prompt. Written. No test, no boot. | Unit tests, then by the arms `all` and `no-plan` at 40,000 and 100,000 tokens; image and profile change together | After the two-Spark window |
| `2026-12-29-read-ahead-in-attention` | `68ee977e624` | open | `82992b43ad4`. Not measured. By calculation up to 1 s of a 7.7 s chunk. No test, no boot. | Arms `ahead-unit` and `ahead-1`; for the rule a second boot | Long-prompt window on dgx4, 29 December |
| `2026-12-29-reads-beside-steps` | `9d32a765f65` | open | Likely experts are read beside each step. Replays. No engine has run it. | Boots on one Spark: single prose and code, four at once, first token after a pause | No date. After the eviction boots, whose rules it builds on |
| `2026-12-29-remove-two-phase-load` | `08dfefa32cc` | open | `656a494623c`. Takes out code that no served profile uses. | `run.sh`, about 2 minutes on a node without a container, then its record | No date. Before the shared window blocks go in, which change the same files |
| `2026-12-29-second-half-after-its-wait` | `74b9fd73223` | open | `74b9fd73223`. A test that no kernel reads the second half of a missing expert too early, on the proven branch. | Run it with the unit tests of the proven branch | With those tests |
| `2026-12-29-slot-count-of-a-failed-move` | `3a95a3b2cfe` | open | `b76f61c2829`. Unit tests. No boot yet. | Unit tests on r15, then arm `new` of the same `visit.sh` | No date. One node, about 30 minutes |
| `2026-12-29-split-steps-in-bands` | `87ea78a4dab` | open | `87ea78a4dab`. Kernels up to +8.6% on three and +5.1% on four Sparks. | First token at 448, 512, 640 and 768 tokens on four Sparks, then three | No date. First free time of all four Sparks |
| `2026-12-29-wide-steps-by-answer-rule` | `f015b1dd696` | open | `f015b1dd696`. Replays. Not compiled yet. | Part of the four eviction boots, and of the arm `all` on two Sparks | dgx4, 29 December, over by 07:30 UTC |
| `2026-12-29-window-by-step-width` | `3b04a10a44a` | open | `3b04a10a44a`. Replays: +0.7% with four answers, +1.4% with eight. Not compiled yet. | Part of the four eviction boots, and of the arm `all` on two Sparks | dgx4, 29 December, over by 07:30 UTC |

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
| `2026-12-28-even-misses` | `d3a1e6b836c` | replaced | By `2026-12-28-even-misses-r13`, which is proven |
| `2026-12-28-experts-of-unverified-drafts` | `def6d634195` | replaced | By `2026-12-29-know-the-next-step`. Replay: +4 to +10% if the names were exact |
| `2026-12-28-freed-pages-on-cpu-lists` | `61dfd9e967e` | replaced | By `2026-12-28-fix-memory-count` (in the candidate) and `2026-12-29-memory-on-one-cpu`. Its Linux setting was not taken |
| `2026-12-28-kv-memory-for-experts` | `1ea0d9f557f` | replaced | By `2026-12-28-shared-kv-blocks-no-memory`, but only steps 1 and 3. Step 4 is left behind, see above |
| `2026-12-28-long-copies` | `73a45b58542` | replaced | By `2026-12-28-pair-counts-on-decode`, `-copied-text-on-decode`, `-one-spark-decode` and `-fix-draft-price`. Two boots: +3 to +6.6% in seven of eight groups |
| `2026-12-28-memory-for-experts` | `8ad5261c480` | replaced | By `2026-12-28-one-spark-gains-64k`. Two boots with 4 KiB pages: +2.1 to +6.3% |
| `2026-12-28-memory-for-experts-r12` | `7fad8ed24e7` | replaced | By `2026-12-28-one-spark-gains-64k`. **Not safe with 64 KiB pages, do not merge** |
| `2026-12-28-memory-on-cpu-lists` | `40fcae348ac` | replaced | By `2026-12-28-fix-memory-count`, same patch, in the candidate |
| `2026-12-28-one-candidate-per-row` | `316556961ab` | replaced | By `2026-12-28-two-pass-head` (`52820df0c5d`) |
| `2026-12-28-pair-counts-by-row` | `3b20ef962fb` | replaced | By `2026-12-28-pair-counts-on-decode` |
| `2026-12-28-prompt-gaps` | `93fee09d0f6` | replaced | By `2026-12-28-prompt-gaps-r13` |
| `2026-12-28-send-guesses-well` | `eecd3e3acf3` | replaced | By `2026-12-28-send-guesses-merge`, in the candidate. The end of its record is not, see above |
| `2026-12-28-shared-kv-blocks` | `2d91ecdd6d3` | replaced | By `2026-12-28-shared-kv-blocks-no-memory`, the same commits without the unsafe freed memory |
| `2026-12-28-shared-window-blocks` | `ebb9d320e37` | replaced | By `2026-12-28-shared-kv-blocks-no-memory` |
| `2026-12-28-start-kernels-before-reads` | `1a47e98d9fe` | replaced | Steps 1 and 2 are in `2026-12-28-one-spark-decode`. Step 3 was slower: -1.9% with one request, -4.6% with four. Its second version never ran, see above |
| `2026-12-28-weights-in-the-l2` | `6d90d0d0c1d` | replaced | By `2026-12-28-prefetch-fill-rate` and `2026-12-28-shared-expert-before-routes`. `be5109df3e4` is left behind, see above |

## 5. Did not work, or not taken

With the number from its own record.

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-26-draft-row-layout` | `4fb4e239318` | did not work | +0.6% and -1.6% in one boot |
| `2026-12-26-drafter-waits` | `29efca7d0be` | did not work | Waiting for the drafter's experts: 16.71 tok/s against 16.77 and 16.84. The record is in the candidate as `2f39ac73742` |
| `2026-12-26-solo-concurrency-noops` | `19252c48423` | did not work | None of five arms gained. Four commits, records only, are not in the candidate |
| `2026-12-27-copy-drafts-learn-edits` | `49f27a6e97b` | did not work | 0.28% of the time in a replay. The record is in the candidate |
| `2026-12-27-layer-memory-layout` | `463cd2bd07e` | did not work | 0 to 0.4% over the sort of free memory |
| `2026-12-28-compiler-pragmas` | `77e4e1ee75d` | did not work | No setting passed its rule. One came close, see above |
| `2026-12-28-cpu-list-limit` | `4bd9acbf7fd` | did not work | Works, not taken: code is preferred to a Linux setting |
| `2026-12-28-draft-price-by-experts` | `2737dac4a6d` | did not work | 0.4 to 0.8%, its rule asked for 2% |
| `2026-12-28-fix-cpu-list-limit` | `fa8bc0e2d73` | did not work | As `2026-12-28-cpu-list-limit`, as a commit for the candidate |
| `2026-12-28-layer-experts-in-one-half` | `e4b96e2234a` | did not work | 0.5 to 0.9 ms a step, its rule asked for 1.3 |
| `2026-12-28-lend-kv-memory` | `7c6cf371cc2` | did not work | +1.0% with one request, +2.7% with four, but only by dropping cached conversations |
| `2026-12-28-missing-experts-sooner` | `268d5d564f9` | did not work | Nothing after an expert's arrival gains, the drive sets the pace. Its test and the staging idea are kept above |
| `2026-12-28-one-spark-16-seats` | `1a838a27a60` | did not work | 16 requests: total -5.1%. Four requests about -2% |
| `2026-12-28-one-spark-checks` | `433e0f70f9f` | did not work | Half-life of the counts +0.2%; loads by earlier answers +2.8% on prose, -1.0% on code; other read sizes nothing. All replays or timings |
| `2026-12-28-slots-after-dense-weights` | `90d46dc9553` | did not work | Kernels up to 1.3 ms a step faster, engine 20.42 tok/s between 20.17 and 20.46 without |
| `2026-12-28-slots-in-the-fast-half` | `0a88f17af2d` | did not work | The first form of `2026-12-28-slots-after-dense-weights`, same result |
| `2026-12-28-sorted-memory-one-spark` | `8e37c38fb2b` | did not work | +0.06%, within +-0.16 |

## 6. Combined, for tests only

Every part has its own branch, and that is the one to merge.

| Branch | Tip | State | Reason |
|---|---|---|---|
| `2026-12-28-draft-price-boots` | `744a9e4cc81` | combined | Fixed price and hold, for six boots |
| `2026-12-28-kernel-limits-next` | `c9ec99e3797` | combined | Tools, all runs and the kernel changes together. Each ready change has its own branch |
| `2026-12-28-kernel-limits-on-gains` | `6576f1c4b0c` | combined | Kernel limits on the one-Spark gains. The only branch with the folder `2026-12-28-kernel-limits-engine`: scripts ready, nothing has run |
| `2026-12-28-kernel-limits-set` | `b73c19f1394` | combined | Kernel limits on r13 with the decode gains |
| `2026-12-28-one-spark-gains` | `22cf6915478` | combined | r13 with the decode gains and the unsafe freed memory. **Do not merge** |
| `2026-12-28-one-spark-gains-no-memory` | `f952a8872d0` | combined | The same without the freed memory |
| `2026-12-28-one-spark-gains-slot-halves` | `4239fa08c54` | combined | With the slots after the dense weights |
| `2026-12-28-one-spark-safe-stack` | `307279b9079` | combined | One Spark on r14: decode, even misses, shared blocks, kernel limits |
| `2026-12-28-prompt-stack` | `1cfa7b24a86` | combined | Even misses, prompt gaps, drive slots and two chunks on r10 |
| `2026-12-28-prompt-stack-r13` | `9163505bc2c` | combined | Drive slots and two chunks on r13 in one commit (`9163505bc2c`). No test has run |
| `2026-12-28-two-pass-head-alone` | `ba9d33ac5d8` | combined | The two-pass head with the drafter's own copy, for timing |
| `2026-12-29-eviction-boots` | `dcecc355030` | combined | All eviction rules. Prepared, not run |
| `2026-12-29-memory-changes-on-proven` | `790c42b84ae` | combined | The five memory changes on the proven branch |
| `2026-12-29-memory-fixes-together` | `76c1eeadc38` | combined | The memory fixes before r15 |
| `2026-12-29-one-spark-test-build` | `f9426257f90` | combined | Everything of both days for one Spark |
| `2026-12-29-two-phase-load-window-blocks` | `93724436503` | combined | How the removed two-phase load merges with the shared window blocks |
| `2026-12-29-two-spark-test-build` | `a684d21d262` | combined | Everything for two Sparks, with the script for the boots |
| `2026-12-29-window-blocks-continued-turns` | `a297fa10f55` | combined | Shared window blocks with the repair of continued turns. `a297fa10f55` fixes a test that both need when they are merged |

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
| `2026-12-29-memory-writeup` | `f658f86e86c` | records | `docs/memory-management.md`, continued on `2026-12-29-memory-writeup-start` |
| `2026-12-29-memory-writeup-start` | `1b637e7129a` | records | `docs/memory-management.md` with the results of the start. Not in the candidate, see above |
