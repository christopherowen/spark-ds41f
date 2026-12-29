# Changes of 28 and 29 December by cluster shape

Every change keeps its own branch, also after it went into a combined one, so that it can be judged for each cluster shape.
This page says what each change needs, which shapes it acts on, where it was measured, and what is left to test on the others.

- **What the candidate still lacks, in order, with who does it and by when:** [`queue.md`](queue.md). [`check_queue.py`](check_queue.py) fails when a code commit is in no row of it.
- **Every branch, one line each:** [`ledger.md`](ledger.md) has the state, the next step and what must not be forgotten, also for the branches that are not listed here. [`check_ledger.py`](check_ledger.py) compares it with origin.
- **Base:** candidate-91 r14 (`9f61dd05632`), unless a row says otherwise. Older branches start at r10, r12 or r13.
- **Combined, for tests only:** `exp/2026-12-28-one-spark-safe-stack` (one Spark), `exp/2026-12-29-one-spark-test-build` (the same with everything still open), `exp/2026-12-28-candidate-91-fixes` (fixes for candidate-91).
- **The way into the candidate:** `exp/2026-12-29-proven-for-candidate-91`. It sits on the candidate's tip and takes each change as soon as it is proven; its README has the rule and the list.
- **Do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6).** 16 older branches let kernels read a table from a file, on which the GPU can hang. [`ledger.md`](ledger.md) names them at its top, with the clean branch to take instead. Of those listed below it is `2026-12-29-attention-pair`, which has no clean branch yet.
- **"Acts on"** comes from the code and the profiles, **"measured on"** from the records. A shape that is not named under "measured on" has no result.
- Branch names below leave out `exp/`. "Code" is the last commit that changes the engine or its tests.

What decides whether a change can matter on a shape:

| | One Spark | Two | Three | Four |
|---|---|---|---|---|
| Experts live in slots, the rest on the drive | yes, 5,640 slots | yes, 10,240 a Spark | no | no |
| Eviction by expert pairs (`pair_eviction`) | on | off | - | - |
| Plan of a long prompt's reads (`prefill_next_use`) | on | off | - | - |
| Memory lent from slots to prompts (`prefill_memory_slots`) | 526 slots | none | - | - |
| Next turns continue from cached decoder rows (`prefix_extend`) | on | on | on | on |

## Fixes

| Change | Branch | Code | Builds on | Acts on | Measured on | Left to test |
|---|---|---|---|---|---|---|
| No constant reads of buffers that the kernel before just wrote | `2026-12-28-early-constant-reads` | `710e9b79f92` | r10 | all | kernel tests with the sizes of all shapes | a boot on two to four |
| Memory that moves between slots and prompts stays off other CPUs' lists | `2026-12-28-fix-memory-count` | `b43785f1423` | r14 | one (lent slots) | one | nothing while no other shape lends slots |
| 96-row expert kernels for long prompts again | `2026-12-28-fix-tall-expert-kernels` | `c9fdc342ef1` | r14 | one, two | one | two: first token of prompts above 2,048 rows |
| Nothing is imported on the thread of a drive transfer | `2026-12-28-drive-save-imports` | `3e6e094f695` | r14 | all with KV on the drive | unit tests and the reader alone on one node | a boot; the code is the same on every shape |
| Kernels read host memory only when it is locked and registered | `2026-12-28-fix-gpu-host-reads` | `8e590b602fd` | r14 | two and more (SparkNet), nothing on one | kernels and unit tests on one node, same speed within 1%; its image `exp-candidate-91-r15-locked` is built and tested; no engine has run it | ring tests on four, the pair on two |
| Staging memory of the KV offload from CUDA | `2026-12-28-kv-staging-memory` | `125755e1230` | r14 | all with KV on the drive | nothing | not needed so far: 5.5 million GPU copies from and to ordinary memory had no wrong word |
| A next turn's rows see their whole window | `2026-12-29-fix-continued-turns` | `b6ea48ddfba`, **in r16** | candidate-91 fixes | all | one, two boots at the same speed; all 15 new rows attend to the positions of the model's own code, without it 1 of 15 | two to four: `turns.py` of `2026-12-29-prompt-against-decode` |
| The two-phase load of saved conversations is removed, no served profile uses it | `2026-12-29-remove-two-phase-load` | `656a494623c`, tests in `e22e926fca2`, **in r16** | r15 (`558a09558ce`) | all with KV on the drive; what is served stays the same | 301 unit tests alone, 376 with the window blocks; no engine on its own | a boot that loads a saved conversation after a restart |
| Test: no kernel reads the second half of a missing expert before its wait | `2026-12-29-second-half-after-its-wait` | `74b9fd73223` | the proven branch | one, two; a test only | not run yet | two: the same test |
| Shared window blocks, merged on the proven branch without anything else | `2026-12-29-shared-window-blocks-on-proven` | `ccae1396575` | the proven branch (`6ebbef961c1`) | all | nothing in this merge; its first form: the row of `2026-12-28-shared-kv-blocks-no-memory` | a boot of its own; then as that row |
| A start is refused when the image has another package than the checkout | `2026-12-29-start-checks-package` | `1ffb8e50a8e`, **in r16** | r15 (`ae5f6e51511`) | all, on the host only | 1,393 host tests; no engine started with it | the `code:` line at the first start on more than one node |
| The row of a start token that the model wrote is not computed again | `2026-12-29-start-token-rows` | `74562f30d7f`, **on the proven branch** | r15 (`ae5f6e51511`) | all; only text after the end token | 165 unit tests; no engine yet | `endings.py` and `replies.py` once on each shape |
| Tests, and the engine before it shortens a prompt's buffers, wait for the GPU | `2026-12-29-tests-wait-for-the-gpu` | `4f74fddee2c` | r15 (`ae5f6e51511`) | all | no result in a record yet | nothing of its own |

## Decode

| Change | Branch | Code | Builds on | Acts on | Measured on | Left to test |
|---|---|---|---|---|---|---|
| Experts in memory start first, first read before its slot is chosen, rejected drafts' experts are kept | `2026-12-28-one-spark-decode` | `9e6aa4fc667`, **on the proven branch** | r13 | one, two | one: +7.6 to +9.9% with one request, +4.8 to +6.1% with four | two: only a replay of the kept experts |
| Pair counts by row and request | `2026-12-28-pair-counts-on-decode` | `51e9076626d` | decode | one (needs `pair_eviction`) | one, boots of an earlier form (`f929ebe81e6`) | two, with `pair_eviction` on: a simulation says 11% fewer misses in all, but four short code prompts miss more in their first step |
| Idle time's reads also after an answer that read ahead | `2026-12-28-idle-reads-after-an-answer` | `5aff3c52cf7` | pair counts | one, two (needs slots only) | unit tests; boot open | two: first token after a pause |
| Experts of copied text are named and read ahead | `2026-12-28-copied-text-on-decode` | `8192954d4fe` | pair counts | one (needs `pair_eviction`) | unit tests; boot open | as pair counts |
| Pair counts are halved after 8,192 rows, not 4,096 | `2026-12-28-pair-counts-8192-rows` | `602feeb9b19` | idle reads | one (needs `pair_eviction`) | replays: 1% fewer misses in all, 11% fewer for four answers after copying; tests not run | as pair counts |
| Weight of the experts that most prompts use, 1/6 | `2026-12-28-prompt-experts-weight` | `840ec68f5be` | 8,192 rows | one (needs `pair_eviction`) | replays; tests not run | as pair counts |
| Fixed price of a drafted row | `2026-12-28-fix-draft-price` | `a63c35b9f47` | r14 | one; other shapes have a fixed price already | unit tests; boots on dgx4 on 29 December | nothing, their price is untouched |
| Experts of the step before are evicted last | `2026-12-28-hold-last-step` | `c0c41aece75` | r14 | one | replays on one: level with 1 to 4 answers, up to +12% with copies; after a long prompt beside running answers the next 24 steps miss 3% more; boots on dgx4 on 29 December | nothing on two, a replay shows no change in any group |
| The newer half of the slots is kept only while steps are narrow | `2026-12-29-window-by-step-width` | `3b04a10a44a` | hold | one, two | replays: +0.7% with four answers, +1.4% with eight on one, none worse on two; not run | two: boots with eight answers |
| Pair weights count a step's requests by their rows | `2026-12-29-pair-weights-by-rows` | `4022855548d` | hold | one (needs `pair_eviction`) | replays on one: two copies beside two answers +3.7%, eight mixed +1.9%, one answer nothing; not run | as pair counts |
| Wide steps that only copy evict like answers | `2026-12-29-wide-steps-by-answer-rule` | `f015b1dd696` | pair weights | one from 32 rows, two from 64 | replays: four copies +0.9% on one, eight copies 6.6% fewer misses on two; not run | two: boots with eight copies |
| One eviction rule for prompts beside answers | `2026-12-29-one-eviction-rule` | `4114a289bc9` | the rows above, prompt victims | one, two | replays on one: 17, 11 and 9% fewer misses in all at 4,000, 30,000 and 120,000 tokens; not run | two: a prompt beside answers |
| Output head in two passes, one candidate a row | `2026-12-28-two-pass-head` | `43cc108a1cf` | r10 | one, which holds the whole head | one | four: another way, a Spark there does not know the best score of the others |
| `mma_throughput` in 38 configurations | `2026-12-28-mma-throughput` | `101393b6d39` | r12 | all; the largest gains are four Sparks' projections, up to +17% a kernel | kernels of all shapes, no boot | **four Sparks first**, then three and two |
| Kernel limits by shape: expert tiles, attention, drafter's head | `2026-12-28-kernel-limits-by-shape` | `7ccd30479d9` | r10 | all, with a limit for each | kernels of all shapes | four: 80 to 200 rows (16 and more requests) and attention; two: tiles from 512 rows |
| Expert tiles for one Spark, from 96, 192 and 1,280 rows | `2026-12-29-expert-tiles-one-spark-for-candidate-91` | `a54fadff90d` | the proven branch and the kernel limits | one | kernels: +0.7 to +18.6%; no boot | nothing, the limits are its own |
| Expert tiles for two Sparks, from 205, 568 and 1,280 rows | `2026-12-29-expert-tiles-two-sparks-for-candidate-91` | `a32b5813ab1`, `fe94509683c` | tiles for one | two | kernels: +3.5 to +14.6% at 205 to 511 rows, +1.0 to +6.5% at 568 to 1,023, 0 to +5.5% from 1,280; no boot | **two**: first token of prompts of 205 to 2,000 rows |
| Split steps up to 768 rows in bands | `2026-12-29-split-steps-in-bands` | `87ea78a4dab` | r14 | three, four | kernels without the exchange between Sparks: three +2.4 to +8.6% at 205 to 511 rows, -1.4 to +3.9% at 512 to 768; four +0.8 to +5.1% at 409 to 768; no boot | **four**, then three: first token at 448, 512, 640 and 768 tokens |
| Attention's splitting kernel up to 8, 18 and 32 rows | `2026-12-29-attention-limits-for-candidate-91` | `a386d625901`, `16152797220` | the proven branch and the kernel limits | one, two, four | kernels: +31 to +84% with 1 to 3 of 6 rows live, about level with all live; no boot | four: decode with five requests |
| Index of six rows over all positions | `2026-12-29-index-six-rows` | `dd400c54f34`, record corrected in `615cafab761` | kernel limits by shape | all, with 1M context | kernels: 5 to 25 us a step; no boot | nothing of its own, goes with the attention boots |
| Pace of the decode prefetch | `2026-12-28-prefetch-fill-rate` | `f673afb8e80` | r12 | all; about half of the lines are lost on every shape | one, two boots: level with one request, +0.9% with four, same answers | **four Sparks**, where the pace mattered before, then three |
| Split attention kernel up to 24 rows | `2026-12-29-attention-limits-for-candidate-91` | `c6c4ed20fd8` | the proven branch and the kernel limits | all (4 to 6 rows on one, 8 to 12 on two) | kernels: 0.4 to 1 ms a step at most; no engine has run it | boots on four, then three |
| Experts are copied to their slots by a kernel, not by the copy engine | `2026-12-28-send-guesses-copy-kernel` | `fc0faffed7c` | an earlier form of the guesses, on r10 | one, two (needs slots in GPU memory) | one, one short screen: 20.111 tok/s against 20.019 | two boots with and two without; long prompts |
| The shared expert starts before the routes are read | `2026-12-28-shared-expert-before-routes` | `5e473454b79` | r10 and a first form of the prefetch's pace | one, two (needs slots) | unit tests; at most 2 ms a step on one, calculated | one: has to move into the native reader's wait first, then boots; two: after that |
| A middle pass in the output head | `2026-12-28-head-middle-pass` | `6265fcda949` | an earlier form of the two-pass head | one, which holds the whole head | nothing, never compiled; calculated: 2.7 MB read after the first pass instead of 10.3 | needs 512 fitted directions first |
| The live rows decide which attention kernel does the work | `2026-12-29-attention-pair` | `f44c0998005` | attention limits | all: 9 to 12 rows on one, 19 to 24 on two, 25 to 48 on three, 33 to 48 on four | nothing, not compiled; calculated at best 0.28 ms a step on four with six prose requests, 0.32 on two with four | timing and unit tests, then boots on four and two |
| Likely experts are read beside each step | `2026-12-29-reads-beside-steps` | `df987c886f5` | prompt victims | one (needs `pair_eviction`) | replays: with 16 a step, a step misses 3 to 8 fewer; the first step of a prompt 13 to 60 more | two: only with names of its own; first whether the two nodes may differ in a decode step |
| Which experts and drafts the next step needs, known beforehand | `2026-12-29-know-the-next-step` | - (recording and replays only) | replays of `2026-12-28-better-draft-choice` | one, less on two | a recording on one; the fits run, no result yet | two: both nodes must decide from the same numbers |
| `pair_eviction` is no setting any more, eviction by pairs is the only way | `2026-12-29-pair-eviction-for-candidate-91`; first form `2026-12-29-pair-eviction-only-way` | `b29d28e2b1d` | round five and the pair counts behind the launch | one (as today), two (new there) | two, two boots: decode +1 to +5% with four requests; the first token of four prose questions after answers in code 15% later | a constant against that loss, then two boots |
| The same together with the plan of every long prompt | `2026-12-29-expert-slots-one-way` | `79fbd19cd5a` and `8fadd7c299a` | the two branches | one, two | the arm `all` of the two-Spark window: see the row above | nothing: for that window only, never to be merged |
| Index scorer: three faults repaired, four blocks an SM instead of five | `2026-12-29-index-scorer` | `97aca91a64e`, `b40975f301b` | r15 (`ae5f6e51511`) | all with 1M context, from two requests on, and prompt chunks from 97 rows | timed on dgx1: level where it would still act, prompt chunks of 97 to 128 rows. **Dropped**; its three repairs are in the kernel limits for the candidate | nothing |
| A group of the index scorer holds the rows of one request | `2026-12-29-index-request-groups` | `1f1e8e416d6` | index scorer | all with 1M context, from two requests on | timed on dgx1: slower than all positions for whole requests. **Not for merging** | nothing |
| How long a copy may be: 15, 20, 24 or 30 drafts, or no number at all | `2026-12-29-copy-length` | - (a measurement) | the one-Spark test build with the draft price | one; three and more serve 30 already | replays: counted by row, the length costs later work nothing | two: not known what it does there |
| Every decode step scores the index over all positions | `2026-12-29-index-all-positions-for-candidate-91` | `ce14be5467d` | the proven branch and the kernel limits | all with 1M context | kernels on dgx1: 0.07 to 1.39 ms a step instead of 0.49 to 2.66 with two and four requests; no engine | decode with one, two, four and eight requests at 4K and 32K, on each shape |
| Every decode step scores the index over all positions | `2026-12-29-index-all-positions-alone-for-candidate-91` | `6df629fb3a5`, `deaadc2aa12` | the proven branch | all with 1M context | kernels on dgx1: 0.07 to 1.39 ms a step instead of 0.49 to 2.66 with two and four requests; no engine | decode with one, two, four and eight requests at 4K and 32K, on each shape |

## Long prompts

| Change | Branch | Code | Builds on | Acts on | Measured on | Left to test |
|---|---|---|---|---|---|---|
| Missing experts spread evenly over the layers | `2026-12-28-even-misses-r13` | `45182f57d33`, **on the proven branch** | decode | one (needs `prefill_next_use`) | one, two boots against three: first token 4.6 to 8.2% sooner above 100,000 tokens | two: nothing would change, its slots hold all experts of the 20 layers |
| Less time between a layer's routes and its experts | `2026-12-28-prompt-gaps-r13` | `9898f30a6fa` | even misses | one, two | one, two boots: 5.3 to 9.0% together with even misses; four code requests decode 1 to 2% slower, not explained yet | two: the faster count of routes should save up to 35 ms of a 16K chunk of 2.6 s (calculated); the rest needs its prompt plan and 16,384 rows |
| The next layer's missing experts are read during attention | `2026-12-29-read-ahead-in-attention` | `82992b43ad4` | even misses | one, from 8,192 rows | nothing yet; arithmetic: up to 1 s of 7.7 s a full chunk | two: nothing while its slots hold all experts of the 20 layers |
| What a prompt evicts: the experts least likely to be read again | `2026-12-28-prompt-victims` | `8262b18c686` | weight 1/6 | one, two | replays on one: prompts of 1,400 to 3,600 rows miss 23 to 24% fewer experts before the first token; four boots under way | two: 23 to 47% fewer in a simulation with one Spark's routes, two boots |
| Two Sparks keep the experts of the first 20 layers through a prompt | `2026-12-28-two-spark-prompt-plan` | `42804f6b4a7` | r12 | two (turns `prefill_next_use` on) | arithmetic only | **two Sparks**, its script is ready; for the last chunk use the order of `prompt-victims` with this plan's reading ahead (simulated: 964 waits against 994, and 60 misses a later step against 87) |
| Slots that the drive writes itself, and more read ahead | `2026-12-28-copies-during-prompts` | `c1c081abcf3` | r10 with the 96-row kernels; on r13 with the next row in one commit: `9163505bc2c` on `2026-12-28-prompt-stack-r13` | one | nothing in an engine; calculated 1.3 to 1.5 s less of a 9.7 s chunk, before even misses | two: not looked at |
| Two prompt chunks read a layer's experts once | `2026-12-28-two-chunks-a-layer` | `17f6ca4d443` | r10 with the 96-row kernels | one, while a prompt is alone | 110 unit tests, no engine | two: nothing while its slots hold all experts of the 20 layers |
| Staging in huge pages | `2026-12-28-staging-in-huge-pages` | `bf2cd6c9bce`, take only this commit: it sits on the third step of `start-kernels-before-reads`, which was slower | r10 | one, two (slots in GPU memory) | one, a first form: 49 us of the CPU for 8 MiB of reads instead of 92 | its unit test, an engine run; two: the same |
| Why copies finish late | `2026-12-29-late-copies` | - (a measurement, `pieces.patch`) | prompt gaps | one; two in the first chunk of a planned prompt | one, a first record: none of the four supposed causes; three are left | two: after the prompt plan, how much of the first chunk is waiting |
| A layer's kernels start while the drive still reads ahead | `2026-12-29-prompt-gaps-with-read-ahead` | `cc6e192e166` | prompt gaps and the reading during attention | one | nothing yet, no record of its own | as the two it joins |
| One rule for the last chunk of a planned prompt | `2026-12-29-last-chunk-two-sparks` | `1c05533e137` (a merge) | two-Spark prompt plan and prompt victims | two (needs the plan on) | simulated: 964 waits against 994, 60 misses a later step against 87 | **two**: prompts of 30,000, 60,000 and 120,000 tokens with and without |
| `prefill_next_use` is no setting any more, every long prompt has a plan | `2026-12-29-prompt-plan-for-candidate-91`; first form `2026-12-29-prompt-plan-only-way` | `263b46c2805` | round four | one (as today), two (new there) | two: first token 3.6 and 4.0% sooner at 40,000 and 100,000 tokens by the plan, 8.4 and 7.1% together with round four; decode level, answers the same | nothing; two has no boot of round four without the plan |
| Two prompt chunks read a layer's experts once, on the read-ahead during attention | `2026-12-29-two-chunks-on-read-ahead` | `ff50a822383` | prompt gaps and the reading during attention | one, while a prompt is alone | nothing has run | two: nothing while its slots hold all experts of the 20 layers |

## Memory

| Change | Branch | Code | Builds on | Acts on | Measured on | Left to test |
|---|---|---|---|---|---|---|
| Freed memory for more slots, 11 parts | `2026-12-28-one-spark-gains-64k` | `dc0597a3b74` | the combined one-Spark branch | see below | one, two boots each: +1.2 to +2.0% with one request, +4.0 to +4.3% with four, same answers | see below |
| The same parts on their own, before the host memory was made safe | `2026-12-28-memory-for-experts-r12` | `569d197ceb2` | r12 | see below | one, 4 KiB pages | do not use with 64 KiB pages |
| Window blocks shared by layers, ends of conversations on the drive | `2026-12-28-shared-kv-blocks-no-memory` | `7c5b8fb938d` | decode | all | one, 64 KiB pages, two boots each: decode +0.7 to 1.2% with one request, +1.8 to 2.6% with four, first token 1.6 to 2.0% sooner | four: `ring.sh four`; two and three have 0.6 to 0.7 GiB to gain |
| As many lent slots return as fit | `2026-12-29-memory-of-middle-prompts` | `d7755114d2d` | candidate-91 fixes | one | unit tests; boots open | nothing while no other shape lends slots |
| The slot count is right again after a failed move | `2026-12-29-slot-count-of-a-failed-move` | `b76f61c2829` | candidate-91 fixes | one | unit tests | nothing while no other shape lends slots |
| A dropped prompt buffer keeps its memory until the GPU is done | `2026-12-29-drop-buffers-when-idle` | `b1d67e59724` | candidate-91 fixes | one | unit tests, which reproduce the fault without it | nothing while no other shape lends slots |
| Free memory on CPU lists comes back during the start | `2026-12-29-memory-on-one-cpu` | `fc2160b3216` | candidate-91 fixes | all | one, two boots with it, one without and two recorded ones: 0.55 to 1.0 GiB more free at the lowest point, a first start 62 s shorter, same answers | two to four: `start_memory.sh` before and after |
| One GiB is counted for a compile process, not 1.5 | `2026-12-29-compile-process-memory` | `471c2f45789` | free memory during the start | one, two: the first start of a build | nothing yet; calculated nine processes instead of 5 or 6, about a minute less of 345 s | two: a start with an empty kernel cache |
| The vocabulary tables may lie in several pieces of the memory reserved for the display | `2026-12-29-display-reserve-in-pieces` | `5e13a3d8015` | r15 (`ae5f6e51511`) | all, on a node whose console splits the reserve | all tables fit beside dgx1's real screen, before 442 MiB did not; the screen wrote into none of them; one engine start on dgx1, 0.51 GiB less ordinary memory | a start of an engine on two and three |
| `slot_memory` is no setting any more, expert slots are in GPU memory | `2026-12-29-slots-in-gpu-memory` | `1fc90644672`, `b2f0913fb00`, **on the proven branch** | r15 (`ae5f6e51511`) | one, two; what is served stays the same | unit tests as on the base; no engine | one boot of one Spark, one each of the two shapes of two |
| Freed memory for more slots, the form for the candidate | `2026-12-29-freed-memory-for-candidate-91` | `2dadb30a48f` | r16 (`3e4970b73d0`) | one with 64 KiB pages: 5,781 slots | one boot on r16: 11 answers equal, lowest free memory 3.60 GiB; speed only in its first form, see the row of `2026-12-28-one-spark-gains-64k` | see below |

Parts of the freed memory by shape, each in commits of its own:

- **All shapes:** the row reader's large cache rows wait in its early buffers, its rings share their buffers, the readers share the early buffers for large steps, 16 KiB a read, one vocabulary for the API server's tokenizers.
- **By profile:** the ends of the packed vocabulary tables where these tables are in ordinary memory. That is so on `tp4-ring` and the switched shapes, where it is the largest part: 395 MiB a Spark. The drafter's token table where `display_carveout_weights` is off.
- **One Spark only, by a condition in the code:** host copies of GPU programs in a file (0.83 GiB measured) and rotary tables for the rows in use (448 MiB). Other shapes have both as well, so the condition can go once a boot there has tested it.
- **One Spark only:** one set of secondary graphs, the row readers' host memory lent to the slots.

Three and four Sparks have no expert slots. What is freed there can go to the KV cache: about 1.8 GiB a Spark on four, a tenth of the cache, once the two conditions are gone.
It does not get there by itself, `kv_cache_memory_bytes` has a fixed size in every profile. All sizes for other shapes are arithmetic, nothing of this has run on more than one Spark.

Branches that a later one replaced, or whose idea did not work, are not listed. [`ledger.md`](ledger.md) names them, and their records say why.

## What to try first on other shapes

1. **Four Sparks:** `mma_throughput`, kernel limits, the prefetch's pace, shared window blocks, the freed memory for the KV cache. After the SparkNet part of the host memory fix, since that is a fault there.
2. **Two Sparks:** the prompt plan, 96-row kernels, the decode gains, experts of the step before. After those, `pair_eviction` with the pair counts and copied text.
3. **Three Sparks:** what gains on four, with its own kernel limits.
