# Round four: late slots, prompt scores in pieces, the index over all positions, taller expert tiles, the price of an added draft

Status: all tests passed, one boot on one Spark passed (`exp/2026-12-29-round-four-boot`), one on two Sparks together with the prompt plan. Base: `84301477269` (`exp/2026-12-29-proven-next`, candidate-91 r18 with the shared window blocks, the prompt gaps and 5,869 slots). Branch: `exp/2026-12-29-round-four`, one merge each.

| Part | Branch, commit | File it changes | On one Spark it should |
| --- | --- | --- | --- |
| lent slots come back sooner | `exp/2026-12-29-slots-back-with-all-lists`, `c1ec049de0b` | `expert_slots/cache.py` | end the refusals after very long prompts, up to 107 s with 563 slots fewer |
| prompt scores in pieces of 256 rows | `exp/2026-12-29-prompt-scores-in-pieces`, `8a04d7281bc` | `sampling/prompt_logprob.py` | take one block of 126 MiB for prompts with scores of any length, instead of a new one for each longer prompt |
| index over all positions in decode steps | `exp/2026-12-29-index-all-positions-alone-for-candidate-91`, `36c8a4c2eeb` | `tilelang/indexer.py` | save about 0.1 ms a step with one request, more with several and long texts |
| taller expert tiles from fewer rows | `exp/2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`, `05d7cdb0092` | `tilelang/moe.py` | save 3 to 19% of an expert layer at 96 to 192 rows |
| the price of an added draft | `exp/2026-12-29-draft-price-on-proven-next`, `7bd0019407d` | `spec_decode/adaptive_verification.py`, `cluster_features.py`, two profiles | decode 1.1 to 1.4% faster with one request, 1.4 to 3.1% with four; two copying requests at once 1.1% slower |
| an error line when the thread for idle reads ends | `exp/2026-12-29-idle-thread-error-on-proven`, `9e62dfee5ad` | `expert_slots/cache.py` | change nothing else |

Each part but the last changes another file of the package, and each merge adds and removes exactly the lines its branch does. Git reported no conflict.

## What the boot has to show

1. **Memory with scores:** ten prompts with scores of rising length up to 1,010 tokens (330, 400, 450, 500, 560, 630, 700, 800, 900, 1,010; 6,280 in all). Before, each took a new block of 505 KiB a token beside the old ones: 3.0 GiB for these ten by calculation, more than the 1.4 GiB
   between what ordinary prompts leave (3.44 GiB) and the memory guard's 2 GiB. With the pieces the level has to stay the same from the first to the tenth.
2. **Memory after 1,046,941 tokens**, with short and middle prompts after it: 2.47 GiB in the boot before. About 0.6 GiB of what is missing there has no known holder, so this boot takes the memory of each process.
3. No line "expert slots stay without memory".
4. The recorded answers at temperature 0 again, and the three recorded next turns to the bit.
5. Speeds beside the boot before.

If the index, the tiles or the draft price fail, they come out, and the prompt scores and the late slots go on alone: those two repair faults.

## What the boot showed

One boot on dgx4, no screen connected, 29 December, 06:25 to 06:47 UTC: `ef5ac573a1f`, the package of `d6743208faf`, 5,869 slots of which 563 are lent, `kv_cache_memory_bytes` 1,148,313,600. Reported; scripts and results are in `2026-12-29-round-four-boot`. GiB are available memory, in brackets with the free memory on the CPUs' own lists.

- **Answers:** 42 of 42 recorded ones the same. The scores of 330, 560 and 800 tokens, both prompts of 41,227 tokens and the full context as in earlier boots; six scored prompts the same after the full context as before it; three recorded next turns to the bit. No error, no failed read.
- **Ten prompts with scores**, level with the lists at the end of each: 4.45, 4.44, 4.44, 4.44, 4.41, 4.41, 4.41, 4.40, 4.40, 4.26. From the first to the tenth 0.19 GiB, where the old way takes 3.0 for the ten by calculation. Lowest 4.09 (4.22).
- **Lent slots:** no refusal; back 0.03 s after the first token.
- **Start:** ready in 117 s, lowest 4.72 (4.99).
- **First token:** 41,227 tokens 21.44 s as the first long prompt and 19.19 s at the end; 138,574 tokens 42.6 s; 1,046,941 tokens 280.3 s, then 14.21 tokens a second.

| Lowest available memory during | GiB |
| --- | ---: |
| the recorded answers | 4.68 |
| 41,227 tokens | 3.92 (4.08) |
| 1,046,941 tokens | 3.77 (3.91) |
| six scored prompts after it | 3.48 (3.61) |
| 366 to 2,955 tokens | 3.18 (3.31) |
| 3,020 and 4,050 tokens | 2.95 (3.08) |
| **138,574 tokens, at its start** | **2.73 (2.91)** |
| 41,227 tokens again | 3.58 (3.85) |

2.73 GiB is just above the 2.71 asked for, 0.73 above the memory guard's limit.

| Decode in tokens a second, first token in s | this boot, dgx4 | common boot `1e6f109fa1a`, dgx1 |
| --- | --- | --- |
| one request, prose | 20.16, 1.45 | 19.95, 1.45 |
| one request, code | 24.71, 1.32 | 24.39, 1.31 |
| four, prose | 32.16, 2.78 | 31.87, 2.77 |
| four, code | 34.23, 2.80 | 34.38, 2.84 |
| after 366 to 2,955 tokens | 21.14, 5.43 | 21.86, 5.89 |

One boot each on two different nodes, so differences of this size prove no gain and no loss. After the middle prompts decode was 3.3% slower and the first token 7.8% sooner.

**Known limit, by calculation, not measured:** with a connected screen about 0.4 GiB less is available. The same order of prompts would then reach about 2.3 GiB, and 1.8 to 2.1 GiB if a text of a million tokens was sent to `/tokenize` before. The memory guard's limit is 2 GiB. Two repairs are in work: the engine gives back the cache of its position
tables when little is left, and the API server gives its memory back after a very long text.

## Which shapes lose memory to prompt scores

All of them run the same code. Measured is one Spark only: 14 prompts of 100 to 787 tokens took 4.7 GiB, three of 330, 560 and 800 took 0.77. The rest is read from the code. A prompt with scores that is longer than all before it, up to 1,024 tokens, takes at least 505 KiB a token on every node (129,280 FP32 values), because every node ends up with the whole vocabulary's logits.
On several Sparks the node's own part of them, before they are gathered, comes on top; its size was not measured. So 1 GiB lasts for at most 2,080 tokens, summed over such prompts, and ten like those above take at least 3.0 GiB on each node.
How many it takes to reach the guard depends on what a node has left above its limit (2 GiB, 3 on three and four Sparks). I found no recorded number for that on two to four Sparks, so no count is given for them.

What gives the blocks back: on one Spark every prompt step of 1,024 to 4,095 rows, and the end of every longer prompt, when the lent slots take their memory back. So there it takes prompts with scores in a row, with nothing longer between them. On the others only a prompt with scores of 1,024 tokens or more while less than
8 GiB are available, or a prompt step of more than 4,096 rows (`exp/2026-12-29-memory-of-many-lengths`).

With pieces of 256 rows the most is one block of 126 MiB, on several Sparks with the node's own part beside it.

## Tests on the joined tip

dgx3, 29 December, 05:17 to 05:32 UTC, r12 image, no engine (`results/tests.txt`):

| What | Commit | Result |
| --- | --- | --- |
| the experts' list, with the expert tiles (149), column strips (37) and idle reads (8) | `d6743208faf` | 441 passed |
| prompt scores in pieces, bit for bit those of the larger pieces; ranks of log probabilities | `776f662e905` | 18 and 27 passed |
| draft price, copied drafts, settings per shape | `776f662e905` | 93, 51 and 7 passed, 1 skipped |
| constant reads, prepared kernels, candidate blocks | `776f662e905` | 7, 9 and 2 passed |
| launch order and waits, alone on the node | `776f662e905` | 15 passed |
| `test_prompt_memory.py`, with the late slots' test, alone on the node | `776f662e905` | 16 passed |
| the sparse index: `test_deepseek_v41_tilelang.py` | `d6743208faf` | 135 passed, 1 skipped, in 612 s, on dgx1, image r15-locked, with an empty kernel cache. In the run on dgx3 it was still compiling after 12 minutes and was stopped |

`d6743208faf` differs from `776f662e905` in the package only by the error line of the idle thread and its test. Tests of the repository (topology, recipe, KV capacity): 100 passed.

## Who holds 0.6 GiB after a full context

**Answered by the boot:** a request to `/tokenize`. Anonymous memory of each process around a text of 1,046,941 tokens, MiB:

| | API server | engine | client | available | with the lists |
| --- | ---: | ---: | ---: | ---: | ---: |
| before the full context | 1,043 | 2,186 | 54 | 4,315 | 4,648 |
| after its answer | 1,170 | 2,661 | 54 | 3,895 | 4,036 |
| before `/tokenize` of the same text | 1,174 | 2,648 | 55 | 3,884 | 4,050 |
| after it | 1,397 | 2,648 | 65 | 3,417 | 3,814 |
| after a second one | 1,402 | 2,648 | 66 | 3,421 | 3,806 |

- `/tokenize` takes 467 MiB: 223 stay in the API server, about 230 lie free on the CPUs' own lists, 11 are the client's. A second one takes nothing more.
- The prompt itself leaves 127 MiB in the API server.
- The engine's 475 MiB are the position tables: two new areas of 256 and 224 MiB, locked.
- Together about the 1.0 GiB between 3.97 and 2.96 in the common boot. There 0.64 GiB went between 03:24:47 and 03:24:54 UTC, while the server answered the first `/tokenize` calls for 3.4 million characters.

What follows was measured before the boot and is about the tokenizer alone. `tokenizer_memory.py` measured it alone, in the image, with 64 KiB pages:

| MiB a process holds | as it is | ids of 32 bits in the cache |
| --- | ---: | ---: |
| before | 517 | 518 |
| after a chat message of 982,559 tokens, four times in a pool of threads | 695 | 676 |
| then after `malloc_trim(0)` | 665 | 642 |
| after both ways and both threads | 690 | 660 |
| caches of pieces emptied, trimmed | 645 | 643 |

**So the tokenizer keeps about 0.18 GiB, not 0.64.** Of that, `malloc_trim` gives back 0.03, and the caches of pieces hold 0.04 to 0.06, three times what they count, because each id is a Python number. The ids of 32 bits (same ids by checksum) are a small repair worth 0.03 GiB here, and more with many different long prompts: each cache may grow to 64 MiB by its own count.

## Commands

The boot: `experiments/2026-12-29-round-four-boot/boot.sh`.

Unit tests before it, on a node without an engine, about 10 minutes: `experiments/2026-12-29-round-four/tests.sh DIRECTORY` (the experts' list, the changed kernels, constant reads, prompt scores, then `test_prompt_memory.py` alone).

## Cluster shapes

- **Acts on:** the scores and the index on all shapes; the late slots and the tiles on one Spark.
- **Measured on:** one Spark with 64 KiB pages, one boot; two Sparks over the direct link, one boot together with the prompt plan (`263b46c2805`, 109 of 109 answers the same).
- **To test on the others:** one boot of the ring with the recorded answers, for the index and the scores.
