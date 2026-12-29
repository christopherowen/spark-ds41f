# Round four: late slots, prompt scores in pieces, the index over all positions, taller expert tiles, the price of an added draft

Status: merged; all tests passed; boot to come (`exp/2026-12-29-round-four-boot`). Base: `84301477269` (`exp/2026-12-29-proven-next`, candidate-91 r18 with the shared window blocks, the prompt gaps and 5,869 slots). Branch: `exp/2026-12-29-round-four`, one merge each.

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

Open. In the common boot 0.64 GiB went between 03:24:47 and 03:24:54 UTC, while the API server answered the first `/tokenize` calls for 3.4 million characters and before their prompt step. So the tokenizer was the suspect. `tokenizer_memory.py` measured it alone, in the image, with 64 KiB pages:

| MiB a process holds | as it is | ids of 32 bits in the cache |
| --- | ---: | ---: |
| before | 517 | 518 |
| after a chat message of 982,559 tokens, four times in a pool of threads | 695 | 676 |
| then after `malloc_trim(0)` | 665 | 642 |
| after both ways and both threads | 690 | 660 |
| caches of pieces emptied, trimmed | 645 | 643 |

**So the tokenizer keeps about 0.18 GiB, not 0.64.** Of that, `malloc_trim` gives back 0.03, and the caches of pieces hold 0.04 to 0.06, three times what they count, because each id is a Python number. The rest of the 0.64 GiB is not explained by this. It can lie in what the server does around the tokenizer, in the client, which ran on the same node, or in the
engine. The boot of round four records the memory of each process. The ids of 32 bits (same ids by checksum) are a small repair worth 0.03 GiB here, and more with many different long prompts: each cache may grow to 64 MiB by its own count.

## Commands

On a node with 64 KiB pages, whose hold names `round-four`, from a checkout at `~/round-four/repo`:

    bash experiments/2026-12-29-round-four/boot.sh ~/round-four/out HHMM

Unit tests before it, on a node without an engine, about 10 minutes: `experiments/2026-12-29-round-four/tests.sh DIRECTORY` (the experts' list, the changed kernels, constant reads, prompt scores, then `test_prompt_memory.py` alone).

## Cluster shapes

- **Acts on:** the scores and the index on all shapes; the late slots and the tiles on one Spark.
- **Measured on:** nothing yet with all four.
- **To test on the others:** one boot of two Sparks and one of the ring with the recorded answers, for the index and the scores.
