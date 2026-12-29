# Round four: late slots, prompt scores in pieces, the index over all positions, taller expert tiles, the price of an added draft

Status: merged, tests and boot to come. Base: `84301477269` (`exp/2026-12-29-proven-next`, candidate-91 r18 with the shared window blocks, the prompt gaps and 5,869 slots). Branch: `exp/2026-12-29-round-four`, one merge each.

| Part | Branch, commit | File it changes | On one Spark it should |
| --- | --- | --- | --- |
| lent slots come back sooner | `exp/2026-12-29-slots-back-with-all-lists`, `c1ec049de0b` | `expert_slots/cache.py` | end the refusals after very long prompts, up to 107 s with 563 slots fewer |
| prompt scores in pieces of 256 rows | `exp/2026-12-29-prompt-scores-in-pieces`, `8a04d7281bc` | `sampling/prompt_logprob.py` | take one block of 126 MiB for prompts with scores of any length, instead of a new one for each longer prompt |
| index over all positions in decode steps | `exp/2026-12-29-index-all-positions-alone-for-candidate-91`, `36c8a4c2eeb` | `tilelang/indexer.py` | save about 0.1 ms a step with one request, more with several and long texts |
| taller expert tiles from fewer rows | `exp/2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`, `05d7cdb0092` | `tilelang/moe.py` | save 3 to 19% of an expert layer at 96 to 192 rows |
| the price of an added draft | `exp/2026-12-29-draft-price-on-proven-next`, `7bd0019407d` | `spec_decode/adaptive_verification.py`, `cluster_features.py`, two profiles | decode 1.1 to 1.4% faster with one request, 1.4 to 3.1% with four; two copying requests at once 1.1% slower |

Each part changes another file of the package, and each merge adds and removes exactly the lines its branch does. Git reported no conflict.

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

## Commands

On a node with 64 KiB pages, whose hold names `round-four`, from a checkout at `~/round-four/repo`:

    bash experiments/2026-12-29-round-four/boot.sh ~/round-four/out HHMM

Unit tests before it, on a node without an engine, about 10 minutes: `experiments/2026-12-29-round-four/tests.sh DIRECTORY` (the experts' list, the changed kernels, constant reads, prompt scores, then `test_prompt_memory.py` alone).

## Cluster shapes

- **Acts on:** the scores and the index on all shapes; the late slots and the tiles on one Spark.
- **Measured on:** nothing yet with all four.
- **To test on the others:** one boot of two Sparks and one of the ring with the recorded answers, for the index and the scores.
