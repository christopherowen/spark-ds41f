# Round four: late slots, prompt scores in pieces, the index over all positions, taller expert tiles

Status: merged, tests and boot to come. Base: `84301477269` (`exp/2026-12-29-proven-next`, candidate-91 r18 with the shared window blocks, the prompt gaps and 5,869 slots). Branch: `exp/2026-12-29-round-four`, one merge each.

| Part | Branch, commit | File it changes | On one Spark it should |
| --- | --- | --- | --- |
| lent slots come back sooner | `exp/2026-12-29-slots-back-with-all-lists`, `c1ec049de0b` | `expert_slots/cache.py` | end the refusals after very long prompts, up to 107 s with 563 slots fewer |
| prompt scores in pieces of 256 rows | `exp/2026-12-29-prompt-scores-in-pieces`, `8a04d7281bc` | `sampling/prompt_logprob.py` | leave 0.77 GiB more after three prompts with scores, and take nothing more for further ones |
| index over all positions in decode steps | `exp/2026-12-29-index-all-positions-alone-for-candidate-91`, `36c8a4c2eeb` | `tilelang/indexer.py` | save about 0.1 ms a step with one request, more with several and long texts |
| taller expert tiles from fewer rows | `exp/2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`, `05d7cdb0092` | `tilelang/moe.py` | save 3 to 19% of an expert layer at 96 to 192 rows |

Each part changes another file of the package, and each merge adds and removes exactly the lines its branch does. Git reported no conflict.

## What the boot has to show

1. **Memory:** rising lengths, then six prompts with scores (330, 450, 560, 700, 800 and 1,010 tokens), then 1,046,941 tokens and short and middle prompts after it. The boot before went down to 2.47 GiB in that order with three prompts with scores; the memory guard stops at 2. At least 3 GiB are expected here.
2. No line "expert slots stay without memory".
3. The recorded answers at temperature 0 again, and the three recorded next turns to the bit.
4. Speeds beside the boot before.

If an answer differs, the parts come out in this order: index, tiles, prompt scores, slots.

## Commands

On a node with 64 KiB pages, whose hold names `round-four`, from a checkout at `~/round-four/repo`:

    bash experiments/2026-12-29-round-four/boot.sh ~/round-four/out HHMM

Unit tests: `experiments/2026-12-29-proven-for-candidate-91/unit.sh OUT COMMIT @experts` and `@round-four` (the changed kernels, constant reads and prompt scores); `tests/test_prompt_memory.py` alone on a quiet node.

## Cluster shapes

- **Acts on:** the scores and the index on all shapes; the late slots and the tiles on one Spark.
- **Measured on:** nothing yet with all four.
- **To test on the others:** one boot of two Sparks and one of the ring with the recorded answers, for the index and the scores.
