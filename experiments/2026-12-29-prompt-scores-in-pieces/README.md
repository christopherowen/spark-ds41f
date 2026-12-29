# Prompt scores in pieces of 256 rows

**Status: passed, unit tests and one boot on one Spark.**

Base: `9aada036532` (`exp/2026-12-29-proven-next-with-freed-memory`). Branch: `exp/2026-12-29-prompt-scores-in-pieces`. One variable: how many prompt
rows have their logits in memory at a time when a request asks for scores (`prompt_logprobs`): 256 instead of 1,024.

## The problem

Every request with `prompt_logprobs` that is longer than all before it takes memory that nothing gives back until the engine stops:

- 14 prompts of 100 to 787 tokens took 4.7 GiB on one Spark (`exp/2026-12-29-shared-window-blocks`).
- Three prompts of 330, 560 and 800 tokens took 0.77 GiB (available memory plus the pages on the CPUs' lists: 3.93 to 3.16 GiB; boot `freed-1` of
  `exp/2026-12-29-memory-of-many-lengths`, `results/freed-1.json`).

When less than 2 GiB are available on one Spark, the memory guard stops the engine, and all open requests fail.

**The cause.** The scores need the logits of every prompt row: 129,280 FP32 values, 505 KiB a row. They were made for up to 1,024 rows at once, so a
prompt below that asked for one block of its own size, up to 505 MiB. PyTorch keeps a block after use and gives it out again only for a request that
fits. The block of a shorter prompt never fits a longer one.

## The change

`sampling/prompt_logprob.py` takes pieces of 256 rows. A piece is 126 MiB, and every prompt of 256 rows or more asks for that same size. vLLM's scores
of given token IDs go through the same constant.

- **No score can change:** the head gives a row the same bits in every batch, and top tokens, scores and ranks are made row by row. The unit test
  compares pieces of 256 and 1,024 rows bit by bit.
- The existing step that empties PyTorch's cache after 1,024 rows or more, when less than 8 GiB are available, stays as it was.
- **Not solved here:** the other buffers of a prompt step also get new blocks for new lengths. On one Spark that is little, because the engine empties the
  cache before each step of 1,024 to 4,095 rows: 18 rising lengths from 50 to 4,095 tokens took 0.83 GiB in `freed-1`. For two to four Sparks see
  `exp/2026-12-29-memory-of-many-lengths`.

## Commands

```
IMAGE=spark-ds41f:exp-candidate-91-r12 experiments/2026-12-28-one-spark-gains/tests.sh OUTDIR COMMIT 9aada036532 \
    tests/v1/worker/test_gpu_prompt_scores_in_pieces.py tests/v1/worker/test_gpu_logprob_ranks.py tests/test_canonical_rebase_regressions.py
experiments/2026-12-29-prompt-scores-in-pieces/boot.sh HOLDER      # one boot on one Spark, about 10 minutes; not used, see Results
```

`client.py` sends the prompts of `freed-1` in the same order (without its short questions for speed), then its three prompts with scores, then 14 more of 100 to
789 tokens. `compare.py` tells which answers and scores are equal and what the prompts with scores took.

**The boot answers a second question.** In the first boot of the base (`results/joined-1.json`) a prompt of 41,227 tokens took 22.3 s to its first token; two earlier
boots needed 19.9 and 20.2 s. There a prompt of 138,000 tokens that contains the same text had gone before, here it was the first long one. It also
read more from the drive before the first token: 207 GB against 187 and 188. So the client sends it as the first long prompt, again after the 138,000 tokens, and then another
text of about that length. If the first is slow and the second is not, the order explains it; the third tells whether the known text or any long prompt
before it is what helps.

## Results

**Unit tests** (`dgx4`, 29 December 2026, 02:48 UTC, `8a04d7281bc`, r12 image): 56 passed, none failed.

- 256 and 1,024 rows at a time give the same bits for prompts of 255 to 2,048 rows, as log-probabilities and as raw logits.
- After 14 prompts of 100 to 789 rows PyTorch keeps less than a third of what it kept with 1,024 rows, and less than 379 MiB. The most in use at once is
  below 152 MiB; with 1,024 rows it was at least 389.

**In the engine** (one Spark, `dgx4`, 29 December 2026, 06:25 UTC): measured in the boot of round four, which contains this change (`exp/2026-12-29-round-four-boot`, `ef5ac573a1f`),
instead of a boot of its own. Ten prompts with scores, 330 to 1,010 tokens, each longer than the one before:

| Available memory, GiB | |
|---|---:|
| after the first | 4.45 |
| after the ninth | 4.40 |
| after the tenth | 4.26 |
| lowest | 4.09 |

So the level holds; by calculation the ten would have taken about 3 GiB before. The scores of 330, 560 and 800 tokens equal those of `freed-1`, also after a full context.
The slow first long prompt came again there: 41,227 tokens took 21.44 s as the first long prompt and 19.19 s at the end of the boot. So the order explains it, not this change.

## Cluster shapes

- **Acts on:** all shapes, only for requests with `prompt_logprobs`.
- **Measured on:** one Spark. The loss itself was measured on one Spark only.
