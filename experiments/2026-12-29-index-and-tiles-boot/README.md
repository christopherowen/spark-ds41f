# The index over all positions and taller expert tiles in an engine: one Spark

**Status: ready, not run, and only needed if one of the two branches is taken out of `exp/2026-12-29-round-four`,** which has both and boots on dgx4 on 29 December. The branch is for this test only; merge the two branches below.
Written for dgx3, right after the boots of `exp/2026-12-29-memory-round-two`.

**Base commit:** `84301477269` (`exp/2026-12-29-proven-next`). **One variable:** the package `spark_ds41` with or without two merged branches. Both choose between kernels that write the same bytes; the first also repairs two index
scorers:

- `exp/2026-12-29-index-all-positions-alone-for-candidate-91`: decode steps of up to 96 rows select over all positions
- `exp/2026-12-29-expert-tiles-one-spark-alone-for-candidate-91`: on one Spark the 32-, 64- and 96-row tiles start at 96, 192 and 1,280 rows

**Compared with:** the boot `old-2` of that round on the same node, the same image, profile (5,869 slots, 563 of them for prompts), kernel cache and clients. Its package is the base.

## Expected, written before the boot

- **Answers:** all the same.
- **First token** at 128 to 2,000 tokens: level. The tiles are faster by their own timing, but the same tiles were level in an engine last night (`2026-12-29-kernel-limits-boots`), because most of that time goes to the drive.
- **Decode:** level. The index saves 0.3 to 0.5% of a step on one Spark by its own timing. One boot of each cannot show that.
- **Memory:** level within 0.1 GiB. The scratch for the index at 96 rows is now reserved at the start.

**Rule:** an answer that differs is looked into first. A group counts as slower or faster only outside the spread of a prompt's repeats within a boot and twice the standard error over the requests. With equal answers and no slower
group both branches may go in. What this boot cannot show: the gain on three and four Sparks, where a decode step is shorter and nothing waits for a drive.

## Workload

1. The prompts of that round (`client.py` of `2026-12-29-memory-of-middle-prompts`), then the recorded prose and code prompts with one and four requests, against the recorded answers.
2. `client.py` with `prompts.json`: two requests at once; 128, 512, 1,000, 2,000 and 4,000 tokens of two texts, each prompt twice; 16,000 tokens of two texts, alone and both at once; three conversations of three turns.

`old-2` runs both, the second one right after the first.

## Commands

    prepare.sh ~/index-and-tiles                                                        # once, no GPU: prompts.json
    python3 client.py http://127.0.0.1:8000 ~/index-and-tiles/prompts.json OLD2/first-tokens.json all   # in old-2, after the recorded prompts
    boot.sh HOLDER 0745 OLD2                                                            # in ~/index-and-tiles/repo, a checkout of this branch

## Cluster shapes

One Spark. The index change acts on every shape, the tiles on one Spark only; what is missing on two and more stands in their own records.
