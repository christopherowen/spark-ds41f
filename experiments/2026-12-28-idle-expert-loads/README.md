# One Spark: read common experts back while nothing runs

- **Date:** 2026-12-28
- **Status:** kept. Passed the rule below on both boots of each arm. Measured on one Spark only.
- **Base commit:** `5392aa579d8` (candidate-91 r7, which reads the first experts in the background; this uses the same
  background reads).
- **One variable:** `spark_ds41` with and without the reads (`idle.json`, `base.json`).

## Why

An answer fills the slots with its own experts. The next chat's prompt then waits for the drive to bring back experts that
nearly every prompt uses, although the drive had nothing to do in between.

## What it does

- The pool keeps, for each layer, the share of the recent prompt steps (up to 4,096 rows, no decoding beside them) that used
  each expert.
- One second after the last step, a thread reads the experts that at least half of those steps used and that have no slot:
  at most 16 per layer. They take the slots that decode misses least, never one that a quarter of the prompt steps used.
- Any step ends the reads after the current batch (16 experts, about 0.3 GB). Slots of unread experts are free again.
- A failed read ends these reads until the next start and touches nothing else.
- One node only. On several nodes the ranks must hold the same experts, because the waves of a prompt are the same on all.

Which experts are in memory never changes the output.

## Test

On one Spark, two boots of each arm in turn:

```bash
experiments/2026-12-28-idle-expert-loads/arm.sh NAME base|idle pause,straight,four OUTDIR
```

`pause` leaves four seconds between requests, `straight` none. Kept if, on both boots, the first token of `pause` comes at
least 10% sooner, no group of `straight` or `four` decodes more than 1% slower, and every answer is the same as the base's.

Unit tests: `tests/kernels/moe/test_expert_idle_reads.py`, `test_expert_first_fill.py` and the other pool tests.

Added after the first four boots: `mid`, prompts of 366 to 2,955 tokens after a pause, and `next`, the next question of a
chat after a pause.

## Results

`spark-0013`, 4 KiB pages, the r6 image with `spark_ds41` of the arm. Order: `base-1`, `idle-1`, `base-2`, `idle-2`
(`runs/`). Ten requests a group, two of four for `four`. Means of a boot; speed is tokens per second after the first token.

| | First token, base (s) | with the reads (s) | | Speed, base | with the reads | |
| --- | --- | --- | --- | --- | --- | --- |
| `pause`, prose | 1.857, 1.859 | 1.428, 1.424 | -23% | 17.24, 17.26 | 17.20, 17.21 | -0.3% |
| `pause`, code | 1.612, 1.616 | 1.211, 1.209 | -25% | 20.82, 20.86 | 20.78, 20.87 | -0.1% |
| `straight`, prose | 1.698, 1.694 | 1.693, 1.694 | 0% | 17.90, 17.91 | 17.84, 17.87 | -0.3% |
| `straight`, code | 1.505, 1.505 | 1.497, 1.492 | -1% | 21.52, 21.59 | 21.56, 21.60 | +0.1% |
| `four`, prose | 3.978, 4.023 | 3.451, 3.453 | -14% | 25.84, 26.12 | 25.90, 26.49 | +0.8% |
| `four`, code | 4.087, 4.133 | 3.351, 3.360 | -18% | 26.83, 26.70 | 26.43, 26.71 | -0.7% |

| `mid` | 8.031, 8.036 | 7.840, 7.833 | -2% | 17.47, 17.48 | 17.41, 17.37 | -0.5% |
| `next` | 0.981, 0.982 | 0.802, 0.803 | -18% | 19.20, 19.30 | 19.24, 19.26 | 0% |

`mid` and `next` are of four later boots, `base-3`, `idle-3`, `base-4`, `idle-4`: six prompts and four chats.

- All 40 answers are the same in the first four boots, and all 18 in the later four.
- A prompt of about a thousand tokens or more uses most experts, so the reads help it little. One of the six, of 1,023
  tokens, starts 2.7% later on both boots (7.61 and 7.62 s against 7.81 and 7.82 s); the others start 1 to 6% sooner.
- A pause reads 287 to 640 experts (5 to 12 GB) in 0.4 to 0.9 s. The prompt after it reads about 5 GB less with one request
  and 7 to 10 GB less with four. What decoding reads does not change.
- Lowest free memory: 4.1 and 4.3 GiB without, 4.1 and 4.4 GiB with the reads; 3.9 GiB in all four later boots.

The first start of each arm took 129 to 131 s because the node had no kernels for this build yet; the second took 79 to 80 s.

Unit tests on the same node, in the r6 image: 882 passed, 6 skipped. Six tests of the first fill failed at first, because
the batch size had become a default argument that the tests could not change; callers name it now.

The repository's own tests, on `spark-0016`: 1,371 passed and 2 skipped, the same as at the base commit.
