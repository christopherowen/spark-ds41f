# The joined changes on four Sparks: one start

Status: done on 29 December, 07:28 to 07:36 UTC. It starts and serves, and all answers are right. One start, no timed comparison. Tests only: nothing here goes into a candidate.

- **Base commit:** `8705c124767` (`exp/2026-12-29-rounds-four-to-six`): candidate-91 r18, the proven changes, round four, the locked host memory of SparkNet, the plan for long prompts as the only way, and round six: the drafter's head in two passes and copied text read ahead. The last two act on one Spark only, but for one part of the head.
- **Question:** does it start and serve on `tp4-ring`, and are the answers right? Nothing since r18 has run on three or four Sparks. What acts there:

| Change | Where it acts | What tests it here |
| --- | --- | --- |
| Locked host memory (SparkNet) | the start; prompts above 2,048 tokens | locked bytes on each node, the loaded library, the prompt of 8,000 tokens |
| Shared window blocks | layout of the KV memory, long prompts, a conversation's next turn | 8,000 tokens, its next turn with the saved conversation and without, 40,000 tokens if there is time |
| Index over all positions | every decode step of up to 96 rows | every answer, compared with the recorded ones |
| Prompt scores in pieces | requests with `prompt_logprobs` | 200, 1,000 and 3,000 tokens, each twice |
| One candidate a row: a checked decode step asks each rank for its best token of a row instead of its best four (`runner/mixin.py`, `vocab_parallel_pairs_from_head`) | every checked decode step | every answer at temperature 0; four sampled ones with a fixed seed, twice |
| Buffers for the sampling settings | penalties, bias, forbidden words, budget for thinking | one of each, twice, beside a plain question |

- **Recorded answers to compare with:** `sonar determinism --wide` of candidate-91 on this ring (`2026-12-28-retire-nccl`, two boots, and the same digests since `2026-12-25-vllm-0.36.0`): without thinking `7b4a6554e315` with scores
  and `3a73fccb642e` for the text, with thinking `5ec5cb8ff2f4` and `8a1b3c577df0`. r18 itself has no recorded run on four Sparks.
- **If it fails,** the place says what comes out: in the start, SparkNet's exchange region points to the locked memory and the size of the KV memory to the window blocks; in the first checked decode step, to the one candidate a row (then rounds four and five go on without round six) or to the index;
  only in requests with `prompt_logprobs`, to the scores in pieces; only in requests with penalties and the like, to the settings buffers.

## Result

Commit `fd3167d8050` (the package of `8705c124767`), one start. No line with an error in the four engine logs, and all nodes empty at 07:35:43.

- **Ready after 136 s**, with four kernels compiled anew. A warm start of candidate-91 on this ring took 88 to 102 s.
- **SparkNet with its three patches ran on every node:** the files in the container have the digest `bcff599e15c871e7`, those of image r12 `bd2a8bcf10d8b525`. They differ in `host_memory.py`, `mesh.py` and `runtime.py`; the built library is the same in both images.
  The kernel counts 577,961,984 bytes of each engine as locked, 570,490,880 of them in one mapping.
- **All answers are as recorded.** `sonar_determinism.py --wide` has 0 differences in its six cases and gives the recorded digests, without thinking (`7b4a6554e315`, `3a73fccb642e`) and with it (`5ec5cb8ff2f4`, `8a1b3c577df0`). Its long prompt had the default 400 lines here: `d388b849e846` and
  `5ec2e7f66f7d`, equal to those of candidate-87's record. Candidate-89 and later records name `081f4dab4b46`, which belongs to the 700 lines of the release's check.
- **All repeats of the own requests are equal** (`results/requests.txt`): at temperature 0 alone, beside three others and at the end; sampled with a fixed seed twice, and alone as beside three others; each sampling setting; prompt scores of 200, 1,000 and 3,000 tokens; prompts of 7,429 and 35,485 tokens;
  the next turn of a conversation with the saved part and without.

| Lowest available memory, GiB | dgx1 | dgx2 | dgx3 | dgx4 |
| --- | ---: | ---: | ---: | ---: |
| while starting | 10.3 | 11.8 | 12.1 | 12.0 |
| while answering | 10.9 | 13.1 | 12.8 | 13.1 |

`results/summary.txt` names lower values, 5.8 to 10.0 GiB. They are from the seconds in which `cluster start` and `cluster stop` put the free memory in order, before the engine is there and after it is gone.

Speeds, as a hint only: 87 to 139 tokens a second with one request; first token after 0.6 s for 7,429 tokens and 2.1 to 2.2 s for 35,485.

**What it does not show:** whether round six is faster on four Sparks, and how it behaves over hours or with many requests. That needs timed runs against r18.

## How it is started

`ring.json` is the candidate's `tp4.json`. No image of this code exists yet, so image r12 runs, which all four nodes have, with everything mounted over it that has changed since:

- `spark_ds41` from the checkout, which `cluster sync` puts on this commit on every node;
- the two tokenizer files of vLLM patch 0061 (`vllm-shared-vocabulary`), as in the two-Spark boots;
- **SparkNet with 17 patches:** its Python files and its built library from image `spark-ds41f:exp-candidate-91-r15-locked`, whose label names the same tree `1a74aef1ff11`. On two Sparks this SparkNet ran inside that image; only `dgx1` and `dgx2` have the image, and copying 42 GB would
  have disturbed the measurements on the other two. The labels of image r12 therefore still name the old SparkNet; `run.sh` proves the new one on every node: the digest of its files in the container, the library that the engine's processes have loaded, and the locked memory.

`upstreams.lock.json` and `source-manifest.json` are the candidate's with the sources of image r12.

```
# on dgx2, once: the three parts that are mounted
over.sh > over.tar
# on dgx1, outside the checkout, with a hold on all four nodes that names four-spark-start
~/four-spark-start/run.sh COMMIT 07:50
```

`run.sh` puts the shared checkouts on the commit and afterwards back, samples the available memory twice a second on every node, saves each node's log, removes its own folder and starts nothing afterwards.

## Cluster shapes

Four Sparks in the ring, 64 KiB pages. Three Sparks, 4 KiB pages and a switch are not covered.
