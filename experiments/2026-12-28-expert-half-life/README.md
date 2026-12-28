# A shorter memory of use for the expert slots on one Spark

**Status: replayed, nothing to build. Today's 128 steps and half of the slots stay.**

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1`, 4 KiB pages, one request at a time.

## Question

The pool counts how often each expert was used and halves the counts every 128 decode steps (`EXPERT_HALF_LIFE_STEPS`,
`model/model.py`). That was chosen for text that switches between prose and code on two Sparks
(`experiments/2026-12-14-tp1-tp2-offload-opt`). One Spark holds half as many experts. Would it read less with counts that
fade faster, or with another share of the slots ranked by use (`lru_window_frac`, today 0.5)?

## Rule, written before the replay

The real `GlobalExpertSlotPool` replays the recorded steps of `experiments/2026-12-28-draft-price-by-experts` with
half-lives of 256, 128, 64, 32, 16 and 8 steps and shares of 0.5, 0.25 and 1.0. An engine test is worth it only if a
setting makes the replayed step at least 2% shorter and does not lose when prose and code take turns.

The recording already takes turns: every prose prompt is followed by a code prompt. So that is the order "as recorded",
and the other orders run all prompts of one kind first.

## Result

`spark-0016`, 2026-12-28, CPU only, r6's image with this checkout's `spark_ds41` (`runs/half-life.txt`, all 60 lines). 2,291 steps,
5,212 slots. The replay misses 55.9 experts a step; the engine missed 50.5 and had read 17.8 ahead in time or in part.

| Prose and code in turn, as recorded | 256 | 128 | 64 | 32 | 16 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| missing per step, half of the slots ranked by use (today) | 55.7 | 55.9 | 56.3 | 56.7 | 56.8 | 56.5 |
| a quarter | 56.0 | 56.3 | 56.7 | 57.1 | 57.3 | 57.1 |
| all | 57.9 | 57.9 | 57.8 | 57.6 | 57.3 | 56.8 |

The best setting, 256 steps, makes a step 0.2% shorter in all three orders of the prompts. The rule asks for 2%. A shorter half-life
is 0.3 to 0.6% longer in the recorded order and at best even in the others.

An earlier, simpler stand-in for the pool had promised 5 to 12% fewer missing experts with a short half-life. It left out the prompts,
the distance to a layer's next turn, the floor per layer and the pair gain. The real pool does not confirm it.

Seen on the way: the same steps miss 48.9 experts instead of 55.9 when all prose comes before all code, and 250 slots fewer cost
3.6 missing experts a step, about 2.6% of its time.

```bash
docker run --rm --network none --security-opt seccomp=unconfined --ulimit memlock=-1 --cpus 18 -v $PWD:/r:ro -v RUNS:/runs \
  -w /r/experiments/2026-12-28-expert-half-life -e PYTHONPATH=/r/packages/spark_ds41 --entrypoint python3 \
  spark-ds41f:exp-candidate-91-r6 replay.py /runs /runs/half-life.json
```
