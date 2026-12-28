# Load what similar earlier answers used

**Status: replayed only. A small gain on prose, none on code; not built.** Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10).

## Why

The start of a prose answer is dear on one Spark. In the recording `natural` of `exp/2026-12-28-draft-price-by-experts` its steps miss:

| Steps of the answer | 0-3 | 4-7 | 8-15 | 16-31 | 32-47 | 48-63 | 64-95 | 96-159 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose, missing experts a step | 93 | 80 | 67 | 46 | 38 | 30 | 32 | 25 |
| code | 71 | 54 | 83 | 76 | 67 | 78 | 66 | |

Of all missing experts, 24% were used earlier in the same answer, 29% only in the answer before, 47% in neither. The drive is idle for part of
each step. Could it load what the answer will need over the next steps, going by earlier answers that used the same experts?

## Replay

`topic.py` runs the recorded steps through the real `GlobalExpertSlotPool`. After each step it may load a few absent experts whose chance of
use within 48 steps is high. The chance comes from the earlier answers (`all`), from the earlier answers weighted by how much their experts
agree with this one's so far (`like`), or from the answer itself (`oracle`, the bound). A loaded expert is charged 0.25 ms, an assumption.

Best setting, at a chance of 0.7 and up: prose misses 36.7 instead of 41.1 with 4.1 loads a step, 77% of them used within 48 steps, and its
step gets 2.8% shorter; code gets 1.0% longer. Perfect knowledge gives 10.0 and 4.1%. All settings: `runs/topic.txt`.

## What to know before going on

- The setting was chosen on the answers that it is judged by, and there are only two kinds of text, in turn. So 2.8% is an upper estimate.
- Code would need a higher chance or a limit of its own.
- It uses the same idle drive time as the read-ahead for the next layer, which gains more. Look at it again after that has been changed.
- The first try ended with "cannot allocate memory": 17 pools at once need `--ulimit memlock=-1`.

```bash
docker run ... (as in `2026-12-28-expert-half-life`, whose `pool.py` it uses) topic.py /runs
```
