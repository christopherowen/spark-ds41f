# Likely experts read beside each step

Status: written on 2026-12-29, replayed; no engine has run it yet.

Base: `exp/2026-12-28-prompt-victims` at 6a85d14204f. One variable: experts are named for the coming steps and read while nothing else waits for the drive.

## Question

With one request on one Spark, a step reads about 1.1 GB from a drive that could deliver 1.7 GB in the same 134 ms: it stands still while the GPU computes a layer
whose experts are all there, during the head and during the drafter. The read-ahead fills a part of that with guesses for the very next layer. Can the rest fetch experts that
the steps to come will miss?

## Change

- **Who names:** `pool.namer`, called once a step, when the drafter starts, or at the step's first layer without one. `MostUsedExperts` names the 32 missing experts that are worth
  most by the measure that also chooses the victims: how often decode used them lately, times how often they were used together with the last step's. Only those worth more
  than the expert that would go. It needs no fit and takes 0.09 ms on a Mac.
- **Another source of names** can take its place: `names(pool)` returns three arrays, layers, experts and the chance that the next step needs each; or it calls
  `pool.offer_names(layers, experts, chances)` itself, also several times a step. New names replace those not asked for yet. A namer has to leave out names that are
  worth less than what they push out: the pool compares nothing.
- **When they are read:** while the CPU waits for a layer's routes. Two names are asked for at a time, eight in the first layer, whose wait covers the head and the drafter, because a name
  takes its slot when it is asked for. They go after the guesses for the next layer, one read of 1 MiB a turn with at most 4 MiB on the way, never while a layer waits for experts, and
  not in the last 0.7 ms before the usual time of the next routes. This last limit so far held for guesses only; now it holds for all reads of this kind, also for copied text's
  and the drafter's own experts.
- **What stays safe:** the slots of the last layer that ran and all of the drafter's are not given away, since the GPU may still read them. The names are dropped when a prompt starts and
  when the pool fills itself while idle. A name decides what is read early, never a result.
- A named expert keeps its own score when it lands; only a use raises it.
- The timing line of the log ends with `names: read, used`.

## Replay

One recorded boot, 5,640 slots, a simulation (`runs/replay.txt`). Missing experts of each answer step:

| read beside a step | one prose | one code | four prose | four code | used in the next step | within eight |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 31.1 | 54.6 | 74.0 | 120.0 | | |
| 4 | 30.1 | 53.5 | 72.1 | 117.7 | 10% | 38% |
| 8 | 29.1 | 52.3 | 70.7 | 115.6 | 9% | 35% |
| 16 | 27.6 | 50.1 | 68.4 | 112.2 | 7% | 31% |
| 32 | 25.6 | 46.5 | 65.0 | 106.8 | 6% | 27% |

At 16 a step and 1.12 ms for each expert that a step waits for, that is 4 to 5 ms of a step of about 134 ms, before what the reads themselves cost.

**What gets slower in the replay:** the step that reads a prompt misses more, because the names push out experts that prompts use. At 16 a step: one prose 852 to 898, one
code 825 to 948, four prose 2,046 to 2,083, four code 1,878 to 1,916. For one code request that is about 0.14 s at the first token, won back after about 28 steps. The replay
has no idle reads after an answer (`exp/2026-12-28-idle-reads-after-an-answer`), which fetch those experts back when the node rests between two requests.

**What it does not count:** the CPU's time for the reads, 12 us to start and about as much to copy each MiB, which falls into waits; the memory bandwidth of 16 experts a step, 285 MB read and
written; and reads that are still on the way when a layer's own begin.

The chance that a name is needed in the next step follows its worth `w` closely, `w / (w + 200)`: worth 8 gives 5%, 16 gives 9%, 32 gives 15%, 64 gives 22%.

## Rule, written before the first boot

- It acts if the log shows at least 8 names read a step with one request, and fewer misses a step than in the boots without it.
- It is kept if single requests answer faster than in both boots without it, prose and code, and all answers are the same at temperature 0.
- First tokens are compared too: later by more than 2% in a group has to be explained, or avoided, before a merge.
- One boot shows whether it acts. A gain counts only with a second one.

## How to run

`node.sh` of this branch, with the arm `beside`: the unit tests, then the boot, compared with `with-1` and `with-2` of `exp/2026-12-28-prompt-victims`, which are the same code
without this change:

```
bash node.sh beside-1
```

Unit tests: `tests/kernels/moe/test_reads_beside_steps.py`, in the part `fast` of `experiments/2026-12-28-prompt-victims/tests.sh`.

## Cluster shapes

- **Acts on:** the shapes with expert slots and `pair_eviction`, today one Spark only. Two Sparks have no pair counts and so no namer; `offer_names` works there too.
- **Measured on:** no shape yet; the replay is of one Spark.
- **To test on one Spark:** single prose and code, four at once, first tokens after a pause and without one, equal answers.
- **To test on two Sparks:** only with a namer. How many names are asked for depends on which reads have landed, and that differs between the nodes, so the two may come to hold different
  experts. Not checked: whether anything relies on both holding the same, and what a step loses when only one node misses an expert. To be answered before a boot there.
- **On three and four Sparks:** nothing to test, all experts are in memory.
