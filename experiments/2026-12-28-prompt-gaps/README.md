# One Spark: the GPU's gaps between a prompt layer's routes and its experts

- **Date:** 2026-12-28
- **Status:** written, not run yet
- **Base commit:** `exp/2026-12-28-even-misses`, which is 2c5b6873489 of `exp/2026-12-28-one-spark-gains` (candidate-91 r13 with that day's decode changes, the 96-row prompt
  kernels and expert slots from freed memory) with a long prompt's missing experts spread over the layers
- **One variable:** what the CPU does between a layer's routes and its expert kernels in a prompt chunk. Three steps.

## Question

The marks of steady 32K chunks (`2026-12-27-one-spark-limits/runs/chunk-64k-1`) show the GPU idle for 18 to 21 ms between a layer's routes and the first expert
kernel (`in>hits=182[10]`) in the ten layers that miss more than 96 experts. The other ten need the same work on the CPU, but the marks do not show it apart (`in>in`). At 18 ms a layer it
would be 0.36 s of a chunk's 9.9 s. Where layers wait for the drive anyway, a shorter gap gains nothing. It counts in layers that miss nothing or little, and
those become the rule once every layer misses about as many (`exp/2026-12-28-even-misses`).

## Steps

1. **One count of the routes.** A 32K chunk has 196,608 routes. The CPU went over them five times: twice for the experts' use, sorted all of them for the list of experts, and sorted each row
   to see that it names no expert twice. Now one count gives the first three, and the last compares whole columns.
2. **Few missing experts: the layer starts with those it has.** Up to 96 missing experts were waited for before any kernel started, 0.9 ms each. Only layers that missed more ran
   the others meanwhile. In a planned chunk of 16,384 rows and more that now begins at 9 missing experts. Below, the second set of launches would cost more than the wait.
3. **Up to 64 missing experts: launch first, then read.** Choosing slots and handing the reads to the drive holds up the launch. With few reads the drive is done before the kernels, so
   it can start a little later. With more, the layer waits for the drive, and the reads go first as before.

The numbers 8, 64 and 16,384 are estimates and have to be measured: 8 experts take 7 ms to arrive.

Outputs do not change: which path a layer takes has always depended on what is in memory, and both give the same bits
(`test_a_planned_prompt_reads_less_and_computes_the_same`, now also with the split).

## Rule, written before any run

- Step 1 stays if `host_routes.py` shows it faster at every size and the counts are the same.
- All steps are measured in the engine against `exp/2026-12-28-even-misses`, two boots with and two without, alternating. They stay if prompts of some length start
  sooner in both boots with them, nothing else is slower beyond the spread of the boots without, and all answers at temperature 0 are the same. There is no smallest gain.

## Runs

`node.sh` does all of it on one dgx node with 64 KiB pages (`tp1.json`: image r10 with each version's `spark_ds41` mounted, the same number of slots for all): the tests, then boots in the order

`base-1 even-1 gaps-1 gaps-2 even-2 base-2`, and last three short ones with marks: `marks-flat marks-base marks-gaps`.

| Version | What it is |
|---|---|
| base | 2c5b6873489 |
| even | and `exp/2026-12-28-even-misses` |
| gaps | and this change |
| flat | base without the 96-row prompt kernels (`no-tall.patch`, reversed), only with marks |

`flat` against `base` shows where the time went that the 96-row kernels saved: on sp3 a 349K prompt gained half of what the kernels alone promised, and the guess is that the GPU waits for the drive instead.

Each boot answers ten prompts of 2K to 380K tokens, three of 40K and four of 10K at once, and decodes prose and code with one and four requests, about 13 minutes. Even is compared with base, gaps with even.
Numbers of a boot with marks are not used as timings.

```bash
D=experiments/2026-12-28-prompt-gaps
$D/compare.py ~/prompt-gaps/runs base-1,base-2 even-1,even-2
$D/compare.py ~/prompt-gaps/runs even-1,even-2 gaps-1,gaps-2
```

How to start `node.sh` is in its first lines.
