# One Spark: the GPU's gaps between a prompt layer's routes and its experts

- **Date:** 2026-12-28
- **Status:** written, not run yet
- **Base commit:** `exp/2026-12-28-even-misses` (candidate-91 r10 with the 96-row prompt kernels and a long prompt's missing experts spread over the layers), merged in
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

## Commands

```bash
D=experiments/2026-12-28-prompt-gaps
$D/unit.sh ~/gaps-runs/unit.txt
SCRIPT=/e/host_routes.py $D/unit.sh ~/gaps-runs/host-routes.txt 2048 8192 32768 61440
```

The arms are in `2026-12-28-prompt-stack` (branch `exp/2026-12-28-prompt-stack`).
