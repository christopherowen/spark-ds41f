# One Spark: the GPU's gaps between a prompt layer's routes and its experts

- **Date:** 2026-12-28
- **Status:** kept. With even misses in, prompts of 48K tokens and more start another 0.6 to 0.8% sooner; all answers are the same.
- **Base commit:** `exp/2026-12-28-even-misses-r13`, which is f952a8872d0 of `exp/2026-12-28-one-spark-gains-no-memory` (candidate-91 r13 with that day's decode changes and the 96-row
  prompt kernels) with a long prompt's missing experts spread over the layers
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

`node.sh` does all of it on one dgx node with 64 KiB pages (`tp1.json`: image r12 with each version's `spark_ds41` mounted, 5,640 slots for all): the tests, then boots in the order

`base-1 even-1 gaps-1 gaps-2 even-2 base-2`, and last three short ones with marks: `marks-flat marks-base marks-gaps`.

| Version | What it is |
|---|---|
| base | f952a8872d0 |
| even | and `exp/2026-12-28-even-misses-r13` |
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

## Result

dgx4, 2026-12-28 22:14 to 2026-12-29 00:01 UTC. Unit tests: 189 passed, 3 skipped; even misses alone 45 passed, 1 skipped (`runs/unit-*.txt`). Three tests of `test_prompt_memory.py` fail with
64 KiB pages with and without the change. `runs/host-routes.txt`: counting the routes of 32,768 rows takes 0.27 ms a layer instead of 3.23, the comparison of rows 0.21 instead of 0.70.

First token, seconds, every boot of each:

| Prompt tokens | base | even | gaps | gaps against even | against base |
|---:|---:|---:|---:|---:|---:|
| 1,849 to 29,833 | 10.5 to 15.9 | the same | the same | -0.4 to +0.2% | |
| 48,105 | 22.47, 22.50, 22.50 | 22.51, 22.44 | 22.34, 22.32 | -0.6% | -0.7% |
| 100,360 | 37.77, 37.64, 37.78 | 35.54, 35.59 | 35.31, 35.30 | -0.7% | -6.4% |
| 108,287 | 38.83, 38.82, 38.88 | 37.10, 37.05 | 36.83, 36.76 | -0.8% | -5.3% |
| 349,550 | 106.10, 105.71, 106.30 | 97.27, 97.43 | 96.72, 96.35 | -0.8% | -9.0% |

- **Decode with four code requests was lower in both boots with the change. That was chance, see the repeats below.** 32.5 and 32.1 tok/s, against 32.8, 32.7 and 32.8 (base) and 33.2 and 32.8 (even): -1.3% against base,
  -2.0% against even.

  | | base-1 | base-2 | base-3 | even-1 | even-2 | gaps-1 | gaps-2 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | tok/s | 32.77 | 32.70 | 32.81 | 33.19 | 32.80 | 32.51 | 32.13 |
  | drafted | 644 | 682 | 641 | 609 | 654 | 651 | 618 |
  | accepted | 612 | 636 | 619 | 596 | 619 | 617 | 586 |
  | GB read after the first token | 348 | 355 | 350 | 345 | 350 | 356 | 353 |

  gaps-2 had the fewest drafts accepted, gaps-1 read the most. A GB read took the same time in all, so a step did not get slower, and no line of the change runs in a decode step: with the pool's fast route
  they leave the function before it. Open is whether the prompts before it leave the pool in another state or the boots just differ. The size of the draft budget, which settles in one of two states from
  boot to boot (about 1,555 or 1,700 drafted tokens in the eight requests one at a time), does not explain it: base has both and decodes equally fast. The group has to be repeated within a boot of each.
- **Four prompts of 10K at once** changed from boot to boot, with and without the change: the last first token came after 36.2 s in five boots, 51.7 s in gaps-1 and 65.1 s in base-3. The first tokens and the
  reads (388, 575 and 734 GB) say that the scheduler took them as 3 and 1, as 2, 1 and 1, and one by one. Base-3 was disturbed then (below), so its 65.1 s may have to do with that. Beside running answers a
  chunk is limited to 8,192 tokens (`prefill_layer_segments.max_tokens`), and on one Spark a pass over 2K tokens takes 10.5 s, over 30K tokens 15.7. That grouping is a lever of its own.
- **Few rows:** the new count and comparison together take the CPU no longer than the old ones from 9 rows on (`runs/host-routes-few-rows.txt`).
- **Disturbed:** base-1 shared the node with a `du` of somebody else's for part of its time. Its first tokens are those of base-2; its decode in the first ten minutes was 2 to 6% slower. So base-3 was run.
  Beside base-3 a container ran for the first 22 s of its start. From 23:55:20 to 23:56:52 UTC a file search ran over the whole drive: into that fall the end of the three prompts of 40K, the four of 10K, the
  first prose and code request and most of the second prose request. A search of some seconds ran a minute or two earlier, exact time unknown: it can have touched the last seconds of the 350K prompt or the
  three of 40K. Those groups of base-3 do not count. The gains stand without them: base-1 and base-2 alone give the same (-8.8% instead of -9.0% at 350K tokens). The prompts of 2K to 108K tokens and the
  groups with four requests ran undisturbed.

## Where a chunk's time goes

GPU time of a chunk of 32,768 tokens, seconds, one boot with marks each, two prompts:

| | first chunk | steady chunks |
|---|---:|---:|
| flat: without the 96-row kernels | 10.58, 10.17 | 9.07, 8.91, 9.22, 8.98 |
| base | 10.57, 10.07 | 8.72, 8.57, 8.80, 8.62 |
| gaps: even misses and this change | 10.50, 10.05 | 7.73, 7.72, 7.73, 7.65 |

- **What the 96-row kernels save turns into waiting where the drive is the limit.** In the first chunk the expert kernels took 0.68 s less and the waits 0.66 s more. In a steady chunk 0.59 s less
  and 0.24 s more.
- **What is left in a steady chunk with both changes** (four chunks, 7.65 to 7.73 s, 53 GB):

  | | Seconds |
  |---|---:|
  | Attention and all else outside the expert layers, the drive delivers 4 GB of about 43 possible | 3.43 to 3.51 |
  | Kernels of the experts in memory | 2.50 to 2.57 |
  | Kernels of the experts read | 0.50 to 0.55 |
  | GPU idle: next wave's experts not there | 0.58 to 0.64 |
  | GPU idle: second halves not there | 0.34 to 0.43 |
  | GPU idle: from a layer's routes to its first kernel, 8 to 9 ms a layer | 0.16 to 0.18 |

  Outside attention the drive runs at about 11.4 GB/s, nine tenths of what it can. Of the 8 to 9 ms the CPU's marks explain 3; the rest is not known. Between two chunks nothing is lost.
- **In the first chunk** the GPU waits 3.6 to 4.0 s of 10.0 to 10.5, and in a prompt of one chunk more: every layer reads 200 to 340 experts and the drive has nothing to do during attention. Read ahead
  are 14 experts a layer, in a prompt of one chunk none. `2026-12-29-late-copies` looks for the reason.
- **Bound for a whole prompt:** 100,360 tokens read 304 GB, 24 s of the drive, and take 35.3 s. The three full chunks have about 10 s of attention with the drive nearly idle. So the largest thing left is reading
  during attention.

## Decode with four code requests, repeated: no difference

The two boots above had one sample each of the four code requests, at the end of 13 minutes of other work. On 2026-12-29 (dgx4, 01:38 to 02:15 UTC) each version answered them six to eight times in one boot, two boots each, in the order
even, gaps, gaps, even (`runs/even-code-1`, `gaps-code-1`, `gaps-code-2`, `even-code-2`). The answers are the same in all 30 runs. The first run after a start is left out: it fills the slots, 29.4 to 30.0 tok/s
in all four. Means of the next five, which all boots have:

| | even-code-1 | even-code-2 | gaps-code-1 | gaps-code-2 |
|---|---:|---:|---:|---:|
| tok/s | 37.77 | 37.42 | 37.70 | 37.52 |
| lowest and highest run | 36.66 to 39.03 | 36.09 to 38.92 | 36.28 to 38.60 | 36.15 to 38.48 |
| steps | 115.2 | 114.2 | 114.0 | 116.2 |
| rows a step | 8.02 | 8.09 | 8.15 | 8.00 |
| accepted drafts | 616 | 608 | 619 | 612 |
| GB a step | 2.51 | 2.56 | 2.55 | 2.51 |

37.59 tok/s with even misses, 37.61 with prompt gaps. The 1 to 2% were less than what one run differs from the next in the same boot: the engine decides by its own timing how many drafts to check, so the same answers take 102 to 126 steps.

**The change also cannot reach it.** A step of up to 24 rows (`prefill_protect_rows`) takes `_run_resident_first_decode_fast`, which returns before any changed line, and four code requests have 8 rows a step.
Steps of 25 rows and more take the prompt path, where step 1 acts.

## On the proven branch

`exp/2026-12-29-prompt-gaps-for-candidate-91`, d2bb55b3bb9: merged on candidate-91 r16 with the proven changes (33c4fb8b685). One conflict, in the head of a test.
`runs/unit-candidate.txt`: 160 passed, 1 skipped, 3 failed on dgx4 in the r12 image. The three were tests that still used slots in host memory, which that branch had removed; it had their repair a few commits later.
With that tip, `runs/unit-candidate-2.txt`: both files again, 29 passed. No line outside these two tests changed between the runs. No engine has run with this merge yet.

## Together with the prompt victims

`exp/2026-12-29-prompt-gaps-on-victims`: merged on `exp/2026-12-29-proven-next` (3854f40dc72, candidate-91 r17 with the proven changes). Merge this branch, not the two changes one by one.

**Why.** Git merges the two without a conflict, and the result fails in every prompt step. `exp/2026-12-29-prompt-victims-for-candidate-91` (2fe5b7949ad) counts the routes just before
`p.count_prompt_rows(...)` with `routes = np.bincount(valid_flat, minlength=self.num_experts)`. This change took `valid_flat` away and counts the routes earlier, so the line reads a variable that is not
there. Here it is deleted: `routes` holds the same counts.

**What should have caught it.** `test_a_planned_prompt_reads_less_and_computes_the_same` runs whole prompt chunks through `view.run`, but never calls `start_prompt`, as the model does before every prompt step:
`runs_prompt` stays off and the line is not reached. The tests of the prompt victims call `count_prompt_rows` themselves, with counts of their own, so none of them goes through `run` either.
`test_prompt_victims.py` was also missing in `config/release-tests.json`.

**Now two tests do.**

- `test_a_prompt_step_counts_its_routes_once_for_all_who_ask` runs prompts as the model does, with and without a plan, with and without rows that route nowhere. It compares what `run` hands to the choice of
  victims and to the next chunk with a count of its own, and the output bit for bit with a layer that holds all its experts.
- `tests/test_undefined_names.py` lists the names that functions of the serving package read and nobody defines. It needs neither a GPU nor the image and takes under a second, so it runs before every push
  with the rest of `tests/`, and it finds this kind of fault also in lines that no test runs.

**Run** on dgx1, 2026-12-29 02:50 to 02:53 UTC, image `spark-ds41f:exp-candidate-91-r12`, no engine (`runs/unit-on-victims.txt`):

| | This merge | Git's own merge |
|---|---|---|
| `test_prompt_victims.py` | 15 passed | 11 passed, 4 failed: the four cases of the new test |
| `tests/test_undefined_names.py` | passed | failed: `valid_flat in run` |

The longer list, every test of the experts' kernels, was stopped after 12 minutes to free the node. No test had failed until then, and it gives no result for this branch.

## Cluster shapes

- **Acts on:** step 1 on every shape whose experts go through slots, one and two Sparks, in every prompt step. Steps 2 and 3 only while a long prompt's plan runs (`prefill_next_use`) and a rank has 16,384 rows
  and more: one Spark today. Three and four Sparks hold all experts and never reach the code.
- **Measured on:** one Spark, 64 KiB pages.
- **To test on two Sparks:** step 1 acts there today, in prompt steps of any size. By the times of `runs/host-routes.txt` it saves up to 1.7 ms of CPU time a layer with 16,384 rows, about 35 ms in a chunk of
  20 layers that takes about 2.6 s, and less where a layer waits for the drive anyway. That is calculated, not measured. Steps 2 and 3 need the prompt plan of `2026-12-28-two-spark-prompt-plan` and a chunk of
  at least 16,384 rows, which is the full chunk there. With the plan all experts of the 20 layers should stay, so they would act in the first chunk only. Compare prompts of 16K, 64K and 128K tokens, two boots each.
