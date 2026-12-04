# The decode step's cost follows token diversity: one kernel, 18 to 101 ms a step (spark-eb1a, 2026-12-02)

**Question.** What does a multi-stream decode step cost, and why does a site's traffic read
100-135 ms a step at 6-9 streams where the engine grid and the bench's points read half of that
for the same shapes?

**Answer.** At sixteen streams and the same 96 scheduled tokens the step costs 47 ms while every
stream writes the same token of the same text, 81 ms once the streams write that text at
different positions, and 131 ms with sixteen different prompts. The whole difference is one
kernel, the target's MoE grouped GEMM (`moe_grouped_fp8_fp4_gemm_kernel`, 86 launches a step):
18.4, 45.4 and 101.1 ms a step, at a launch count that does not move (about 1,515 a step); over
those three steps the collectives move 3.05 ms (10.92 to 13.96 ms a step), every other family
at most 2.30 ms (the dense GEMM, 5.53 to 7.83), and the GPU is idle for none of the step. The
cost follows how many different tokens the step carries, not how many tokens there are, how many
streams, or how long the contexts are. A load whose streams all write one prompt never enters
the expensive regime, and an instrument built on one prompt repeated on N streams, or on fixed
shapes without text, cannot show it.

This is a report on three recorded runs, not a new measurement: the step scan and the attribution
of 2026-11-30 and the torch profile of 2026-12-01, all on the spark-eb1a site's arm of
candidate-77's stack (image `spark-ds41f:1129`, 16 sequences, draft depth 5), each with its own
README beside this one on fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`. What it adds is
the reading together, the reason the bench's points and the engine grid do not show the cost, a
procedure for measuring it elsewhere, and `scripts/step_cost.py`, which regenerates every table
below from the archived summaries without the traces.

> **In this request, and on the fork.** This request carries the report, `scripts/step_cost.py`,
> `scripts/kernel-families.json`, `tests/test_step_cost.py` and the six archived summaries its
> tables regenerate from, under `experiments/2026-12-01-profile/receipts/analysis/`. The three
> records it reads, the profile's other receipts and the window's own analyser are on fork
> `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`; the references below say which is where.

## 1. The measurements

### 1.1 The step against distinct prompts and context (`../2026-11-30-step-scaling/README.md`, fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`)

Sixteen streams, a closed loop at temperature 0 with 256 output tokens a request; `k` is the
number of distinct prompts in flight (the first `k` of the default 256, dealt round robin).
Step ms is 1000 / engine steps per second over a 180 s window, with Sonar's interval over its ten
sub-windows. One boot, one run a point.

| Run | `k` | Context per stream | Step ms | Output tok/s | Tokens per stream per step |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a-k1` | 1 | 0 | 69.7 ±14.0 % | 549 | 2.40 |
| `a-k2` | 2 | 0 | 115.0 ±1.2 % | 299 | 2.15 |
| `a-k4` | 4 | 0 | 127.5 ±0.3 % | 290 | 2.31 |
| `a-k8` | 8 | 0 | 130.1 ±0.3 % | 283 | 2.30 |
| `a-k16` | 16 | 0 | 132.7 ±0.5 % | 270 | 2.24 |
| `a-k32` | 32 | 0 | 131.8 ±1.2 % | 275 | 2.27 |
| `a-k256` | 256 | 0 | 128.4 ±1.8 % | 276 | 2.22 |
| `c-c16` (the release suite's `c16` step, the default set) | 256 | 0 | 128.5 ±1.2 % | 276 | 2.22 |
| `b-ctx0` | 8 | 0 | 88.9 ±0.3 % | 210 | 2.33 |
| `b-ctx32768` | 8 | 32,768 | 102.4 ±1.2 % | 182 | 2.33 |
| `b-ctx131072` | 8 | 131,072 | 100.8 ±1.5 % | 184 | 2.32 |

Of the 63 ms between one prompt and many, 45 ms is there at two prompts and all of it at four;
from 4 to 256 the step is flat (128-133 ms, the runs' intervals). Acceptance does not explain it:
tokens per stream per step are 2.15-2.40 in every run. Context adds a smaller, flat 12-14 ms at
8 streams from 32K on, the same at 131K. `a-k1`'s interval is wide because its 16 streams write
the same text at drifting offsets after their first requests restart at different steps; its
first sub-window (758 tok/s, 47 ms) is the lockstep part.

### 1.2 Target model or drafter (`../2026-11-30-step-attribution/README.md`, fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`)

With speculative decoding removed the step is 29.2 ms at one prompt and 70.5 ms at sixteen: 41 ms
of the 63 are the target model's own response to distinct prompts, and the speculative path adds
22 ms more of prompt sensitivity on top of its own cost (40 ms a step at one prompt, 62 at
sixteen). A draft depth of 1 did not boot (the frozen TileLang registry had no depth-1 confidence
kernel); latent sparse attention on moved nothing at 131K (88.5 and 101.0 ms against 88.9 and
100.8).

### 1.3 Which kernel (`../2026-12-01-profile/README.md`, fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`)

Rank 0's torch profiler trace of a 20 s window per load (`--profiler-config` on the dev arm,
`with_stack` off), read over the steady decode steps alone (`--decode-only --min-requests 16`).
Owned ms: each instant to the running kernel that started first, so the families add up to the
busy time.

| Load (16 streams, 96 tokens a step) | Steps read | Step ms | MoE grouped GEMM | Other families | Launches a step |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `c16-k1`, lockstep phase (every stream on the same token) | 201 | 47.27 | **18.43** | collectives 10.92, dense GEMM 6.39, mhc 2.41, L2 prefetch 3.64, the rest under 2.7 | 1,517 |
| `c16-k1`, drift phase (same text, different positions) | 296 | 81.41 | **45.38** | 13.96, 7.83, 3.64, 4.17, the rest under 2.8 | 1,512 |
| `c16-k16` (sixteen prompts) | 79 | 130.52 | **101.10** | 12.24, 5.53, 2.67, 4.17, the rest under 2.7 | 1,517 |

Steps of intermediate length (188 of 63.12 ms) read 30.99 ms. The 45.59 ms is read between each
load's sixteen-stream decode steps as a whole (the A and B of the first table in section 2), not
between two rows of the table above: those `c16-k1` rows come from the trace that holds the
lockstep phase, while the first table's `c16-k1` (165 steps, 84.93 ms) is another window of the
same load, one that fell in its drift phase. From it to `c16-k16` (79 steps, 130.52 ms) the step
grows by 45.59 ms and the grouped GEMM by 46.41 ms (0.64 to 1.18 ms a launch at 85.9 to 86.0
launches a step); no other kernel moves by more than 0.35 ms, the idle moves by 0.09 ms, and
`Σ kernel Δ + idle Δ = window Δ` to the millisecond. The same kernel carries the target's 41 ms
of section 1.2: at sixteen prompts against one, without a drafter, the grouped GEMM answers 16
rows instead of 16 identical ones [INFERENCE: the launch counts say the grouped GEMM is the
target's; no drafter-less trace was taken].

The context pair says what the 13 ms of section 1.1 is not: the steady 8-stream decode step costs
87.90 ms at no context and 88.48 ms at 32K per stream (attention +0.28, collectives +0.88,
grouped GEMM -1.43), so the decode step does not carry it; the restart prefill over the cached
document does: a mixed step (a restart's prefill beside the decode, one per restart) spans 94-241
ms at 32K against 85-118 ms at no context, the GPU busy on average for 172 of the 176 ms it takes
at 32K and for 98.5 of 99.2 ms at no context (`kinds-c8-ctx32K.json` and `kinds-c8-ctx0.json`
under `experiments/2026-12-01-profile/receipts/analysis/` on fork
`aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`; the 32K figures leave out one restart that
stalled for 2,367 ms with 155 ms of kernels).

## 2. The tables, regenerated from the archived summaries

The traces stay on the site's head (`~/traces-1201-step-attr/`, 24 files with sha256 in
`experiments/2026-12-01-profile/receipts/copy-traces.txt`, fork `aotsukiqx/upstream-pkg-tilelang`
@ `b9f0aa349`); what the repository keeps is what `scripts/step_cost.py --json` wrote from each.
This request carries the six summaries the commands below and section 1.3 read, under
`experiments/2026-12-01-profile/receipts/analysis/`; the directory's other receipts are on that
fork branch. The script reads a trace or such a summary and prints the same tables either way
(`tests/test_step_cost.py` pins the four printed tables to their summaries, byte for byte, and
the trace mode on the two traces this repository keeps; the archived text of every receipt and
the window analyser's own summaries are pinned by the fork branch's copy of the test). From the
repository root:

```sh
A=experiments/2026-12-01-profile/receipts/analysis
python3 scripts/step_cost.py --summary $A/diff-c16-k1-vs-k16-steady16.json --markdown --top 10
python3 scripts/step_cost.py --summary $A/c16-k1-lockstep-A-by-span.json --markdown
python3 scripts/step_cost.py --summary $A/diff-c16-k16-vs-k1lockstepA-steady16.json --markdown --top 5
python3 scripts/step_cost.py --summary $A/diff-c8-ctx0-vs-ctx32K-steady8.json --markdown --top 5
```

The first two, as printed (2026-12-02):

```markdown
A = c16-k1 (165 steps, 84.932 ms a step), B = c16-k16 (79 steps, 130.522 ms a step). Owned ms per step: each instant to the running kernel that started first, so the families add up to the busy time. A sum and B sum are the row sums.

| Δ ms/step | c16-k1 owned | c16-k16 owned | Δ launches | c16-k1 sum | c16-k16 sum | family |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +46.407 | 54.689 | 101.096 | +0.1 | 55.362 | 101.467 | MoE grouped GEMM |
| -0.512 | 6.040 | 5.528 | +0.5 | 11.855 | 11.407 | dense GEMM |
| -0.248 | 2.921 | 2.673 | +0.3 | 9.204 | 11.153 | mhc |
| -0.235 | 0.639 | 0.404 | +0.1 | 1.561 | 1.216 | MoE activation/other |
| +0.129 | 4.045 | 4.174 | +0.2 | 11.462 | 11.474 | L2 prefetch |
| +0.059 | 0.197 | 0.256 | +0.1 | 0.629 | 0.750 | MoE dispatch/combine |
| -0.041 | 12.282 | 12.241 | +2.1 | 13.698 | 13.658 | collectives |
| -0.035 | 0.368 | 0.333 | +0.1 | 0.368 | 0.333 | speculative verification |
| -0.016 | 0.258 | 0.242 | +0.0 | 0.267 | 0.251 | drafter (dspark) |
| -0.005 | 0.005 | 0.000 | +0.0 | 0.623 | 0.621 | MoE routing |
| | | | | | | all other 13 families: each within 0.005 (engram +0.002, attention -0.005) |
| window +45.590 | 84.932 | 130.522 | +4.2 launches | | | idle -0.074 / +0.018 |

Σ kernel Δ +45.50 + idle Δ +0.09 = +45.59 against the window Δ +45.59 ms per step.
```

```markdown
| steps | own length ms | MoE grouped GEMM | collectives | dense GEMM | L2 prefetch | mhc | vocabulary head | attention | MoE activation/other | speculative verification | launches |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 201 (< 55 ms) | 47.27 | 18.43 | 10.92 | 6.39 | 3.64 | 2.41 | 2.64 | 1.12 | 0.51 | 0.28 | 1,517 |
| 188 (< 70 ms) | 63.12 | 30.99 | 12.35 | 6.81 | 3.99 | 3.07 | 2.71 | 1.19 | 0.64 | 0.38 | 1,516 |
| 296 (>= 70 ms) | 81.41 | 45.38 | 13.96 | 7.83 | 4.17 | 3.64 | 2.74 | 1.42 | 0.62 | 0.48 | 1,512 |
| Δ >= 70 ms − < 55 ms | +34.14 | +26.95 | +3.05 | +1.44 | +0.53 | +1.24 | +0.10 | +0.30 | +0.11 | +0.20 | |

Σ kernel Δ +34.139 against the span Δ +34.143 ms per step.
```

The extremes of the range, sixteen prompts against the lockstep steps of the one-prompt load:

```markdown
A = c16-k16 (79 steps, 130.522 ms a step), B = c16-k1-lockstep-A (685 steps, 66.276 ms a step). Owned ms per step: each instant to the running kernel that started first, so the families add up to the busy time. A sum and B sum are the row sums.

| Δ ms/step | c16-k16 owned | c16-k1-lockstep-A owned | Δ launches | c16-k16 sum | c16-k1-lockstep-A sum | family |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| -67.572 | 101.096 | 33.524 | -0.1 | 101.467 | 34.170 | MoE grouped GEMM |
| +1.599 | 5.528 | 7.127 | -0.1 | 11.407 | 12.942 | dense GEMM |
| +0.736 | 0.530 | 1.266 | -0.1 | 3.605 | 4.861 | attention |
| +0.450 | 2.673 | 3.123 | -0.1 | 11.153 | 9.946 | mhc |
| +0.384 | 12.241 | 12.625 | -7.0 | 13.658 | 14.045 | collectives |
| | | | | | | all other 18 families: each within 0.210 (MoE activation/other +0.187, L2 prefetch -0.210) |
| window -64.246 | 130.522 | 66.276 | -2.4 launches | | | idle +0.018 / +0.114 |

Σ kernel Δ -64.34 + idle Δ +0.10 = -64.25 against the window Δ -64.25 ms per step.
```

The context pair, at eight streams (no context against 32K per stream):

```markdown
A = c8-ctx0 (142 steps, 87.895 ms a step), B = c8-ctx32K (75 steps, 88.484 ms a step). Owned ms per step: each instant to the running kernel that started first, so the families add up to the busy time. A sum and B sum are the row sums.

| Δ ms/step | c8-ctx0 owned | c8-ctx32K owned | Δ launches | c8-ctx0 sum | c8-ctx32K sum | family |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| -1.428 | 65.935 | 64.506 | -1.3 | 66.175 | 64.752 | MoE grouped GEMM |
| +0.882 | 7.953 | 8.835 | -2.3 | 9.084 | 9.863 | collectives |
| +0.387 | 5.465 | 5.852 | -5.7 | 10.093 | 10.067 | dense GEMM |
| +0.304 | 3.816 | 4.120 | -1.9 | 9.836 | 10.115 | L2 prefetch |
| +0.281 | 0.423 | 0.705 | -1.9 | 3.094 | 4.256 | attention |
| | | | | | | all other 18 families: each within 0.160 (indexer top-k +0.095, vocabulary head -0.160) |
| window +0.589 | 87.895 | 88.484 | -24.5 launches | | | idle -0.145 / -0.015 |

Σ kernel Δ +0.46 + idle Δ +0.13 = +0.59 against the window Δ +0.59 ms per step.
```

(The lockstep trace's 685 steps average both phases; its first bucket, 201 steps at 47.27 ms, is
the lockstep row of the table before.) The profile's README lists the same rows in another order
and merges two families into `drafter + verification` (0.50 / 0.64 / 0.78 here: 0.28 + 0.22,
0.38 + 0.26, 0.48 + 0.30); every number is one of these tables.
The text tables the window printed are regenerated the same way without `--markdown`; the flags
that printed each receipt (`--top 25` for the differences, `--count 8` for the single-trace
tables) are in the fork branch's copy of `tests/test_step_cost.py`.

## 3. Why the bench's points and the engine grid do not show it

The repository's own instruments, in its own words:

- **The bench's decode points** (`c1`..`c32` of the measurement matrix): "Each is one prompt
  repeated on N streams" (`docs/lab.md`, "What the rules guard against";
  `scripts/release_table.py`, section 6; `docs/benchmarks.md`). Sixteen copies of one prompt are
  the `k = 1` load of section 1.1: lockstep for the first request (47 ms a step, 18 ms of grouped
  GEMM), then drift as the streams restart at different steps (63-85 ms, 31-51 ms of grouped
  GEMM). The point's `step_ms` averages the two. The `portable` group is the exception ("a
  distinct prompt per stream", `README.md`).
- **The engine grid** of the release suite: "step time at fixed shapes with no generated text,
  draft acceptance or scheduling in it" (`docs/release-benchmark.md`), the text-independent
  verdict on the engine's speed. Without text every row of a shape is the same kind of row, so
  the grouped GEMM runs in its cheapest regime at every shape; a change to how it reads many
  experts' weights cannot move the grid.
- **The release suite's closed loops** (`c16`, `c8`: "model behaviour on 256 prompts at 16
  streams") and the distinct-prompt rows of the release table do run in the expensive regime, so
  the cost is in their tok/s; as one number a step it does not say that three quarters of a
  131 ms step is one kernel answering sixteen different tokens.

A shape-keyed model of the step (`about 25 + 10.5 x streams ms`, the site's fit of its
production logs) is therefore wrong for traffic in which every stream is a different
conversation: at sixteen such streams the step is 131 ms, of which 101 is the grouped GEMM, and
the site's production read 102-135 ms at 6-9 streams with prompts of p50 98K tokens. Any lever on
the grouped GEMM's expert-weight path (its tiles, its weight prefetch, the routing that feeds it)
has to be judged on distinct prompts at the site's stream count, with the profile beside the
tok/s, because the engine grid and the bench's points will read it as nothing.

## 4. How to measure it on another site

One dev arm, one boot, about 45 minutes with the restore; nothing here is specific to
spark-eb1a beyond the arm.

1. **The load, with a controlled number of distinct prompts.** The pinned Sonar's closed loop at
   temperature 0, 256 output tokens, a fresh cache salt per request and thinking off:
   `sonar run --mode closed --concurrency 16 --prompts kN.jsonl --warmup 30 --duration 180
   --extra-body '{"chat_template_kwargs": {"thinking": false}}'`, where `kN.jsonl` is the first
   `N` prompts of the default 256 (`experiments/2026-11-30-step-scaling/receipts/runs/k*.jsonl`
   are the files of the scan, fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`; the loop
   deals them round robin, so at most `N` texts are in flight). `N` in {1, 2, 4, 16} finds the
   knee (two prompts already carry 45 of the 63 ms here); `N = 256` is the release suite's own
   `c16`. Read `step_ms` (1000 / engine steps per second over the window). Run each at the stream
   count the site serves.
2. **The two kinds of step inside `N = 1`.** A one-prompt run is lockstep only while every
   stream is on its first request; ask for 1,024 output tokens a request so that the first
   requests last about 430 steps and the profiler's window falls inside them, and split the
   trace's steps by their own length afterwards (step 4, `--buckets`).
3. **The profile.** A dev arm with the torch profiler configured and nothing else changed:
   `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/cache/profiles/step-attr",
   "torch_profiler_with_stack":false,"ignore_frontend":true,"torch_profiler_record_shapes":true,
   `torch_profiler_use_gzip":true}'` (`experiments/2026-12-01-profile-prep/tp4-switched-dev-profile.json`,
   fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`, is the arm; `with_stack` stays off: on
   it took the site's memory guard down once). The same
   Sonar call with `--duration 20`; post `/start_profile` once generation tokens grow and prompt
   tokens stand still and the warm-up is over, `/stop_profile` when the client returns; read rank
   0's `rank0.<id>.pt.trace.json.gz`. Twenty seconds is 80-290 steps at 4-14 steps a second, which
   each family's mean needs; the control (the same call, unprofiled, 180 s) must reproduce the
   recorded step of its load before any Δ is read.
4. **The reading.** `scripts/step_cost.py`, first `--inspect` on the trace (the step source and
   the kernel names that fall in `other`; extend `scripts/kernel-families.json` for new names,
   never the script), then:

   ```sh
   T=<the trace directory>; S="python3 scripts/step_cost.py"
   $S --trace $T/k1.json.gz $T/k16.json.gz --label k1=k16 --decode-only --min-requests 16 --top 25 --markdown
   $S --trace $T/k1-lockstep.json.gz --buckets 55,70 --min-requests 16 --markdown
   $S --trace $T/k8-ctx.json.gz --streams 8 --markdown
   ```

   `--min-requests` is the load's stream count, so the run's ramp-down stays out of the steady
   step. Add `--grids` on a trace: the grouped GEMM's two launches a layer (the gate/up projection
   at 9 column blocks of tiles, the down projection at 40) share one kernel name, and only the
   grid tells them apart. Read the family table, the kernel table behind it, and the check line:
   the kernel deltas and the idle delta are the window delta (within 0.01 ms) or a step selection
   is wrong. The three facts that make the reading are a family that carries the Δ alone, launch
   counts that do not move between the two loads, and an idle near zero; with `--json` the summary
   is kept, and the tables regenerate from it without the trace.
5. **What to expect.** The grouped GEMM at 86 launches a step whatever the load; its owned ms a
   step rising with `N` and flat from the knee; the collectives, the dense GEMMs, the mhc, the
   attention and the drafter within a few ms over the whole range; the GPU idle under 0.5 %.

## 5. What this does not say

- Why the grouped GEMM's time follows token diversity. The measurement is a kernel's duration at
  a fixed launch count; that it is the number of expert groups with at least one token a layer
  (the weights read per group) is the reading consistent with 18 -> 31 -> 45 -> 101 ms, not a
  measurement of the kernel's internals.
- What the 101 ms is, split between the target's rows and the drafter's verification rows: a
  drafter-less profile at `k = 16` would split it.
- One profiled window a load (20 s, 79-685 steady steps), rank 0 only; ranks 1-3's traces are on
  the head, unread. The lockstep phase is 201 steps of one trace.
- The scan is one boot and one run a point; the flat part's spread (128-133 ms) is the run-to-run
  noise to expect. Context was measured at 8 streams and one prompt set, to 131K.
- Numbers are for this site's arm (TP4 over a switch, node-local weights, 16 sequences with
  graphs to 96 rows, draft depth 5). Another topology or draft depth has its own kernel mix; the
  procedure, not the numbers, is what transfers.

## 6. Files

| Path | What |
| --- | --- |
| `scripts/step_cost.py` | the analyser: a rank's trace, or the summary of one, to the per-family per-step tables (one load, two loads, steps by length, steps by kind) |
| `scripts/kernel-families.json` | kernel names to families, for the analyser (data) |
| `tests/test_step_cost.py` | the printed tables regenerate from their summaries byte for byte; the README's numbers; the trace mode on the repository's two traces |
| `experiments/2026-12-01-profile/receipts/analysis/` | the six archived summaries the tables and section 1.3 regenerate from (in this request) |
| `../2026-11-30-step-scaling/` | the scan: `README.md`, every run under `receipts/runs/`, the prompt files (fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`) |
| `../2026-11-30-step-attribution/` | the arms without a drafter, at depth 1, with latent sparse attention (the same fork branch) |
| `../2026-12-01-profile-prep/` | the profiled arm, the round driver, the window's own analyser and runbook (the same fork branch) |
| `../2026-12-01-profile/` | the profile: `README.md`, every run and receipt (the same fork branch); of its summaries under `receipts/analysis/`, the six above are here and the rest there |

The records were taken on the fork `aotsukiqx/spark-ds41f` (branch `site/on-main`), whose site
arm (`experiments/2026-11-29-site-on-main/` there) the arms of the three experiments extend; the
arms are kept as they ran, so they resolve on that fork and not on this repository's recipe.
