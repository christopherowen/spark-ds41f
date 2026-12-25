# candidate-90

**Status: measured on `tp1`, `tp2-switched`, `tp3-switched` and `tp4-switched`.** Base commit: `c815a3bfd1a` (`main`, candidate-89 plus documentation and doctor changes). Image: `spark-ds41f:exp-candidate-90-r10k` (identical serving runtime to `r10j`, `sha256:6182c1e8b5a5848e82bd64280f6a69aef571d3a77dcacdcb4451f6d33ae2ed8a`), twelve pure-TP shapes, each with a `-dev` twin.

## Changes since candidate-89

1. **1-bit W13 kernel.** The 2-stage kernel now runs only at one row. The 3-stage kernel runs from two rows up, where candidate-89 went back to the 2-stage one at 16.
2. **Prefill scheduling.** A step looks 64 waiting requests deep instead of 16. A chunk keeps every second pause when more than two step budgets of uncached prompt tokens wait behind it, and every fourth when more than four do.
3. **Engram row cache.** Each rank sizes it from free memory when its first table opens: 262,144 to 4,194,304 rows a table (0.13 to 2.13 GiB over both tables). `SPARK_DS41F_ENGRAM_CACHE_ROWS` sets a number instead.
4. **Kernel compile on a cold boot.** One process pool traces and compiles the missing kernels, with a process for each core but the RDMA proxy's (13 on a GB10) or as many as free memory holds. Before, the serving process traced every kernel for two compile processes (`MAX_JOBS=2`). The post-update kernel is written so that it compiles in 18 s instead of 117 s, and verification kernels are declared only for the dtypes the runner launches.
5. **vLLM `0059`.** `reasoning_content` is sent beside `reasoning`. A tool call cut off by `max_tokens` ends with `finish_reason: "length"` instead of an HTTP 500.
6. **64 concurrency from TP4 up.** `tp4-ring`, `tp4-switched`, `tp5-switched`, `tp6-switched`, `tp7-switched` and `tp8-switched` serve 64 sequences (`max_num_seqs: 64`, 384 uniform decode rows, step-16 capture ladder past 192) with their page-aligned `long_prefill_token_threshold` preserved, a 4 MiB one-shot RoCE slot capacity (`DIRECT_ROCE_MAX_ROWS = 409`, three 128-row WO-B tiles at 384 rows, sliced Engram WKV all-gather above 327 rows on TP4), secondary CUDA graphs through 384 tokens, and a 128-deep waiting-queue scan (`2 * max_num_seqs`).
7. **Cached image chats (`r10h`).** Multimodal turns reuse saved prompt ends across image boundaries (`experiments/2026-12-24-image-prompt-end/`), cutting repeated image-turn first-token latency from `0.231 s` to `0.061 s` and follow-up turns from `0.248 s` to `0.115 s` with zero wrong, missed or cross-image answers across all 12 layouts.
8. **Scheduler-picked draft depth (`r10h`–`r10k`, vLLM `0060`).** `scheduler/draft_depth.py` switches a request to seven drafts once it accepts two full five-draft steps in a row in batches of up to two requests (`MAX_LONG_REQUESTS = 2`), and keeps five drafts everywhere else (`drafts: 7`, `usual_drafts: 5` across `tp1` through `tp8`; `experiments/2026-12-25-draft-depth/`). Keeping batches of three or more requests at five drafts avoids spilling 4-stream decode out of its 24-row tier, while `OnlineAcceptanceEstimator` fits its shared slope on the unselected trained five-token block (`slope_steps = 5`) and `RequestCalibration` masks unscheduled tail columns (`5..6`) on five-draft steps. `TP4+` keeps 64 seats and 384 uniform decode rows while lifting single-stream structured (`+8.8%`) and code (`+3.6%`) decode with prose level (`+0.3%`) and 4- to 64-stream concurrency matching or exceeding `r10g`.
9. **Remove mid-model draft cut (`r10h`).** Drops the unpromoted default-off `mid_cut` code, recipe key and test entries; `experiments/2026-12-23-single-stream-unlocks/` remains as the experimental record.
10. **Engram row-cache cap on `expert_offload` shapes (`r10h`).** `tp1` and `tp2-*` keep `262,144` rows per table (`0.13 GiB` total) rather than scaling up before host-offloaded experts open, preserving `2.00 GiB` of host headroom.
11. **Cache eviction on numerical fault (`r10h`).** When a request stops on a numerical fault (`SinkOutcome.CORRUPTED`), the scheduler evicts its GPU prefix-cache blocks across all KV cache groups, forgets any saved prompt ends sharing those blocks or tail page, and aborts/invalidates any in-flight or persisted NVMe conversation-store slabs for that request.
12. **End-to-end LoRA training test (`r10h`).** Adds `scripts/train_end_to_end.py` and `tests/test_train_end_to_end.py` to exercise `bin/spark train` end to end (teaching one sentence, serving the adapter beside the stock model, and checking replies with reasoning on and off).

All twelve leave the model's arithmetic unchanged. Five screened candidates were measured against `r10g`, recorded in their experiment folders, and left out of `r10h`: mHC prefill read-ahead (`experiments/2026-12-22-mhc-prefill-read-ahead/`), 6-bit output head screen (`experiments/2026-12-24-six-bit-head-screen/`), prefill device gather (`experiments/2026-12-22-prefill-device-gather/`), paired expert read (`experiments/2026-12-22-prefill-paired-expert-read/`), and the exponent-coded dense weights probe (`experiments/2026-12-22-exponent-coded-weights/`).

## Results

`tp4-switched` on sp1-4, against candidate-89 (`r9e`) on the same nodes the same day. The nodes run kernel 7.0.0-1027-nvidia with 4 KiB pages and driver 580.196.07, not the qualified 1019 kernel with 64 KiB pages.

- **Cold boot:** 351 s, where candidate-89 took 1,093.5 s on `tp4-ring`. A warm boot takes 107 s.
- **Mixed load:** 32 sessions run at 248 to 253 tok/s instead of 205, 64 at 361 to 364 instead of 318, and TTFT p95 falls by 36% and 23%.
- **Its price:** ITL p99 rises from about 340 to 610 ms at 32 sessions and from about 360 to 680 ms at 64. The `every-pause` arm shows that the wider pause spacing causes both the gain and the longer gaps.
- **One long prompt beside 16 streams:** unchanged.
- **Gates:** determinism, greedy, batch invariance and tools pass on both `r10e` (`max_num_seqs: 32`) and `r10g` (`max_num_seqs: 64`).
- **64-way concurrent decode (`r10g`, `tp4-switched-dev` on sp5-8):** 64 active running sequences (`waiting: 0`) sustain 743.6 and 852.9 tok/s end-to-end (860.6 and 980.9 tok/s sum-of-streams decode, TTFT p95 0.882 and 0.879 s) across two warm boots (`129.6 s` and `97.5 s`), with 12/12 exact `T=0` solo-vs-`C64` matches, 80/80 `C80` queue drain, 8.85–11.91 GiB lowest startup `MemAvailable` (all four ranks at 4,194,304 Engram cache rows), and 10.53–12.49 GiB `MemAvailable` under load.
- **`statement-redact` fails at a 16,384-token reply limit and passes at 65,536** (two runs and one run). It no longer returns an HTTP 500. It also passes at 16,384 when thinking is limited per turn, which is not a setting of this candidate.
- **Finding a button in a picture is a near-tie.** The same eight pictures score 5 to 8 of 8 when 2% of their colour values change by 1 in 255, so one run of eight does not separate two builds.

See "Not covered" for what was not run.

## Engram cache reserve

The cache is taken before the drafter, the KV cache, the workspace and the graphs, so its size must leave room for all of them. The startup guard stops an engine below 5 GiB. `MemAvailable` in GiB, sampled four times a second on cold boots of this candidate; "at opening" includes the memory the loader still holds back at that point and frees soon after:

| Shape, rank | At opening | Cache | KV cache | Lowest | Needed for the rest |
|---|---:|---:|---:|---:|---:|
| `tp3-switched`, 0 | 19.4 | 0.13 | 3.75 | 7.33 | 8.2 |
| `tp3-switched`, 1 | 19.9 | 0.27 | 3.75 | 8.42 | 7.5 |
| `tp3-switched`, 2 | 19.9 | 0.53 | 3.75 | 6.13 | 9.5 |
| `tp4-switched`, 0 | 40.2 | 0.13 | 16.50 | 11.46 | 12.1 |
| `tp4-switched`, 1 | 41.7 | 2.13 | 16.50 | 10.50 | 12.6 |
| `tp4-switched`, 2 | 41.0 | 0.13 | 16.50 | 12.33 | 12.0 |
| `tp4-switched`, 3 | 41.7 | 0.13 | 16.50 | 12.79 | 12.3 |

The TP4 openings are worked back from the first steady reading after the drafter had loaded (2.8 GiB).

The reserve is 18.5 GiB: 12.6 needed, 5 for the guard and about 1 to spare. TP4 then takes the largest cache with several GiB over. TP3 and smaller shapes keep 262,144 rows, the size every rank had before.

Two earlier settings are superseded:

- 14.5 GiB (`r10b`) let TP3 rank 2 take 1.07 GiB, and its lowest point was 5.54 GiB, half a GiB above the guard.
- 15 GiB (`r10c`, `r10d`) compared `MemAvailable` alone. On TP4 that read 27.3 to 33.7 GiB in the middle of the weight load, with 5.9 GiB held by the loader and more cached by the allocator, so three ranks of four took the smallest cache and one the largest.

## Cold boot

Empty JIT caches (`bin/spark cache clear --apply`) and no saved conversations; time to API ready.

| Build | Shape | Nodes | Ready, s | Kernels compiled | Workers a rank |
|---|---|---|---:|---:|---:|
| candidate-89 (`r9e`) | `tp4-ring` | dgx1-4 | 1,093.5 | | 2 |
| `r10b`: 8 workers, traced by the serving process | `tp3-switched` | sp5-7 | 753 | 676 in 589 s | 4 |
| `r10c`: traced in the pool | `tp3-switched` | sp5-7 | 618 | 676 in 381 to 462 s | 4 to 6 |
| `r10c` | `tp4-switched` | sp1-4 | stopped | see below | 13 |
| `r10d`: templates corrected at import | `tp4-switched` | sp1-4 | 351 | 674 in 201 to 204 s | 13 |
| `r10e`: Engram cache sized after a reclaim | `tp4-switched` | sp1-4 | 351 | 674 | 13 |

The first TP4 boot of `r10c` was stopped after seven minutes. On ranks 0 and 1 one kernel failed to compile, which sent the other 427 back to threads. Two of TileLang's CUDA templates were corrected in place while the first sparse MLA kernel was traced, and nvcc read one of them before and after the change. They are now corrected when the module is imported, before anything compiles.

On the `r10e` boot all four ranks took 4,194,304 rows a table, and the lowest `MemAvailable` was 9.15, 10.38, 10.12 and 10.99 GiB, against the 5 GiB guard.

### Compile workers

300 kernels of the TP3 set compiled by the pool into an empty cache on sp8, with no engine running. "Fast" is the 8 fast cores that are not the proxy's; "all" adds the 5 efficiency cores.

| Workers | Cores | Seconds | Memory, GiB |
|---:|---|---:|---:|
| 8 | fast | 88 | 6.1 |
| 13 | fast | 93 | 9.0 |
| 13 | all | 71 | 9.9 |

With the serving process still tracing (82 MoE kernels, before the pool traced), more workers did not help, because they waited for it:

| Workers | Cores | Node | Seconds | Memory, GiB |
|---:|---|---|---:|---:|
| 8 | fast | sp5 | 35.7 | 8.0 |
| 8 | fast | sp6 | 37.8 | 7.1 |
| 13 | all | sp5 | 37.1 | 11.4 |
| 13 | all | sp7 | 36.6 | 11.5 |
| 16 | all | sp6 | 38.1 | 14.5 |
| 16 | fast | sp7 | 43.7 | 13.6 |

All 676 kernels of the TP3 set took 209 s with 8 workers, and 673 of the cache keys equal those the serving process made. The other three are the post-update kernels, whose source changed.

## Protocol 5 lanes

`tp4-switched-dev` on sp1-4, with SparkModelBench at suite `fec85e33` and its client on sp1. Every run is a fresh boot with an empty conversation store (`cluster start --replace --empty-kv-cache --apply`), because the prompts repeat between runs:

```bash
python3 run.py --allow-dirty --base-url http://localhost:8000 --model deepseek-v4.1-flash --metadata META --out OUT --trial LABEL --lanes prefill_stall sessions pacing
```

`sessions` and `pacing`:

| | c89 | c89 repeat | c90 `r10d` cold | c90 `r10e` cold | c90 `r10e` warm | `every-pause` arm |
|---|---:|---:|---:|---:|---:|---:|
| 32 sessions, tok/s | 205.3 | 204.5 | 253.0 | 248.1 | 249.3 | 205.6 |
| TTFT p95, s | 53.2 | 53.5 | 33.8 | 34.8 | 33.9 | 53.6 |
| ITL p50, ms | 233 | 234 | 160 | 159 | 159 | 234 |
| ITL p99, ms | 340 | 336 | 601 | 615 | 609 | 327 |
| Longest gap, s | 0.42 | 0.42 | 0.65 | 0.66 | 0.63 | 0.40 |
| 64 sessions, tok/s | 318.7 | 317.4 | 364.3 | 363.8 | 361.4 | 318.1 |
| TTFT p95, s | 68.0 | 68.0 | 52.0 | 51.9 | 52.6 | 68.3 |
| ITL p50, ms | 231 | 195 | 145 | 146 | 146 | 156 |
| ITL p99, ms | 379 | 349 | 644 | 675 | 717 | 309 |
| Longest gap, s | 0.47 | 0.46 | 0.67 | 0.80 | 0.85 | 0.50 |
| Pacing, TTFT p95, s | 114.4 | 114.7 | 98.1 | 96.9 | 98.2 | 121.3 |
| ITL p50, ms | 266 | 264 | 146 | 147 | 145 | 255 |
| ITL p95, ms | 459 | 464 | 896 | 890 | 876 | 457 |
| ITL p99, ms | 673 | 636 | 948 | 929 | 926 | 654 |
| Longest gap, s | 0.69 | 0.72 | 1.02 | 1.01 | 1.03 | 0.71 |
| Wall, s | 260.3 | 261.0 | 238.3 | 237.5 | 237.7 | 263.2 |
| Goodput | 0 | 0 | 0 | 0 | 0 | 0 |

`every-pause/` is candidate-90 with candidate-89's rule that every configured pause is kept. It returns `sessions` to candidate-89's numbers, so the pause rule accounts for the gain and for the longer gaps. The deeper waiting scan adds nothing measurable to `sessions`. In `pacing` the arm's TTFT p95 is 6% above candidate-89's, from one run.

`prefill_stall` puts one long prompt beside 16 decoding streams. The lane writes the run's `--trial` label on every line of that prompt, so its length depends on the label. Only runs with the same label compare directly; the others compare by rate:

| Run | Label | Prompt tokens | TTFT, s (two repeats) | tok/s | Decode p99 gap, s |
|---|---|---:|---:|---:|---:|
| c89 | `c90-ab` | 185,723 | 22.73, 21.70 | 8,171, 8,560 | 0.406 |
| c89 repeat | `c90-ab` | 185,723 | 22.39, 21.74 | 8,297, 8,544 | 0.416 |
| **c90 `r10e`** | `c90-ab` | 185,723 | 22.40, 21.39 | 8,291, 8,682 | 0.409 |
| **c90 `r10e` repeat** | `c90-ab` | 185,723 | 22.47, 21.52 | 8,266, 8,632 | 0.418 |
| c90 `r10d` cold | `c90-r10d-cold` | 229,415 | 27.28, 26.28 | 8,411, 8,728 | 0.407 |
| c90 `r10e` cold | `c90-r10e-cold` | 229,415 | 27.01, 26.53 | 8,493, 8,648 | 0.372 |
| c90 `r10e` warm | `c90-r10e-b1` | 229,415 | 26.84, 26.39 | 8,548, 8,693 | 0.410 |
| `every-pause` arm | `c90-every-pause` | 218,492 | 26.33, 25.42 | 8,297, 8,595 | 0.411 |
| `w13-two-stage` arm | `c90-w13-two-stage` | 218,492 | 26.32, 25.43 | 8,301, 8,592 | 0.408 |
| c89 on kernels `r10e` compiled | `c89-newkernels` | 218,492 | 26.67, 25.85 | 8,191, 8,451 | 0.420 |

The longer labels first read as a 20% regression. The last two rows were run to find its cause, before the prompts were counted. `w13-two-stage/` restores candidate-89's kernel choice from 16 rows up and makes no difference here.

One more candidate-89 run is void: it was started without emptying the conversation store and answered from cached prompts.

## Live gates

`tp4-switched-dev`, `r10e` (`max_num_seqs: 32`, sp1-4), `r10g` (`max_num_seqs: 64`, sp5-8), `r10h` (`max_num_seqs: 64`, sp5-8) and `r10j` (`max_num_seqs: 64`, sp5-8):

| Gate | `r10e` (C32) | `r10g` (C64) | `r10h` (C64) | `r10j` (C64) |
|---|---|---|---|---|
| `scripts/sonar_determinism.py --tokens 192 --long-lines 700 --wide` | 0 differences | 0 differences | 0 differences | 0 differences (`7b4a6554` / `081f4dab`) |
| the same with `--no-logprobs` | 0 differences | 0 differences | 0 differences | 0 differences (`3a73fccb` / `12cfee9b`) |
| `scripts/batch_invariance_gate.py --repeats 3` | 0 mismatches | 0 mismatches (336 batch, 112 solo) | 0 mismatches (336 batch, 112 solo) | 0 mismatches (336 batch, 112 solo) |
| `scripts/tool_gate.py --models deepseek-v4.1-flash --temperatures 0.0,0.3` | 20 of 20 at both temperatures | 20 of 20 at both temperatures | 20 of 20 at both temperatures | 20 of 20 at both temperatures |
| `experiments/2026-12-24-saved-prompt-end/check.py` | — | — | 0 wrong across 24 lengths (to 32,858 tokens) | 0 wrong across 24 lengths (`0.039–0.048 s` repeat) |
| `experiments/2026-12-24-image-prompt-end/check.py` | — | — | 0 wrong, 0 missed, 0 `same_answer` across 12 layouts (`0.061 s` repeat, `0.115 s` next) | 0 wrong, 0 missed, 0 `same_answer` across 12 layouts (`0.062 s` repeat, `0.118 s` next) |
| 64 active running sequences (`/metrics` `num_requests_running`) | — | `peak_running=64` | 64/64 HTTP 200, `peak_running=64`, 619.2 tok/s e2e, `9.38–11.11 GiB` min `MemAvailable` | 64/64 HTTP 200, `peak_running=64`, 622.2 tok/s e2e, `9.00–10.80 GiB` min `MemAvailable` |
| `config/release-tests.json` + Linux host `unittest` | — | — | 249/249 gate files (`14,572` tests) + 163/163 host tests | 333 selected files (`0` problems), 293/293 draft/spec GPU tests + 1,340/1,340 Linux host unit tests (`0` failures) |

### 64-concurrency verification (`r10g`)

`tp4-switched-dev` (`max_num_seqs: 64`, `max_num_batched_tokens: 16768`, 44 uniform capture sizes `1..384` plus copy-draft capture to `408` = 159 FULL CUDA graphs in 12 s / 3.37–3.50 GiB) on sp5-8 across a warm boot and a repeat `--empty-kv-cache` boot:

| Check | Boot 1 (`129.6 s` ready) | Boot 2 (`97.5 s` ready) |
|---|---:|---:|
| Engram row cache per rank | 4,194,304 rows (2.13 GiB) on all 4 ranks | 4,194,304 rows (2.13 GiB) on all 4 ranks |
| Lowest startup `MemAvailable`, GiB (ranks 0..3) | 8.85, 11.64, 10.33, 10.02 | 9.21, 10.73, 9.73, 11.91 |
| Steady idle `MemAvailable`, GiB (ranks 0..3) | 10.87, 12.40, 11.77, 12.39 | 11.19, 12.90, 12.09, 12.72 |
| `T=0` solo vs `C64` mixed burst (12 stock targets + 52 stock/lite companions) | 12/12 exact, `peak_running=64`, 769.2 tok/s | 12/12 exact, `peak_running=64`, 754.1 tok/s |
| Sustained `C64` decode (64 × 256 tokens, uncached prompts) | 64/64 HTTP 200, `peak_running=64`, 743.6 e2e / 860.6 decode tok/s, TTFT p95 0.882 s | 64/64 HTTP 200, `peak_running=64`, 852.9 e2e / 980.9 decode tok/s, TTFT p95 0.879 s |
| Oversubscribed `C80` queue drain (80 × 64 tokens) | 80/80 HTTP 200, `peak_running=64`, `peak_waiting=16`, 655.3 tok/s | 80/80 HTTP 200, `peak_running=64`, `peak_waiting=16`, 666.9 tok/s |
| Lowest `MemAvailable` under `C64`/`C80` load, GiB (ranks 0..3) | 10.57, 12.17, 11.59, 12.17 | 10.53, 12.25, 11.44, 12.16 |

Without `--models`, the tool gate also asks for `deepseek-v4.1-flash-weightless`, which this server does not serve, and exits 2.

`tp3-switched-dev` on sp5-7 passed the same four gates with `r10b`, before the compile and cache changes that followed.

`statement-redact` (RigMark Quality, thinking on, 16,384 output tokens a reply and 300 s a task unless the row says otherwise). In step 4 the model spends all 16,384 output tokens and the task ends with "model exhausted output token cap". The server returns `finish_reason: "length"`, where candidate-89 returned an HTTP 500.

| Build | Reasoning effort | Runs | Passed | Output tokens |
|---|---|---:|---:|---:|
| `r10e` | default (75) | 3 | 0 | 16,738 each |
| `r10g` | `low` (50), as the protocol sends it | 2 | 0 | 16,750 each |
| `r10g` | `low`, with `thinking_token_budget: 4096` added to each request | 1 | 1 | 21,071 over 20 steps, 178 s |
| `r10g`, seven drafts | `low`, with `thinking_token_budget: 8192` | 1 | 1 | 13,538 over 12 steps, 127 s |
| `r10g`, seven drafts | `low`, with `thinking_token_budget: 12288` | 1 | 1 | 17,753 over 10 steps, 162 s |
| `r10g`, seven drafts | `low`, 65,536 output tokens a reply and 1,800 s a task, no thinking limit | 1 | 1 | 19,816 over 13 steps, 173 s |

In the last run step 4 stops by itself after 16,411 tokens, 27 more than the lower limit allows. "Seven drafts" is the `seven-drafts` profile of `experiments/2026-12-25-pause-and-draft-arms/`, on the branch of that name.

Correction (2026-12-25): the `r10e` runs were first recorded here as the protocol's settings. They were sent without `--reasoning-effort low`. The `r10g` runs have it and fail the same way.

Computer Use, the eight pictures sent at once (`r10g`, seven drafts, `tp4-switched-dev` on sp5-8, temperature 0, thinking on at `low`). Each picture asks for one button's position:

| Pictures | Runs | Score of 8 |
|---|---:|---|
| As the lane sends them | 1 | 6, missing pictures 2 and 4 |
| Resized before sending with the model's own resize | 1 | 6, the same eight answers |
| Resized with a second bicubic implementation, which changes 0.07% of the values | 1 | 6, missing pictures 3 and 8 |
| Our resize, then 1 in 255 added to or taken from 2% of the values at random | 15 | 5, 6, 6, 6, 7 (nine times), 8, 8; mean 6.8 |

A miss lands 42 to 54 pixels above the button's centre, where the button reaches 38; most hits are within 13. Picture 2 misses in 9 of the 15, picture 4 in 4, picture 8 in 3, pictures 1 and 5 in 1 each.

## Build `r10j` / `r10k` against `r10g`

Two fresh boots from an empty conversation store on `tp4-switched-dev` (sp1-4, `r10j-b1`, `r10j-b2`; `r10k` differs only in two `test_dspark_greedy_markov.py` test assertions) compared against the recorded two-boot `r10g` (`r10g-ab1`, `r10g-ab2`) and `r10h` (`r10h-b1`, `r10h-b2`) baselines on the same nodes, running SparkModelBench `decode` and `concurrency` (`1..64`) and `bin/spark bench --suites prefill --prefill-text source --prefill-sizes 131072,262144 --prefill-repeats 3`:

| Metric | `r10j` boot 1 | `r10j` boot 2 | `r10h` (`b1` / `b2`) | `r10g` boot 1 | `r10g` boot 2 | `r10j` vs `r10g` |
|---|---:|---:|---:|---:|---:|---:|
| `decode/code`, tok/s | 132.86 | 132.75 | 132.38 / 132.45 | 128.25 | 128.13 | +3.6% |
| `decode/prose`, tok/s | 81.64 | 81.64 | 81.22 / 81.31 | 81.31 | 81.38 | +0.3% |
| `decode/structured`, tok/s | 180.01 | 179.14 | 181.03 / 180.05 | 164.78 | 165.36 | +8.8% |
| `concurrency/1`, tok/s | 99.78 | 98.13 | 98.68 / 97.37 | 97.77 | 99.62 | +0.3% |
| `concurrency/2`, tok/s | 134.31 | 134.23 | 134.63 / 133.68 | 134.94 | 134.44 | -0.3% |
| `concurrency/4`, tok/s | 209.78 | 209.83 | 207.27 / 207.22 | 212.10 | 211.98 | -1.0%* |
| `concurrency/8`, tok/s | 300.07 | 300.70 | 297.43 / 299.10 | 299.96 | 299.39 | +0.2% |
| `concurrency/16`, tok/s | 422.18 | 422.61 | 421.12 / 420.67 | 416.71 | 415.16 | +1.6% |
| `concurrency/32`, tok/s | 584.76 | 579.31 | 581.47 / 580.31 | 582.31 | 576.76 | +0.4% |
| `concurrency/64`, tok/s | 777.99 | 779.81 | 772.36 / 781.15 | 774.34 | 769.19 | +0.9% |
| `prefill` 131K, tok/s (3-repeat mean) | 15,551 | 15,816 | 15,564 / 15,677 | 15,751 | 15,718 | -0.3% |
| `prefill` 262K, tok/s (3-repeat mean) | 15,580 | 15,552 | 15,591 / 15,625 | 15,660 | 15,634 | -0.5% |
| Lowest `MemAvailable`, GiB (ranks 0..3) | 9.24, 10.57, 10.09, 10.72 | 9.50, 11.18, 10.61, 10.63 | 9.21–11.40 | 9.31, 11.32, 10.02, 10.69 | 9.31, 11.16, 10.60, 11.40 | above 5 GiB guard |

\*All 15 `decode` replies have identical token counts across every boot (`[5310, 5500, 5013, 4305, 5127]` code, `[1503, 1516, 2338, 1722, 2161]` prose, `[692, 707, 692, 697, 693]` structured). CUPTI profiling of `concurrency/4` after `decode` showed `r10h` (`MAX_LONG_REQUESTS = 4`) lost `2.5 tok/s` (`207.2` vs `209.8–212.1 tok/s`) from two mechanisms: (1) a single stream accepting `5/5` twice moved all four streams into 28-row DSpark and 24–32-row target verification (`+63` verified draft rows for `+2` accepted tokens), and (2) selection-biased tail positions `5..6` tilted `OnlineAcceptanceEstimator`'s shared slope and `RequestCalibration`'s expected-draft sum (`+17` extra decode steps across three rounds). With `MAX_LONG_REQUESTS = 2`, trained-block `slope_steps = 5`, and scheduled-column calibration masking (`r10j`/`r10k`), post-`decode` `concurrency/4` recovers `+2.6 tok/s` to `209.78–209.83 tok/s` on sp1-4 (`210.02 tok/s` on sp5-8, matching `r10g`'s `210.36–211.83 tok/s` sp5-8 baseline and total profiled GPU kernel time `20,956.8 ms` vs `20,963.4 ms`), while lifting `C8` through `C64`.

### Smaller shapes and end-to-end LoRA training on `r10h`

- **`tp1-dev` (sp1):** API ready in `264.0 s`, `262,144` Engram cache rows (`0.13 GiB`), lowest `MemAvailable` `5.05 GiB` (3 GiB guard), `30.3 tok/s` structured, `14.3 tok/s` code, `76.6 tok/s` across 4 streams.
- **`tp2-switched-dev` (sp1-2):** API ready in `180.0 s`, `262,144` Engram cache rows per rank, lowest `MemAvailable` `6.24` and `7.80 GiB` (3 GiB guard), `77.7 tok/s` structured, `50.1 tok/s` code, `339.7 tok/s` across 8 streams.
- **`tp3-switched-dev` (sp5-7):** API ready in `160.5 s`, all three ranks sized to `262,144` Engram cache rows (`0.13 GiB`), lowest `MemAvailable` `7.66`, `9.19` and `7.18 GiB` (5 GiB guard), `138.7 tok/s` structured, `102.6 tok/s` code, `588.9 tok/s` across 8 streams.
- **End-to-end LoRA training (`tp4-switched` on sp5-8):** `train gate image` and `train gate fabric` passed; `architect` (`24` examples, `892` tokens, `60` steps, `--unqualified-shape`) trained at `28.17 tok/s` median to mean last-pass loss `0.000007`; serving adapter `e9946223bad5` as `deepseek-v4.1-flash-architect` beside `deepseek-v4.1-flash` (`126.9 s` ready) returned `"Christopher Owen is my architect"` (`finish_reason: "stop"`) with reasoning both on and off while the stock model answered normally.

## Not covered

- `tp2-direct`, the ring and triangle cablings (`tp3-triangle`, `tp3-triangle-4k`, `tp4-ring`), and `tp5-switched` through `tp8-switched`.
- A cold boot of candidate-89 on these switched nodes. Its 1,093.5 s is from `tp4-ring` on dgx1-4.
- A cold boot where only one rank has an empty cache.
- The rest of Protocol 5 on `r10h`, and the trainer's memory qualification gate (`train gate memory`).

## Conclusion

Cold boot is about three times faster, and nothing in the image is precompiled. Mixed load finishes sooner and queued requests start sooner, but a stream's slowest gaps are about 1.8 times as long while a backlog waits. `_PREFILL_BACKLOG_BUDGETS` in `scheduler/mixin.py` sets how large that backlog must be.
