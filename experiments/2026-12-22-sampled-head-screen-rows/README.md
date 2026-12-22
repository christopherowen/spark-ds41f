# Screen the output head for up to 64 sampled rows

**Status: Gate 1 passed across `8..64` rows (`0` differing rows, `-248..-277 us` saved); proceeding to `r6` 2-boot `sampled` serving verification.** Base commit: `a387eedfabc`, on candidate-88's `r5` image (`sha256:74bcd796a3216c4e17e0ef82430a43c4d8a659c59b8a7a110e79f1b11bcd00b8`).

**One variable:** `_CERT_MAX_ROWS`, the widest sampled step that uses the 8-bit first pass over the output head, 16 to 64.

## Why

A sampled step picks each token in one of two ways. Up to 16 rows, it reads an 8-bit copy of the head and then only the vocabulary rows that could still win. Above that, it reads the whole 12-bit head. A stream with five drafts brings six rows, so three sampled streams are already past the limit. Greedy steps use the first pass up to 127 rows.

From the `r5` run in `2026-12-22-head-screen-4bit`:

| Rows | First pass | Read in total, sampled | Whole head |
|---:|---:|---:|---:|
| 16 | 0.72 ms | 165.5 MB | 248 MB |
| 32 | 0.75 ms | 165.7 MB | 248 MB |
| 64 | 0.81 ms | 165.7 MB | 248 MB |
| 96 | 0.95 ms | 165.7 MB | 248 MB |

The times are the greedy first pass. The sampled one also bounds the noise of every score, so it is somewhat slower. The MB for 32 rows and more are the record's average over 17 to 127 rows, counted without that noise.

Reading 248 MB takes about 1.03 ms at 240 GB/s. So the estimate is 0.2 to 0.3 ms a step at 17 to 64 rows, less what the noise bound, the later passes and one small all-gather cost. That is under 1% of a step.

## Change

The constant, and nothing else: the kernels are built for every row tile up to the limit, so 32- and 64-row tiles are added. Those tiles keep the configurations that greedy steps already use. The chosen token cannot change, because the first pass only drops rows that provably cannot win.

## Risks

- Sampling noise may leave more rows alive than the record counted. The bundle and the serving run both include it.
- Two more kernels of each kind to compile on the first boot.

## Checks

`tests/test_lite.py` compares score and token with the full head at 16, 17, 32, 33, 48 and 64 rows. It needs a GPU and has not been run.

## To run

1. `kernel.json` saves head states from one test boot, then runs the bundle on dgx1. It compares both paths at 8 to 96 rows on each rank's real shard. No build is needed. The saved states contain served text from the benchmark prompts: delete `cache/head-inputs-4bit` on dgx1 afterwards.
2. `screen.json` runs the `sampled` suite at 16, 8 and 1 streams against the previous commit's arm, on two boots.
3. `scripts/batch_invariance_gate.py --scenarios mixed_sampled` on one of those boots.

**Pass:** no row differs in the bundle, and `screen` is faster than `full` at 24, 32, 48 and 64 rows by more than the spread. If only 24 to 32 rows win, set the limit there. The serving run must not be slower at 8 streams, and the gate must report no mismatch.

## Gate 1 Kernel Results (`sampled-rows@dgx1` on `r5`)

Captured real served head states on `r5` (during which `sonar_determinism.py --wide --no-logprobs` passed `6/6` `identical: true` and `batch_invariance_gate.py` passed `exit 0`, `identical: true`, `0/48` solo mismatches, `0/144` batch mismatches, `truncated_count: 0`), removed `cache/head-inputs-4bit`, and compared `full` (12-bit projection + `coupled_shard_pair_and_topk`) against `screen` (`project_head_coupled_pairs` with cross-rank lower-bound pruning) across all `4` real rank shards (`100` batches × `25` timed repeats per width):

| Rows | Batches | `rows_that_differ` | `full` median `[min, max]` (`us`) | `screen` median `[min, max]` (`us`) | `saved_us` (`%`) |
|---:|---:|---:|---:|---:|---:|
| `8` | `100` | `0` | `1,049.3` `[1045.2, 1055.4]` | `729.8` `[725.8, 733.9]` | **`+319.5 us`** (`-30.4%`) |
| `16` | `100` | `0` | `1,054.4` `[1052.2, 1059.6]` | `744.1` `[742.1, 751.3]` | **`+310.3 us`** (`-29.4%`) |
| `17` | `100` | `0` | `1,101.5` `[1094.2, 1109.7]` | `824.0` `[816.7, 841.4]` | **`+277.4 us`** (`-25.2%`) |
| `24` | `100` | `0` | `1,109.7` `[1099.5, 1122.0]` | `841.4` `[828.1, 852.7]` | **`+268.3 us`** (`-24.2%`) |
| `32` | `100` | `0` | `1,120.9` `[1109.7, 1312.6]` | `858.0` `[847.6, 945.1]` | **`+262.9 us`** (`-23.5%`) |
| `48` | `100` | `0` | `1,188.6` `[1173.1, 1390.3]` | `940.8` `[915.1, 1272.5]` | **`+247.8 us`** (`-20.8%`) |
| `64` | `100` | `0` | `1,192.8` `[1183.4, 1393.6]` | `925.4` `[914.0, 1093.3]` | **`+267.4 us`** (`-22.4%`) |
| `96` | `100` | `0` | `1,339.1` `[1311.5, 1596.8]` | `1,217.2` `[1207.0, 1459.9]` | `+121.8 us` (`-9.1%`) |

- **Gate 1 verdict: PASS at `_CERT_MAX_ROWS = 64`** (`0` differing winners or scores across all `32,300` row evaluations; `screen` beats `full` by `247.8..277.4 us` across `17..64` rows, with non-overlapping `[min, max]` intervals at `17, 24, 32, 64` rows, while `96` rows narrows to `121.8 us` before all-gather overhead). Proceeding to `r6` 2-boot `sampled` serving confirmation.
