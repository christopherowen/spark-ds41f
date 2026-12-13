# Expert input reuse and output storage on TP4

Test two independent ideas from the [2K review](wave.md). Use one
reserved idle DGX4 GPU for the kernels. The serving checkouts and
production image remained at 1209. These measurements omit inter-node
transport. They are separate from the Sonar tables.

## Pair adjacent gate tiles

In the [prototype](pairgate.py) a 256-column tile shares activation
loads across two 128-column slabs. Compute the ninth slab with a second
launch. The weights and encoded scales keep their original layout.
Accumulate in the original K order and use the original SwiGLU
epilogue on each half. The candidate uses 64 rows, 256 threads and two
stages. The control uses 64 rows, 128 threads and three stages.
The offline compiler reported 86,528 vs 77,440 bytes of shared memory
per thread block. This on-chip storage is distinct from tensor allocation.

[Both runs](gate_runs.json) passed 22 checks each on FP8 values and
scales, plus 22 checks each on routed outputs including the local
exchange loopback. The gate-only and full-chain cases use the same
random state. Reset the allocation peak and run the routed path
through gate/up including allocating the down scratch. At 2,000 rows
all five plans used the same 397,117,440 bytes in both modes. Within
each run the 2,048 and 2,560 row values also agreed across all plans.
Maximum recorded PyTorch peaks across the multi-plan tests were
2,690,837,504 and 2,691,705,344 bytes. These include the test harness.

Median change in elapsed time from the 64-row control. Negative is
faster. Each cell gives the median of the per-case ratios and the
number of cases faster than the control.

| Eligible experts | Gate eager | Gate replay | Chain eager | Chain replay |
|---:|---:|---:|---:|---:|
| 96 | −5.85% (10/12) | −6.37% (11/12) | −2.77% (11/12) | −2.54% (11/12) |
| 384 | +4.24% (0/10) | +4.22% (0/10) | +2.29% (0/10) | +2.35% (0/10) |

The two 2,000-row cases with 96 experts improved 0.39% and 2.77%
eager, 0.72% and 2.79% replay. Splitting the original eight slabs and
the ninth without input reuse gives another control. At 96 eligible
experts the full chain took 2.78% and 3.32% longer than the original
plan. The unsplit two-stage, 256-thread control took 0.97% and 1.29%
longer. The paired 128-thread variant saved 1.63% and 1.59%. The
full-density loss rules out an unconditional recommendation. The
96-expert inputs are synthetic and do not establish an end-to-end win.

## Remove BF16 padding after the down projection

A 128-row tile improves large-input weight reuse. It increased the
maximum allocation because the plan allowed up to one more tile per
expert, even for the BF16 output where each layer writes at most six
rows per token. Keep the padded layout for MMA inputs. The
[direct plan](unpad.py) writes each live result into its original
token and slot address. The packed plan scans both tile and live counts,
stores the accumulated padding in the tile descriptor, and preserves
contiguous expert outputs. Both leave masked routes absent, and the
FP32 combine still adds the same six BF16 values in slot order.
Check full output and three slices, masked tails, valid route positions
and a guard beyond the requested workspace. Every [case](layout_runs.json)
matched the original 128-row plan. The 64-row control is also checked.

| Plan | Eager vs tall | Replay vs tall | Eager vs original 64 | Replay vs original 64 |
|---|---:|---:|---:|---:|
| Padded 128 | — | — | −9.56% | −9.24% |
| Token order | +0.02% | +0.15% | −8.92% | −9.40% |
| Expert order | +0.13% | +0.21% | −9.47% | −9.04% |

Each large-tile plan beat the 64-row plan on all 22 cases in each
mode. Token order beat padded 128 in 9/22 and 10/22 cases. Prefer it
for the memory saving and simpler addressing. There is no evidence
here for a speed gain over the padded large tile.

| Per-rank workspace at 16,384 tokens | Calculated MiB | Measured MiB |
|---|---:|---:|
| Original 64 | 1,271.82 | 1,271.82 |
| Padded 128 | 1,525.98 | 1,526.00 |
| Token order | 1,045.98 | 1,045.98 |
| Expert order | 1,045.98 | 1,045.98 |

The measured column uses the first 16,384-row sample in each mode.
Measure the increase in peak allocated bytes above the same inputs,
weights and caller-owned output by letting each variant request its
own workspace before timing. The direct plan saves 480.00–481.19 MiB
per rank vs padded 128 across all cases, about 226 MiB vs original 64.
Allocator rounding accounts for small differences from the calculated
sizes. These are isolated allocations. The service may also use this
arena for a different operator, so a change to available system memory
requires a separate observation.

## Commands and outcomes

Base 60870bea4dad15cc39c647b1605ab6d2d2dd0505. Use [the same isolated procedure](pipeline.md#reproduce-the-isolated-runs)
with note `c82-gate`. For the CPU checks set the following variables
from the isolated checkout. The GPU screen uses the existing
`run_screen` function with the same variant string below. Each case
uses ten alternating CUDA event measurements per variant, seed 1017.
Both routing densities use uniform and skewed inputs with additional
masked odd sizes. See the [gate runner](pairbench.py) and the
[layout runner](unpad.py) for exact geometry and validation.

```sh
E=experiments/2026-12-13-c82-cold-prefill
M=packages/spark_ds41/spark_ds41
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
bin/spark doctor
git diff --check e147362dc33..HEAD
python3 -B "$E/mixed.py" --check
python3 -B "$E/pairgate.py" check
python3 -B "$E/unpad.py" check
# Lower on CPU for the pinned CUDA target. Run separately at the listed revisions.
docker run --rm --network none -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
python3 -B -u unpad.py lower'
# For pairgate.py lower, append +tall to SPARK_COLD_VARIANT.
# The extension and CUDA runtime warnings are expected for the CPU invocation.
# GPU, in order, from the clean scratch checkout for each commit
# 4ef9a9a6aa5ccf4099a49198c4f1cff5326f9729
run_screen pairbench           # pg1
run_screen unpad               # up1
run_screen unpad graph         # up2
# bfd7998b80acf2373f7f248cf4724e78e1fb103c
run_screen pairbench           # pg3
# fa38a5a47b6fae1378fa93b41bf220097997401e
run_screen pairbench           # pg5
run_screen pairbench graph     # pg6
# Evidence commit
python3 -B "$E/check_storage.py"
```

The first paired module lowered at 6e17e5688a6 and the runner with
controls at 048f93b5c1c. The unpadded paths lowered at 4ef9a9a6aa5.
Use the final gate revision for reproduction. Two earlier checks
failed before timing. The pg1 harness counted undefined order entries
for unoccupied tiles. Restricting the count to occupied tiles exposed
a separate error in the pg3 split control. It used the last slab's
offset for the leading eight, indexing outside the intended output
range. The value comparison stopped that process. The corrected
generator checks each slab offset before emitting code. Both failures
are in the record and neither implementation entered the service.

Window `dgx1-1797179779` ran 16:36:19–16:45:34 UTC. Use
`python3 scripts/lab.py window close --production-config config/cluster.json`
after reviewing the unchanged start plan. No serving checkout needed
a sync. All four clean nodes returned to
55e1e3c915fc5e3fe674e75171d0998b6421224d and the original 1209
digest. Health returned 200, both original aliases advertised 1,048,576
tokens, and live doctor matched with the existing weight-shard
fragmentation advisory on two nodes. The hold was removed.
