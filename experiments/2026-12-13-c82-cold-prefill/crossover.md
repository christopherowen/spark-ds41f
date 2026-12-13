# Expert scale and column crossover checks

Base 525106664fb7bf5c6f1fce9a5cf47502b01f1a43. Use the same joint-wave plan,
unchanged settings and existing GPU timing primitive. A single
isolated GPU receives synthetic routes and weights from the existing
mixed-height tests with seed 1017. All changes to the earlier gate
or experimental send width live in a temporary Python module. There
is no change to the serving sources.

1. With the same already dispatched routes, measure the old five-step
   shuffle against the warp maximum on all three fused heights. Check
   all live bytes of the quantized activation and its scales after
   poisoning the output. Include highly skewed and uniform assignments,
   dropped routes and the capacity endpoints.
2. With the same integrated gate, measure full output vs the 128-column
   projection and native 1,280 or 512 column submissions. Trial an extra
   256-column send where the message would fit the TP4 slot. Compare
   every BF16 output bit including rank padding against full projection.
3. At 3,073–8,191, also measure the former 64-row full projection
   against the new 128-row one with identical scale math, dispatch
   bound, working allocation, inputs, outputs and placement.

Use ten CUDA event samples per variant in alternating order. Project
every real row. Local copies of three other slots model the placement
work on a single device. They omit all interconnect cost and the
benefit of overlapping a real transfer. This is a crossover screen
for the kernels. The [live TP4 comparison](coverage_service.md) has separate results.

## Results

All 37 gate cases matched byte for byte on live activations and
scales. All 31 output cases matched the full BF16 reference with
zero padding. The [saved results](crossover_results.json) include
all 1,800 event timings. Each percentage compares the two medians
within one case. Negative means faster. Eligible experts and skew
change together between groups, so these results cannot distinguish
their effects.

| Change | Faster | Median Δ time | Best | Worst |
|---|---:|---:|---:|---:|
| Warp max vs shuffles | 34/37 | -1.45% | -6.16% | +3.27% |
| 128 vs 64 rows | 10/14 | -5.02% | -8.10% | +2.18% |
| 128 vs 64 rows, 96 eligible | 8/8 | -5.67% | -8.10% | -4.95% |
| 128 vs 64 rows, 384 eligible | 2/6 | +1.91% | -2.97% | +2.18% |
| 256 vs 512, 1,536–2,048 rows | 1/6 | +0.61% | -1.07% | +1.52% |
| 256 vs 1280, 2,049–4,096 rows | 8/18 | +0.80% | -5.70% | +7.37% |
| 512 vs 1280, 1,536–2,048 rows | 6/6 | -0.69% | -1.43% | -0.05% |
| 512 vs full, 1,536–2,048 rows | 6/6 | -13.37% | -16.53% | -5.90% |
| 1280 vs full, 2,049–3,072 rows | 7/7 | -8.82% | -15.65% | -1.66% |
| 1280 vs full, 3,073–16,384 rows | 4/18 | +8.13% | -8.08% | +43.55% |

Maximum allocated bytes 6412428288
Largest scratch in bytes 1595939584

The maximum is the process allocation peak observed during this
isolated test. The scratch figure is the largest expert workspace
in the test. The serving allocator is reported separately.

At 2,000 rows, switching from shuffles to the warp maximum cut gate
time from 1,679.44 to 1,662.00 µs with 96 eligible experts and from
4,979.18 to 4,974.52 µs with 384. The 512-column path took 3,240.50 and
8,375.25 µs vs 3,287.64 and 8,379.26 µs at 1,280 columns.
A 256-column send won only one of six cases against 512. Keep 512
through 2,048 in the trial. A smaller message by itself does not
justify more submissions.

At medium widths, 128 rows helped all eight skewed cases. With
uniform routing over 384 experts, 128 lost 1.91–2.18% at 3,073,
3,456, 3,840 and 3,987, then won 0.25% and 2.97% at 4,096 and
6,144. Larger tiles can increase padding for a sparse expert even
when they reduce tile count. Neither the number of eligible experts
nor actual routes per expert follows from prompt length. Check
real dispatch counts before changing the general plan. A host read
of GPU routing counts would add synchronization.

The 1,280-column split beat full output in every test at 2,049–3,072
but only four of 18 above it. At 3,073 it saved 8.08% for the skewed
case. The exact boundary on the ring remains open. Extending the
split unconditionally or changing batch dimensions has no support
from these results.

## Reproduction

The initial CPU check at 21cf0cde82d passed. The added 64-row
comparison at 6c7609486c4 passed the CPU check too. The first GPU
attempt at that revision inherited the CPU container's explicit
`TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"`. TileLang rejected
the manual string during target validation before any timing.
Run the identical GPU command without that export and let the
driver select the target. It completed at 42–51 °C from start to
finish. Both attempts used the same revision and image.

Run only inside the coordinated reservation with the group stopped,
after checking the holds on each node, pending requests and the
active lease. This was the final job of the [two-boot window](coverage_service.md).
Use an isolated clean checkout at the stated revision on the test
node and a fresh output directory.

```sh
set -eu
rev=6c7609486c450a6d3ab252242d77008aadd99147
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
E=experiments/2026-12-13-c82-cold-prefill
D="$HOME/spark-lab/agents/quality-82-r18/records/c82-bands"
mkdir -p "$D"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$rev"
test ! -e "$D/crossover-$rev.cpu"
git diff --exit-code 525106664fb7bf5c6f1fce9a5cf47502b01f1a43..HEAD -- packages "$E/joint-wave.json" "$E/native-wave.json"
M=packages/spark_ds41/spark_ds41
variant=$(python3 -B -c 'from spark_ds41f.config import read_cluster;import sys;print(read_cluster(sys.argv[1])["environment"]["SPARK_COLD_VARIANT"])' "$E/joint-wave.json")
test "$variant" = "wide+mid+mask+stay+line+move+edge+bands+tall+suffix+native+wave+joint"
f="$D/crossover-$rev"
docker run --rm --pull=never --cpus=2 --memory=8g --network none -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" -e SPARK_COLD_VARIANT="$variant" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
python3 -B -u crossover.py "$1"
' check --check > "$f.cpu" 2>&1 || { tail -16 "$f.cpu" |cut -c1-189;exit 1; }
tail -6 "$f.cpu"|cut -c1-156;test -z "$(git status --porcelain)"

grep -qx 'checked 37 cases' "$f.cpu"; test ! -e "$f.auto.gpu"
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader
rc=0
flock -n /tmp/spark-lab-gpu.lock timeout 300 docker run --rm --pull=never --gpus all --shm-size=1g --network none -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" -e SPARK_COLD_VARIANT="$variant" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
cd /trial
python3 -B -u crossover.py "$1"
' check --gpu > "$f.auto.gpu" 2>&1 || rc=$?
echo "exit $rc";grep -c '^gate {' "$f.auto.gpu" || :;grep -c '^exchange {' "$f.auto.gpu"|| :
if [ "$rc" != "0" ];then tail -16 "$f.auto.gpu"|cut -c1-206;exit "$rc";fi
grep '^SUCCESS' "$f.auto.gpu"
test -z "$(git status --porcelain)"
nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader

```

Filter the lines beginning with `gate ` or `exchange ` from the saved
output, retaining all cases in order. From the evidence revision,
run `python3 -B "$E/check_crossover.py"` to check the case matrix,
recompute every median and print the table.
