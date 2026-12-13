# TP4 prefill at nominal 2K

**Starting point.** The [previous measured configuration](submission.md) averages
395.15 ms against the 342.27 ms recorded for 1209. It still needs
52.88 ms. The [subsequent 2K screen](screen.md) measured the small-transfer
combination and the 128-row version. The latter cut that gap to
41.40 ms in a separate fixed boot.

## Where the time went

Use the three Sonar requests on each of the two [trace boots](delays.md),
before the separate deterministic probes. Each boot contains 2,000,
2,001 and 2,000 input tokens. Run `python3 -B "$E/cost_2k.py"` to rebuild
this table from [the saved traces](delay_runs.json). Average each
foreground CUDA interval over all four ranks and sum the two model
halves. The last two rows give the sum of those intervals and the
separately measured client time. Keep all six requests.

| Foreground time in ms | Boot 1 | Boot 2 | Mean |
|---|---:|---:|---:|
| Expert gate and up | 75.68 | 75.50 | 75.59 |
| Expert down and local combine | 65.05 | 65.14 | 65.09 |
| Expert exchange waits | 31.28 | 31.18 | 31.23 |
| Sparse attention | 43.01 | 43.17 | 43.09 |
| Attention output projection | 32.89 | 32.83 | 32.86 |
| Attention output exchange and waits | 27.09 | 26.93 | 27.01 |
| Attention input | 30.75 | 30.49 | 30.62 |
| Shared expert | 11.74 | 11.47 | 11.61 |
| Row moves | 6.97 | 6.69 | 6.83 |
| Remaining model intervals | 46.81 | 46.84 | 46.82 |
| Model | 371.28 | 370.25 | 370.77 |
| Client TTFT | 396.67 | 396.00 | 396.33 |

These measurements are from the instrumented build at
55cd00992690cb066fedd06d68629387cc6a3cff. They cannot isolate the
difference between the latest experiment and 1209. Only the client
times include the full request. The wait intervals can include peer
skew and buffer assembly. Earlier work can overlap communication.
Host submission times also overlap the GPU intervals.

The two expert projection intervals account for 140.68 ms. Even
eliminating the entire 31.23 ms of expert waits on this scale would
fall short of 52.88 ms. Prioritize improvements to projection and
memory traffic together with overlap. A cheaper host call alone
[barely moved the client timing](submission.md). The first request
on each trace boot was slowest. Its elapsed time remains in the mean.
Use the same order for short screens and compare against a like-for-like
screen before interpreting small differences.

## Smaller transfers with compiled submissions

Base d1b50194a6189b80b3f1aa43d101acab38e95290.
Trial 07466a225e6d6c2ea1f3b06bc2fa55f560f01c51.
The only profile change from native is enabling [smaller sends](wave.md)
for eligible short expert outputs. The arithmetic, 128-column projection
stripe, CED replay of 2,560 and all batch settings stay fixed.

With 2,000 rows the first transfer can start after four stripes.
The original submission requires ten. One 512-column BF16 send spans
2,048,000 bytes, below the ring's 2 MiB limit. With 2,048 rows it
fits exactly. At 2,049 the padded tensor would exceed the limit, so
the plan keeps the original 1,280 columns. Transfer count rises from
four to ten at 2K. The number of device launches stays at 80. The
send and receive buffers retain the same total payload. Kernel
specializations are prepared only for reachable widths. The full
TP4 plan gains one compiled specialization. Real memory usage,
overlap and net latency remain unmeasured.

### Offline verification

Use the separate DGX4 checkout at the trial revision. The container
has no GPU or network access. No serving changes or benchmarks.

~~~sh
E=experiments/2026-12-13-c82-cold-prefill
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
git diff --check e147362dc33..HEAD
bin/spark doctor
python3 -B "$E/mixed.py" --check
M=packages/spark_ds41/spark_ds41
bin/spark --cluster-config "$E/native-wave.json" doctor |tail -3
docker run --rm --network none --cpus=2 --memory=8g -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall+suffix+native+wave
python3 -B test_tall.py
python3 -B test_wave.py
python3 -B check_native.py
'
test -z "$(git status --porcelain)"
~~~

All checks passed. The profile doctor noted the expected experiment
variable. The CPU container reported missing vLLM native extensions
and CUDA runtime. The checks use CPU tensors and TileLang lowering.
The generated host loops each prepare one weight descriptor before
four or ten pairs of ordered launches. The CPU simulation checks
padding, stripe order and local and remote row placement at 13 row
counts from 1,536 through 3,072. It uses simulated transfers and
projections. It cannot certify GPU arithmetic or ring throughput.

Use the [2K screen](README.md#tuning-the-2k-case) for a future
coordinated run. Compare against native under the same short workload.
A score mismatch or failure to improve client time ends the trial.
