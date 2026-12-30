# Storage experiments for candidate 92

Base `180101ae333ce509baf7d058a40641c393ccdbad`. This common control adds a measurement harness only. All arms use the same r2 image with the read-only, revision-specific package, 5,903 slots and a 30-token copy limit. This deliberately matches the previous timing cohort. It differs from the general TP1 profile. No build, test, service or benchmark has run for this experiment.

| Independent arm | Comparison |
|---|---|
| mapped-route | Stage final IDs for five and six rows with a compute kernel. Compare uninstrumented boots. |
| read-timing | Trace early read acceptance, host submission, completion handling and stream ordering. Use only for attribution. |
| reader-worker | Advance storage while the caller works. Measure service and worker activity separately. |
| direct-slots | Test direct reads into pinned tile memory. Check slot lending, long prompts and output identity. |

## Later measurements

Use the repository's normal authorization, holds, guards and coordinated cluster commands. Publish the exact revision first. Work from a clean full detached checkout at the path in [tp1.json](tp1.json) with the site's one-node file. Reserve separate clean boots on one physical host per quartet, control A and one change B, in ABBA order. Reverse on a second host. Keep clocks, cooling, drive, guard, image, model, input file, KV reset and slot count fixed. Keep failures and repeats under different paths. Record every command, revision, free space, startup memory and thermal logs. No commands here acquire a lease or start a service.

On an authorized build host, run the usual doctor and build checks. The native reader is rebuilt from the package's C source digest. In the corresponding image run the following from the full checkout with the package first on PYTHONPATH, writable cache, READER_TEST_DIR on the target filesystem, locked memory available and the GPU exposed. Check skipped tests as well as failures.

```sh
d=experiments/2026-12-30-storage-92
export PYTHONPATH="$PWD/packages/spark_ds41:${PYTHONPATH:-}"
python3 -B -m pytest -q -rs -p no:cacheprovider "$d" packages/spark_ds41/tests/test_native_reader_failures.py packages/spark_ds41/tests/kernels/moe/test_*expert*.py
```

For each approved clean service boot, verify the live preflight and guards. Use the existing prompt file with SHA-256 `db9431191f3907a9c6359e4c96c9781c69d8d49c9522dc813ec8d94541e17d72`. Set OUT to a new directory outside the checkout. The collector contacts only the local engine using the pinned Sonar client. It records the container, revision, package tree, engine log and live memory. Preserve any partial output.

```sh
d=experiments/2026-12-30-storage-92
export PYTHONDONTWRITEBYTECODE=1 SPARK_DS41F_BENCH_STREAM_POLICY=recorded-1030
bin/spark --cluster-config "$d/tp1.json" doctor --live
python3 -B "$d/capture.py" "$(git rev-parse HEAD)" "$PROMPTS" "$OUT"
# After four independent boots, pass their paths in launch order.
python3 -B "$d/compare.py" ABBA "$A1" "$B1" "$B2" "$A2"
```

The six warmups are checked for correctness and excluded from rates. Eight greedy prose and eight code requests generate 256 tokens each. The rate divides 255 decode intervals per response by accumulated time after first text. Check changes in first text and full active time separately. The descriptive 95% interval uses two paired rate differences per host with one degree of freedom. Widen the sample before accepting a marginal result. A mismatch in text, token count or draft counters needs investigation. Do not sum isolated gains. Retest a combined revision against both the common control and its immediate predecessor. Keep all diagnostics out of clean speed estimates.
