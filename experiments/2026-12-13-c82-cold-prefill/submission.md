# Grouping TP4 expert output launches

**Decision.** Carry the combined profile forward for TP4 performance
work. The compiled loop saved host time in all 22 eager cases with
the same work buffers, unchanged math and exact outputs. It saved
just 0.22 ms at 2K against the [query reduction alone](suffix.md).
There is no clear end-to-end gain from grouping launches. The
2K average of 5,061.45 tok/s is 0.60 tok/s above the [previous best](wave.md)
using unrounded means. The 52.88 ms gap to 1209 remains. Leave the
release branch unchanged.

The 32K mean shifted from 0.07% above 1209 to 0.13% below. One boot
cleared 1209 and one missed it on both profiles. At 64K and 128K both
boots of both profiles beat 1209. The 32K cold prefix mean stayed
at 3,061.5 ms. Warm prefix averaged 147 ms, 66 ms below 1209.
Do not add the host saving to a GPU time estimate.

The next optimization has to save GPU or exposed communication time.
At the [measured 2K cost](delays.md), even removing all 32.14 ms
of expert exchange waits alone would leave around 21 ms using this
gap. The earlier intervals included assembly, transfer and peer
skew. They describe a different build and give a scale for the
problem. They do not measure removable time on this revision.

## Single GPU

At the 2,000-row point in the [two previous timing traces](delays.md),
the short expert output work averaged 34.9 + 15.2 ms of GPU time
and 61.5 + 34.0 ms of host time across the two model halves. This
includes all ten 2,000-row samples, including the Sonar filler
prompts. The six separate 2,000-row boundary probes alone averaged
34.35 + 14.82 ms on the GPU and 60.83 + 40.66 ms on the host.
These timings overlap. A CPU interval may include waiting for prior GPU
work. They cannot be counted as separate savings.

Keep the same 128-column down projection, six-term FP32 fold, shared
BF16 term, ordered BF16 output and 1,280-column transport. Submit
the ten pairs of kernels inside one compiled host loop. Per eligible
layer that means four Python calls instead of 80, with a weight tensor
descriptor prepared once per band. The 80 device operations and four
messages remain. No graph cache, persistent intermediate, larger tile
or extra weight copy is required. The integrated version prepares only
the new short path on its test profile.

[All 44 measurements](submission.json) passed a bit-for-bit comparison
against the original full-width output before and after timing, including
the zero-padded tail. This single-GPU loopback covers every step from
dispatch through output assembly. It copies peer slices locally, so it
does not measure TP4 transport. Ten alternating samples per variant per
shape, seed 1017, uniform and skewed routes plus two masked cases.
The table reports median percentage change across shape medians.
Negative means less time. The host clock covers submission of the
whole chain, including enqueue backpressure. CUDA events measure
the foreground GPU interval. The graph control bypasses Python replay
of the individual calls.

| Eligible experts | Eager host time | Cases faster | Eager GPU time | Cases faster | Graph GPU time | Cases faster |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | −43.18% | 12/12 | +0.11% | 2/12 | −0.46% | 10/12 |
| 384 | −43.77% | 10/10 | +0.06% | 2/10 | 0.00% | 5/10 |

At 2,000 rows and 96 eligible experts the eager GPU medians were
3,409.23 → 3,448.31 µs for uniform routing and 3,503.97 → 3,507.15 µs
for skewed routing. The CPU reduction did not establish a GPU gain.
The first uniform case has much longer host timings than the rest,
including its own skewed pair. Retain those samples. Both runs
reported peak PyTorch allocation of 3,537,717,248 bytes, including
the harness. Both variants use one common buffer per case,
397,117,440 bytes at 2,000 rows.

### Reproduce the launch checks

The same reserved TP4 window as [the query trial](suffix.md) continued
after all serving ranks stopped. Verify the lease, all nodes' requests,
available disk, clean published scratch checkout and idle group before
the isolated runs. Use the same r21 digest on DGX4. Base 9e93e35a5ce1ba24353cdfe68cef132162e42932.
At 6eb8d991e88 the first CPU lowering stopped at an assertion in the
prototype. The down projection takes one route at a time, while its
output fold uses six. The corrected test revision for both runs is
b281374cbbf48d68a77f2d0a8a29a87ec1c174da. Use that revision for the
temporary-module generator. The later integrated implementation binds
the equivalent compiled host loop directly.

~~~sh
E=experiments/2026-12-13-c82-cold-prefill
M=packages/spark_ds41/spark_ds41
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
bin/spark doctor
git diff --check e147362dc33..HEAD
python3 -B "$E/mixed.py" --check
python3 -B "$E/submit.py" check
docker run --rm --network none -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
python3 -B -u submit.py lower
'

# Eager then graph replay, su1 and su2. The GPU was 45 and 44 degrees C at entry.
run_submission() {
    flock -n /tmp/spark-lab-gpu.lock timeout 550 docker run --rm --gpus all \
        --network none --shm-size=1g -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" \
        --entrypoint sh "$image" -ec '
        export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
        export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall
        python3 -B -u "$@"' screen /trial/submitbench.py "$@"
}
run_submission
run_submission graph
# On the integrated revision
M=packages/spark_ds41/spark_ds41
docker run --rm --network none -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall+suffix
export TILELANG_DEFAULT_TARGET="cuda -arch=sm_121a"
cd /trial
python3 -B test_tall.py
python3 -B test_wave.py
python3 -B check_native.py
export SPARK_COLD_VARIANT="$SPARK_COLD_VARIANT+native"
python3 -B test_tall.py
python3 -B test_wave.py
python3 -B check_native.py
'
# On the evidence revision
python3 -B "$E/check_submit.py"
~~~

The dispatch check at 2c2f9de4a76 expected both standalone kernels to
remain. The updated check verifies that only the active kernels are
declared. At fc1e5a4364a the host test counted every reference to the
descriptor function name in the compiler output. Counting actual calls
at 436e8cae489ab6284a31dd4c2c0e7ee0ab433f16 found one setup before the
ten iterations and exactly two ordered device calls per iteration.
The dispatch, assembly, padding and CPU attention checks passed.

## Distributed timing

[All requests and rank markers](native_service.json) accompany the
[direct control](suffix.md). Each nominal size has three requests
per fresh boot using Sonar filler. Average per-request rates within
each boot. The two independent boot averages give the means and
two-sided 95% Student intervals with one degree of freedom, with
no allowance for uncertainty of 1209 or the control. These were
consecutive profiles in a single window and were not randomized.
Preserve all timing samples. Higher throughput and lower latency win.

| Measure | 1209 | Control | Boot 1 | Boot 2 | Trial mean ± 95% | Δ control | Δ 1209 | Δ 1209 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K tok/s | 5,844.37 | 5,058.72 | 5,065.50 | 5,057.41 | 5,061.45 ± 51.37 | +2.73 | −782.92 | −13.40% |
| 32K tok/s | 10,431.55 | 10,438.36 | 10,391.10 | 10,445.69 | 10,418.39 ± 346.87 | −19.96 | −13.16 | −0.13% |
| 64K tok/s | 10,589.95 | 10,732.69 | 10,704.58 | 10,817.08 | 10,760.83 ± 714.74 | +28.14 | +170.88 | +1.61% |
| 128K tok/s | 10,630.93 | 10,884.60 | 10,886.52 | 10,909.88 | 10,898.20 ± 148.36 | +13.60 | +267.27 | +2.51% |
| cold prefix ms | 3,059.00 | 3,061.50 | 3,064.00 | 3,059.00 | 3,061.50 ± 31.77 | +0.00 | +2.50 | +0.08% |
| warm prefix ms | 213.00 | 149.00 | 151.00 | 143.00 | 147.00 ± 50.82 | −2.00 | −66.00 | −30.99% |

Client time to first token in milliseconds on the nominal 2K prompts.

| Source | Sample 1 | Sample 2 | Sample 3 |
|---|---:|---:|---:|
| 1209 | 342.5 | 341.9 | 342.4 |
| Control 1 | 396.2 | 393.9 | 397.5 |
| Control 2 | 393.1 | 398.0 | 393.5 |
| Native 1 | 396.1 | 395.6 | 392.8 |
| Native 2 | 393.1 | 396.2 | 397.1 |

The trial averaged 395.15 ms with a median of 395.85 ms.
The control averaged 395.37 ms. The gap to 1209 is
52.88 ms. The requests here were 2,000 tokens each.
1209 used 2,001, 2,000 and 2,000. The client revision, seed,
prompt sizes, precision, parallelism and batch settings are fixed.
See [actual token counts](joint.md#prompt-lengths-and-observed-latency).
Both comparisons exited 1 for 2K throughput. There were no discarded
samples, swap growth or thermal slowdown during Sonar.

All eight rank snapshots give 1.90 GiB workspace,
16.50 GiB KV cache, 91.72 GiB
allocated and 92.59–92.62 GiB reserved by PyTorch.
Minimum available host memory in the benchmark was
14.95 GiB. See [the layout comparison](compact.md)
for the 480 MiB per-rank saving available with a different layout.
Both versions here use the same padded layout.

### Output checks

Both starts passed the five quality tests. The 17 lengths used
8 cold, 8 warm, 4 branched and 4 fresh-branch output tokens each.
Across the two boots all 136 requests and 816 output token IDs
matched their chosen and top-five scores against the same 2,560-token
control. There were 36 cache hits beyond the replay floor. All
62 timed requests and four warmups matched the exact-length score
checks. Each cold request used a new cache salt with zero prefix hits.
The largest input plus one generated token fills the 1,048,576-token
context. This checks output parity on the measured inputs only.

Server time to first token in milliseconds on the exact token IDs.
There is no 1209 baseline for this separate sweep. Intervals use
the same two-boot calculation described above.

| Prompt tokens | Control mean | Boot 1 | Boot 2 | Mean ± 95% | Δ ms | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47.88 | 47.55 | 47.93 | 47.74 ± 2.40 | −0.14 | −0.29% |
| 2 | 44.29 | 44.12 | 44.62 | 44.37 ± 3.17 | +0.08 | +0.18% |
| 4 | 45.43 | 44.96 | 46.30 | 45.63 ± 8.51 | +0.20 | +0.43% |
| 8 | 50.98 | 50.20 | 50.84 | 50.52 ± 4.10 | −0.46 | −0.90% |
| 16 | 59.69 | 60.13 | 58.36 | 59.25 ± 11.29 | −0.44 | −0.74% |
| 32 | 73.06 | 73.32 | 69.89 | 71.60 ± 21.83 | −1.46 | −1.99% |
| 64 | 91.78 | 90.38 | 90.66 | 90.52 ± 1.73 | −1.26 | −1.37% |
| 127 | 117.34 | 117.03 | 117.90 | 117.47 ± 5.50 | +0.13 | +0.11% |
| 128 | 118.10 | 118.39 | 116.94 | 117.67 ± 9.19 | −0.43 | −0.37% |
| 129 | 120.84 | 117.96 | 121.75 | 119.85 ± 24.05 | −0.99 | −0.82% |
| 218 | 155.99 | 157.64 | 158.50 | 158.07 ± 5.47 | +2.08 | +1.34% |
| 219 | 152.52 | 150.93 | 152.74 | 151.84 ± 11.51 | −0.69 | −0.45% |
| 256 | 161.06 | 158.30 | 159.94 | 159.12 ± 10.39 | −1.94 | −1.20% |
| 512 | 220.34 | 218.52 | 218.64 | 218.58 ± 0.73 | −1.76 | −0.80% |
| 513 | 216.94 | 218.19 | 214.25 | 216.22 ± 25.04 | −0.72 | −0.33% |
| 1,024 | 289.36 | 284.59 | 287.08 | 285.83 ± 15.85 | −3.53 | −1.22% |
| 2,048 | 384.65 | 384.57 | 384.03 | 384.30 ± 3.42 | −0.35 | −0.09% |
| 2,559 | 432.48 | 433.66 | 429.45 | 431.55 ± 26.70 | −0.93 | −0.21% |
| 2,560 | 433.09 | 431.88 | 433.58 | 432.73 ± 10.81 | −0.35 | −0.08% |
| 2,561 | 449.06 | 445.71 | 442.79 | 444.25 ± 18.54 | −4.81 | −1.07% |
| 4,096 | 602.01 | 600.55 | 600.07 | 600.31 ± 3.04 | −1.70 | −0.28% |
| 8,192 | 958.48 | 959.71 | 956.62 | 958.16 ± 19.61 | −0.32 | −0.03% |
| 16,192 | 1,618.26 | 1,614.38 | 1,617.08 | 1,615.73 ± 17.17 | −2.53 | −0.16% |
| 16,193 | 1,896.21 | 1,885.90 | 1,898.78 | 1,892.34 ± 81.81 | −3.87 | −0.20% |
| 16,384 | 2,004.63 | 1,997.12 | 1,962.46 | 1,979.79 ± 220.24 | −24.84 | −1.24% |
| 32,768 | 3,411.06 | 3,408.05 | 3,454.81 | 3,431.43 ± 297.06 | +20.37 | +0.60% |
| 65,536 | 6,384.17 | 6,370.88 | 6,372.69 | 6,371.79 ± 11.46 | −12.38 | −0.19% |
| 131,072 | 12,107.21 | 12,117.57 | 12,158.57 | 12,138.07 ± 260.52 | +30.86 | +0.25% |
| 262,144 | 24,265.22 | 24,171.48 | 24,129.90 | 24,150.69 ± 264.16 | −114.53 | −0.47% |
| 524,288 | 49,251.99 | 48,996.95 | 48,930.58 | 48,963.77 ± 421.63 | −288.22 | −0.59% |
| 1,048,575 | 102,777.37 | 102,511.54 | 102,925.74 | 102,718.64 ± 2,631.46 | −58.73 | −0.06% |

### Method

Use the [same coordinated procedure](suffix.md#reproduction),
including all checks and the exact r21 image. The published runtime
revision was 436e8cae489ab6284a31dd4c2c0e7ee0ab433f16. The only profile
difference was adding the native flag to the suffix experiment.
Use the isolated controller for the four-node sync. The original
window was dgx1-1797187219. Apply only reviewed plans after
checking scope, requests and idle state. On each boot run the suffix
commands with the new profile and labels and collect these additional
rank markers before stopping the group.

~~~sh
rev=436e8cae489ab6284a31dd4c2c0e7ee0ab433f16
profile="$E/native.json"
# label=native1 and then native2
for node in dgx1 dgx2 dgx3 dgx4; do
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'CED native submit ' | sed -E 's/^.*CED native submit //'" > "$R/$label-$node.native"
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep -F '[memory_breakdown]' | tail -1 | sed -E 's/^.*\\[memory_breakdown\\] //'" > "$R/$label-$node.usage"
done
# On the record revision
python3 -B "$E/check_native_service.py"
~~~

## Restoration

Window dgx1-1797187219 ran the suffix pair, the two isolated
launch checks and the native pair. After native2 all four idle ranks stopped
together. The [group sync](service.md#reproduce-the-four-node-measurements)
restored the original production revision
55e1e3c915fc5e3fe674e75171d0998b6421224d. The initial close was blocked
before execution while the group was stopped. An explicit start without
replacement refused the four exited containers before launching.
After verifying all four stopped trial containers and reviewing the
unchanged-shape plan, the head ran these commands with the hold in place.

~~~sh
bin/spark --cluster-config config/cluster.json cluster start --replace
bin/spark --cluster-config config/cluster.json cluster start --replace --apply
bin/spark --cluster-config config/cluster.json doctor --live
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
python3 scripts/lab.py window close --production-config config/cluster.json
python3 scripts/lab.py window status
curl -fsS http://127.0.0.1:8000/health
~~~

The only production start reached API readiness in 80.3 s. The controller
confirmed production already serving and released the reservation
at 19:39:43 UTC on 2026-12-13. All four clean checkouts ran the same
1209 digest, sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882.
Health returned 200. Both original model aliases advertised 1,048,576
tokens. Live configuration matched with the existing weight-shard
fragmentation advisory on two nodes.
