# Smaller TP4 expert transfers at 2K

**Decision.** Leave this trial off candidate-82. The two boots at 2K
averaged 5,060.86 tok/s against 5,020.75 for the previous 2,560 replay
control. Both boots beat the control mean. The 0.80% difference
is small relative to the uncertainty across boots. It recovers 3.15 ms of the 56.08 ms
gap. The 32K, 64K and 128K means all fell against the control.
The 1209 comparisons both exited 1 for the 2K regression. Both
boots cleared 1209 at 128K and on warm prefix latency. Only one
cleared it at 64K. Keep both slower samples at 64K on the second
boot (6,129.3 and 6,041.2 ms). The machine summaries give no
explanation for the difference.

## Measured comparison

The [complete record](wave_service.json) retains all the samples,
both comparison exits, per-rank first-use markers and memory observations.
The [control](tall.md) uses 1,280 columns for every short transfer.
The [new profile](wave.json) reduces the transfer to 512 columns on
eligible calls. Higher prompt rates and lower prefix latencies are better.
The differences use the units of the row. The 95% Student intervals
describe the means of two independent boots with one degree of freedom.
They exclude uncertainty in the reference and the historical control.

| Measure | 1209 | Control | Boot 1 | Boot 2 | Trial mean ± 95% | Δ control | Δ 1209 | Δ 1209 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K tok/s | 5,844.37 | 5,020.75 | 5,066.52 | 5,055.20 | 5,060.86 ± 71.95 | +40.11 | −783.52 | −13.41% |
| 32K tok/s | 10,431.55 | 10,402.53 | 10,294.37 | 10,420.72 | 10,357.55 ± 802.76 | −44.99 | −74.01 | −0.71% |
| 64K tok/s | 10,589.95 | 10,696.68 | 10,730.16 | 10,555.20 | 10,642.68 ± 1,111.54 | −54.00 | +52.74 | +0.50% |
| 128K tok/s | 10,630.93 | 10,852.85 | 10,832.95 | 10,825.88 | 10,829.42 ± 44.89 | −23.44 | +198.49 | +1.87% |
| cold prefix ms | 3,059.00 | 3,067.50 | 3,077.00 | 3,062.00 | 3,069.50 ± 95.30 | +2.00 | +10.50 | +0.34% |
| warm prefix ms | 213.00 | 150.00 | 151.00 | 150.00 | 150.50 ± 6.35 | +0.50 | −62.50 | −29.34% |

The client measured the following time to first token in milliseconds at nominal 2K.

| Source | Sample 1 | Sample 2 | Sample 3 |
|---|---:|---:|---:|
| 1209 | 342.5 | 341.9 | 342.4 |
| Control 1 | 397.5 | 398.5 | 398.1 |
| Control 2 | 396.7 | 400.2 | 399.1 |
| Trial 1 | 397.1 | 391.0 | 396.2 |
| Trial 2 | 396.2 | 394.9 | 395.8 |

The trial mean is 395.20 ms and the median 396.00 ms.
The control averaged 398.35 ms. The gap against the 1209 mean
is 52.93 ms. Each trial request had 2,000 prompt tokens.
The first 1209 prompt had one additional token. All four sizes have
the [same actual counts as the earlier trial](joint.md#prompt-lengths-and-observed-latency).
For each request, divide its token count by the client time to first
token, then average the three rates for each boot. The suites here are quality, prefill and prefix.
The 1209 release suite also ran decode, sampled and admission.

Both boots passed all five quality tests and matched the control for
136 six-token generation requests, including 816 generated tokens,
chosen scores, top-five scores and 36 advanced prefix hits. The cold
sweep from 1 through 1,048,575 prompt tokens plus one generated token
matched on all 62 probes and four warmups. At maximum context the
first tokens took 102.70 and 102.98 seconds.
The exact-length probes use different token IDs from Sonar filler.
These checks establish agreement on the tested inputs. They do not
establish general task accuracy. Minimum available memory was
14.90 GiB. Neither boot discarded any samples or reported
swap growth or thermal slowdown.

## What the earlier trace can explain

The [earlier diagnostic](delays.md) measured the foreground stream
with the original 1,280-column groups. Averages over six fixed
2,000-token probes and four ranks break down the 163.39 ms expert
chain as follows.

| Foreground interval | ms |
|---|---:|
| Gate and up projections with activation | 69.53 |
| Down projection, local combination and overlap | 61.72 |
| Final wait for the column exchanges | 25.38 |
| Other expert exchange waits | 6.76 |

The two rows with waits include assembly and peer skew. Computation can
overlap a side-stream transfer in the other intervals. The separate
attention kernel took 43.24 ms. These are measurements from a different
profile and input. There is no 1209 trace for comparison, and attributing
the 3.15 ms improvement to one of these intervals would require fresh
events. The size of the gap makes it unlikely that tuning just the
last exchange will be sufficient.

The next screen is the first expert projection. The local gate and up
matrices output 2 × 576 columns. Each of the nine 128-column tiles
gathers the same 5,120 FP8 input bytes per live route. For 20 encoder
layers with 2,000 rows and six live routes per row, the full gathers
request 20 × 2,000 × 6 × 5,120 × 9 = 11,059,200,000 bytes per rank.
Pairing adjacent output tiles and retaining the ninth as a single
tile would reduce nine gathers to five, a 4,915,200,000-byte reduction
in logical loads. This excludes scales, weight traffic and decoder work.
Cache reuse could already cover much of that traffic. The experiment
must also pay for the additional registers, shared memory and any
reduction in resident blocks. Preserve K order, scales, intermediate
rounding and routed slot order. Time the entire routed chain including
combination before another serving trial.
The earlier [mixed-height trial](pipeline.md) showed why saving
multiply-accumulates alone cannot predict a latency gain.

## Method

Base 85bcd933f6fcaddaeca67d70cdf350bdf134ea00 with
the [reuse profile](reuse.json). Trial b70f1bed632014bd8c30c70286b57e62afd337df.
Use the same [TP4 ring, pinned image and window procedure](service.md#reproduce-the-four-node-measurements).
Keep the 64 KiB kernel, 16,384-token batch, 16,192 prefill threshold,
32 sequences, 16.5 GiB KV cache, 2,560 replay, 1017 model, and the same
weights and arithmetic. Use 64-row expert tiles for the short path
and 128-row tiles at 8,192 rows and up. No timing instrumentation.

The pinned sparknet `should_exchange` tests all bytes in the send
tensor against `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES`. The TP4-ring
profile sets this to 2,097,152. For four contiguous BF16 peer slices
and n rows the byte count is `4 * ceil(n/4) * columns * 2`. For 2,000
rows, changing 1,280 columns to 512 changes each transfer from 5,120,000
to 2,048,000 bytes. Keep the 40 ordered 128-column projections, combine
six routed contributions in the same FP32 order, then add the shared
value and round once as before. Start each exchange after four projections
instead of ten. Both paths send the same number of logical bytes.
The new grouping applies to 1,536–2,048 rows only. A 2,560-row replay
can also reach the smaller width after one or more trims, so all prompt
sizes need measurement.

The test covers the grouping and transport together. A marker on first
use of each width records the result of the same eligibility check on
the actual send and receive tensors. It does not time the network
or count per-request calls. All four ranks reported eligibility at
1,744 rows and 512 columns (1,785,856 bytes) and ineligibility at
2,560 rows and 1,280 columns (6,553,600 bytes).

After the normal doctor and diff checks on both clean DGX checkouts,
run the existing [CPU tests](flow.md#reproduction) and the additional
checks below on DGX4. These use the same r21 image on CPU, with no GPU.

```sh
E=experiments/2026-12-13-c82-cold-prefill
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
M=packages/spark_ds41/spark_ds41
docker run --rm --network none -v "$PWD/$E:/trial:ro" -v "$PWD/$M:/code/spark_ds41:ro" --entrypoint sh "$image" -ec '
export PYTHONPATH="/code:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
export SPARK_COLD_VARIANT=wide+mid+mask+stay+line+move+edge+bands+tall
cd /trial
python3 -B test_tall.py
python3 -B test_wave.py
export SPARK_COLD_VARIANT="$SPARK_COLD_VARIANT+wave"
python3 -B test_wave.py
python3 -B test_tall.py
'
```

All 49 CPU tests passed. Both transfer plans also passed 13
CPU shapes each, including local and remote data,
tail padding and projection order. CUDA and vLLM extension import
warnings in this CPU invocation did not affect the checks.

Open the window with note `c82-span` on the original production checkout.
Use the published trial revision on all four nodes and `profile="$E/wave.json"`.
The two labels are `wave1` and `wave2`. After each fresh boot verify the
revision, digest and live doctor, then run the following in order
with the same Sonar revision as 1209. Use the actual window ID for
each experiment. The comparison exit code is retained for review.

```sh
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
bin/spark --cluster-config "$profile" bench --suites quality,prefill,prefix \
  --prefill-text filler --prefill-sizes 2048,32768,65536,131072 \
  --prefill-repeats 3 --prefix-tokens 32768 --seed 0 --compare "$ref" --output "$R/$label"
python3 -I -B -u "$E/verify.py" "$R/$label-exact" "$O/base2-exact"
python3 -B -I -u "$W/$E/range_exact.py" "$label" "$window" > "$R/$label.range" 2> "$R/$label.err"
# From the record commit
python3 -B "$E/check_wave.py"
```

## Restoration

Window `dgx1-1797177475` ran from 15:57:55 to 16:24:55 UTC.
Use the [coordinated restoration commands](service.md#reproduce-the-four-node-measurements)
with the final profile `$E/wave.json`. All four clean nodes returned to
55e1e3c915fc5e3fe674e75171d0998b6421224d and the original 1209 image
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
After the controller released the hold, health returned HTTP 200 and
the two original model names advertised 1,048,576 tokens. Live doctor
matched with the existing weight-shard fragmentation advisory on two
nodes. The trial also had a warning for the experiment environment
variable. No maintenance was performed.
