# Drop expired decoder query outputs before attention

**Decision.** Retain this calculation reduction on the 2,560-token
experimental path. Leave candidate-82 unchanged. Both starts took
the new path and matched the control's tested output. The nominal 2K
rate is 0.35% above the padded control. The change saves 1.38 ms
against that control and is within 0.17 ms of the [earlier best at
2K](wave.md). There is no demonstrated timing improvement at 2K.
The remaining 53.10 ms to 1209 calls for a different change.

The two-boot 32K mean is 0.07% above 1209 with one boot below it.
Treat that as a tie. Both starts exceeded 1209 at 64K and 128K.
The 64K mean fell 0.48% against the previous padded control.
Warm prefix stayed faster than 1209 on both starts. Cold prefix
averaged 2.5 ms slower than 1209. These small differences against
earlier runs are well within the uncertainty of a two-boot comparison.

## Work removed

At one complete single-request prefill, keep the full input for the
query latent, K/V writes and sparse index selection. Project the live
suffix through WQ-B and rotate using that suffix's absolute positions.
Take the same slice of the original local and indexed metadata, including
the source layer's existing index offset. Only those outputs go to
attention, WO, the residual update, shared FFN and expert dispatch.
Move the retained residual rows into their next partition once before the
feed-forward layer. The previously tested [expert mask](lengths.md) already
suppressed the expired routes. Do not count those savings a second time.

This uses the existing 128-token dependency window with a 2,560-token
replay cap on the 40-layer checkpoint. The guarded path requires four
unreduced sequence partitions and at least 512 live queries using the
extend kernel. It excludes mixed batches, recovery, active loops, LoRA
and required auxiliary taps. The model's draft inputs at layers 37–39
remain protected. Layers 20 and 36–39 use the original query path.

For a 2,000-token input the planned reduction over layers 21–35
telescopes from 2,000 to 512, or 1,488 fewer query outputs. For 2,560
tokens layer 21 already takes 2,432 rows, so the reduction is 1,920.
These are schedule counts. The first-use log on all eight rank/boot
combinations confirmed layer 21 going from 2,432 to 2,304. This marker
checks activation and does not count every later kernel invocation.

## Two fresh starts

[Every sample](suffix_service.json) uses the recorded 1209 Sonar client
and the same filler, sizes, seed and repeat counts. The comparison
runs quality, prefill and prefix. For each size take three actual token
counts divided by the corresponding client times to first token, then
average the three rates for each boot. The two-sided 95% Student
intervals here and below describe the two boot means with one degree
of freedom. They exclude uncertainty of the historical control and
reference. Keep all samples. Higher throughput and lower latency win.
The [padded control](compact.md) ran in a separate window. Both
configurations keep the original padded expert scratch.

| Measure | 1209 | Control | Boot 1 | Boot 2 | Trial mean ± 95% | Δ control | Δ 1209 | Δ 1209 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K tok/s | 5,844.37 | 5,041.06 | 5,052.28 | 5,065.16 | 5,058.72 ± 81.85 | +17.66 | −785.65 | −13.44% |
| 32K tok/s | 10,431.55 | 10,403.08 | 10,427.04 | 10,449.68 | 10,438.36 ± 143.85 | +35.27 | +6.80 | +0.07% |
| 64K tok/s | 10,589.95 | 10,784.59 | 10,724.73 | 10,740.66 | 10,732.69 ± 101.20 | −51.89 | +142.75 | +1.35% |
| 128K tok/s | 10,630.93 | 10,837.05 | 10,903.85 | 10,865.35 | 10,884.60 ± 244.63 | +47.55 | +253.67 | +2.39% |
| cold prefix ms | 3,059.00 | 3,088.00 | 3,068.00 | 3,055.00 | 3,061.50 ± 82.59 | −26.50 | +2.50 | +0.08% |
| warm prefix ms | 213.00 | 147.50 | 146.00 | 152.00 | 149.00 ± 38.12 | +1.50 | −64.00 | −30.05% |

Client time to first token in milliseconds on the nominal 2K prompts.

| Source | Sample 1 | Sample 2 | Sample 3 |
|---|---:|---:|---:|
| 1209 | 342.5 | 341.9 | 342.4 |
| Control 1 | 394.4 | 399.5 | 396.2 |
| Control 2 | 397.6 | 397.8 | 395.0 |
| Suffix 1 | 396.2 | 393.9 | 397.5 |
| Suffix 2 | 393.1 | 398.0 | 393.5 |

The trial averaged 395.37 ms with a median of 395.05 ms.
The control averaged 396.75 ms. The gap to 1209 is
53.10 ms. All six trial prompts measured 2,000 tokens.
1209 used 2,001, 2,000 and 2,000. See [prompt counts](joint.md#prompt-lengths-and-observed-latency).
Both Sonar comparisons exited 1 for 2K throughput. Minimum available
memory was 14.97 GiB across the four nodes. There were no
discarded samples, swap growth or thermal slowdown during Sonar.

## Output agreement and exact lengths

Each boot passed five quality cases and compared 17 lengths on new,
repeated, branched and separately uncached prompts. Each length
generated 8 + 8 + 4 + 4 tokens. Both starts together matched 136
responses and 816 generated tokens with all chosen and top-five log
probabilities. The suite counted 36 cache hits beyond the replay floor.

The cold sweep matched both warmups and 31 timed lengths on each boot.
The last prompt plus one generated token fills the 1,048,576-token
limit. A distinct cache salt and zero cached tokens are required for
each request. These are server times to first token in milliseconds
on deterministic token IDs. They have different content from Sonar
filler and no 1209 sweep baseline. Exact agreement on these inputs
does not establish general model accuracy.

| Prompt tokens | Control mean | Boot 1 | Boot 2 | Mean ± 95% | Δ ms | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47.28 | 47.85 | 47.91 | 47.88 ± 0.37 | +0.60 | +1.26% |
| 2 | 44.38 | 43.98 | 44.61 | 44.29 ± 3.96 | −0.09 | −0.20% |
| 4 | 45.53 | 45.66 | 45.20 | 45.43 ± 2.94 | −0.10 | −0.21% |
| 8 | 50.64 | 50.34 | 51.61 | 50.98 ± 8.06 | +0.33 | +0.66% |
| 16 | 59.10 | 59.72 | 59.65 | 59.69 ± 0.46 | +0.58 | +0.99% |
| 32 | 72.48 | 73.39 | 72.74 | 73.06 ± 4.13 | +0.58 | +0.79% |
| 64 | 90.60 | 91.31 | 92.25 | 91.78 ± 5.98 | +1.18 | +1.30% |
| 127 | 117.62 | 117.01 | 117.67 | 117.34 ± 4.25 | −0.28 | −0.24% |
| 128 | 116.63 | 118.91 | 117.29 | 118.10 ± 10.25 | +1.47 | +1.26% |
| 129 | 120.28 | 121.37 | 120.31 | 120.84 ± 6.69 | +0.56 | +0.47% |
| 218 | 155.94 | 155.85 | 156.12 | 155.99 ± 1.70 | +0.05 | +0.03% |
| 219 | 151.49 | 152.16 | 152.89 | 152.52 ± 4.64 | +1.03 | +0.68% |
| 256 | 159.86 | 161.46 | 160.65 | 161.06 ± 5.16 | +1.19 | +0.75% |
| 512 | 218.36 | 219.15 | 221.53 | 220.34 ± 15.13 | +1.98 | +0.91% |
| 513 | 216.60 | 217.02 | 216.86 | 216.94 ± 1.06 | +0.34 | +0.16% |
| 1,024 | 287.14 | 287.63 | 291.10 | 289.36 ± 22.05 | +2.22 | +0.77% |
| 2,048 | 386.40 | 384.59 | 384.71 | 384.65 ± 0.76 | −1.75 | −0.45% |
| 2,559 | 437.22 | 432.83 | 432.14 | 432.48 ± 4.40 | −4.74 | −1.08% |
| 2,560 | 436.60 | 431.89 | 434.28 | 433.09 ± 15.17 | −3.51 | −0.80% |
| 2,561 | 473.47 | 448.89 | 449.24 | 449.06 ± 2.26 | −24.40 | −5.15% |
| 4,096 | 606.20 | 601.41 | 602.62 | 602.01 ± 7.68 | −4.18 | −0.69% |
| 8,192 | 961.16 | 957.65 | 959.31 | 958.48 ± 10.53 | −2.68 | −0.28% |
| 16,192 | 1,620.46 | 1,619.25 | 1,617.27 | 1,618.26 ± 12.59 | −2.20 | −0.14% |
| 16,193 | 1,886.63 | 1,897.54 | 1,894.89 | 1,896.21 ± 16.85 | +9.58 | +0.51% |
| 16,384 | 1,958.10 | 2,003.64 | 2,005.62 | 2,004.63 ± 12.60 | +46.53 | +2.38% |
| 32,768 | 3,402.28 | 3,411.44 | 3,410.68 | 3,411.06 ± 4.79 | +8.78 | +0.26% |
| 65,536 | 6,442.39 | 6,325.17 | 6,443.17 | 6,384.17 ± 749.68 | −58.22 | −0.90% |
| 131,072 | 12,076.07 | 12,119.61 | 12,094.81 | 12,107.21 ± 157.53 | +31.14 | +0.26% |
| 262,144 | 24,166.28 | 24,184.31 | 24,346.13 | 24,265.22 ± 1,028.06 | +98.94 | +0.41% |
| 524,288 | 49,058.06 | 49,128.81 | 49,375.16 | 49,251.99 ± 1,565.13 | +193.92 | +0.40% |
| 1,048,575 | 102,694.26 | 102,413.69 | 103,141.05 | 102,777.37 ± 4,621.00 | +83.11 | +0.08% |

## Reproduction

Base 33aaa32ee489b8e4343ec285e901cf88d236cfef. Trial 9e93e35a5ce1ba24353cdfe68cef132162e42932.
Follow the [original group protocol](service.md#reproduce-the-four-node-measurements)
and [control commands](compact.md) on the same TP4 ring with the r21
image, 64 KiB kernel, 16,384 batched tokens, 16,192 prefill threshold,
32 sequences and 16.5 GiB KV cache. Use the suffix profile and no
memory sampler. The original window was dgx1-1797187219.
After every reservation check, review the stop, sync and start plans
before applying any. A repeat boot uses the same revision.

~~~sh
E=experiments/2026-12-13-c82-cold-prefill
M=packages/spark_ds41/spark_ds41
rev=9e93e35a5ce1ba24353cdfe68cef132162e42932
profile="$E/suffix.json"
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
bin/spark doctor
bin/spark --cluster-config "$profile" doctor
git diff --check e147362dc33..HEAD
docker run --rm --network none -v "$PWD/$E:/trial/$E:ro" \
  -v "$PWD/$M/model:/trial/$M/model:ro" --entrypoint python3 "$image" \
  -B -m pytest -p no:cacheprovider -q "/trial/$E/test_depth.py" "/trial/$E/test_suffix.py"
# On each fresh boot use label=suffix1 then suffix2
bin/spark --cluster-config "$profile" doctor --live
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
bin/spark --cluster-config "$profile" bench --suites quality,prefill,prefix \
  --prefill-text filler --prefill-sizes 2048,32768,65536,131072 \
  --prefill-repeats 3 --prefix-tokens 32768 --seed 0 --compare "$ref" --output "$R/$label"
# Read the comparison exit before continuing
python3 -I -B -u "$E/verify.py" "$R/$label-exact" "$O/base2-exact"
for node in dgx1 dgx2 dgx3 dgx4; do
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'CED query suffix ' | sed -E 's/^.*CED query suffix //'" > "$R/$label-$node.tall"
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'CED column exchange active ' | sed -E 's/^.*CED column exchange active //'" > "$R/$label-$node.activated"
done
bin/spark --cluster-config "$profile" doctor --live
python3 -B -I -u "$W/$E/range_exact.py" "$label" "$window" > "$R/$label.range" 2> "$R/$label.err"
# From the evidence commit
python3 -B "$E/check_suffix_service.py"
~~~

The CPU suite passed all 74 tests. It exercises deferred and immediate
query projection, index offsets, lookup positions, exact row ownership
and padding. The first log query on the repeat boot preceded the first
eligible request. It was repeated once that request completed.

The coordinated group stopped after the repeat sweep. The same
reservation continued for an isolated expert launch measurement.
See the [submission record](submission.md) for the next trial and
restoration details.
