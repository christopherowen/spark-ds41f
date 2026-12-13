# TP4 serving results at 2,560 replay rows

**Result.** Keep the short column path as the working comparison for
further optimization. It achieved 5,036 tokens/s at nominal 2K with a
143.5 ms warm prefix. It still needs to remove 54.9 ms from a 2,000-token
request to match the 1209 rate. At 31,798 / 63,584 / 127,154 tokens the
corresponding gaps are 124.1 / 119.4 / 139.3 ms. These are latency
equivalents from the mean rates. They are separate from the measured
prefix TTFTs.

Two-buffer attention had the best mean of the four trials at 32K,
64K and 128K. The difference at 64K is under one token/s. Combining
the two ideas retained most of the short-input gain. Its 2K, 64K and
128K means all fell below short columns alone. At 32K the combined
mean exceeded short columns alone by just 0.19 tokens/s. The means
do not establish a causal interaction. The repeated local and serving
losses for long column groups do justify dropping that version.

All eight boots passed 5/5 quality checks and all 544 comparisons against
the saved 2,560-token reference (3,264 generated IDs, selected log
probabilities and top-five lists, 144 advanced cache hits). All 248 exact-length requests and 16 warmups matched the saved score
fingerprints. No swap
growth, thermal slowdown or discarded samples occurred. The lowest
reported available memory was 14.64 GiB. Separate live checks recommended
weight shard defragmentation on two nodes and reported the intended
experiment variable. No maintenance was performed.

These results apply to the diagnostic branch only. No released or
candidate default changed. The 1209 cold targets remain open.

## Current target

The owner selected [1209 TP4](../../manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json)
as the target during the combined trial. Score every arm directly against
that immutable record. The original CLI comparison in the first seven
runs used 1126. Its raw failure messages are retained with each run.
The last run uses 1209 in the CLI too. Qualification here means reaching
the recorded mean at **each** size and preserving the prefix timing and
exact outputs. A CLI tolerance pass alone cannot establish that.

The target's pinned Sonar client is d430736ed3af6821bf131b711add441b155a8d68.
Both use filler, seed 0, three repetitions, one request at a time and
a 32,768-token prefix test. The first samples at the four
nominal sizes used 2,001 / 31,797 / 63,583 / 127,152 tokens for 1209
and 2,000 / 31,798 / 63,584 / 127,154 here. Individual repetitions
differ by up to two tokens. See [all per-request lengths](joint.md#prompt-lengths-and-observed-latency). Use the recorded prompt
tokens/s. The additional exact-length series uses token IDs and server
counters, so compare those timings only with the earlier exact series.
No released image was rerun for comparison. The previous replay value
in the 1209 code defaults to 128. All trials in this study use the full
2,560 replay. The configurations differ, so this comparison alone cannot isolate
the cost of any one change.

## Two-boot means against 1209

Columns are prompt tokens/s and percentage change from the 1209 mean. Higher is better. The last two columns give separate prefix latencies in milliseconds. Lower is better there.

| Run | 2K | 32K | 64K | 128K | Cold | Warm |
|---|---:|---:|---:|---:|---:|---:|
| 1209 | 5844.37 | 10431.55 | 10589.95 | 10630.93 | 3059.0 | 213.0 |
| Short columns | 5036.16 (-13.83%) | 10023.57 (-3.91%) | 10383.41 (-1.95%) | 10508.53 (-1.15%) | 3174.5 | 143.5 |
| Long columns | 4686.99 (-19.80%) | 9863.01 (-5.45%) | 10219.22 (-3.50%) | 10298.19 (-3.13%) | 3247.0 | 146.5 |
| Two buffers | 4667.52 (-20.14%) | 10055.69 (-3.60%) | 10383.96 (-1.95%) | 10562.86 (-0.64%) | 3170.5 | 148.0 |
| Both | 4996.90 (-14.50%) | 10023.76 (-3.91%) | 10315.55 (-2.59%) | 10449.10 (-1.71%) | 3188.0 | 147.5 |

## Every boot

The [sample record](service_comparison.json) keeps the timings, per-boot confidence intervals, cache observations, response comparisons and memory. Run `python3 -B experiments/2026-12-13-c82-cold-prefill/check_service.py` from the checkout to check them and print two-sided 95% t intervals as mean and half-width across the two boots (one degree of freedom). Two boots give an imprecise estimate, especially when the samples disagree.

| Boot | 2K | 32K | 64K | 128K | Cold ms | Warm ms | Min free GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| band1 | 5025.98 | 10045.81 | 10396.84 | 10493.73 | 3178 | 143 | 15.08 |
| band2 | 5046.33 | 10001.33 | 10369.98 | 10523.33 | 3171 | 144 | 15.33 |
| long1 | 4661.80 | 9851.73 | 10180.09 | 10265.17 | 3251 | 143 | 14.71 |
| long2 | 4712.18 | 9874.28 | 10258.36 | 10331.21 | 3243 | 150 | 15.02 |
| ahead1 | 4636.46 | 10015.38 | 10389.71 | 10532.86 | 3178 | 149 | 15.32 |
| ahead2 | 4698.58 | 10096.01 | 10378.21 | 10592.87 | 3163 | 147 | 15.36 |
| stack1 | 4999.61 | 10014.54 | 10336.80 | 10420.56 | 3204 | 151 | 14.64 |
| stack2 | 4994.19 | 10032.99 | 10294.30 | 10477.65 | 3172 | 144 | 15.33 |

## Exact input lengths

Each cell is mean server time to first token in milliseconds and its change against the two earlier pruned [spanB boots](lengths.md). Negative percentages are faster. This is a historical comparison. The ordering controls some drift between current trials. It cannot remove differences between windows. The checker prints paired differences by boot number. No adjustment for multiple comparisons was applied.

| Input tokens | spanB | Short columns | Long columns | Two buffers | Both |
|---:|---:|---:|---:|---:|---:|
| 1 | 46.92 | 47.81 (1.88%) | 47.98 (2.25%) | 47.37 (0.95%) | 47.89 (2.06%) |
| 2 | 44.29 | 44.34 (0.11%) | 44.82 (1.20%) | 44.69 (0.90%) | 45.58 (2.91%) |
| 4 | 56.01 | 45.10 (-19.47%) | 44.83 (-19.95%) | 44.95 (-19.74%) | 45.09 (-19.49%) |
| 8 | 51.23 | 49.72 (-2.96%) | 50.53 (-1.36%) | 50.39 (-1.65%) | 50.39 (-1.65%) |
| 16 | 69.11 | 59.43 (-14.00%) | 59.43 (-14.00%) | 59.65 (-13.68%) | 58.95 (-14.69%) |
| 32 | 73.41 | 73.72 (0.42%) | 72.60 (-1.10%) | 71.89 (-2.07%) | 73.25 (-0.22%) |
| 64 | 91.55 | 91.16 (-0.42%) | 90.74 (-0.88%) | 89.68 (-2.04%) | 91.59 (0.05%) |
| 127 | 116.44 | 119.07 (2.26%) | 115.81 (-0.54%) | 114.71 (-1.48%) | 118.72 (1.96%) |
| 128 | 116.31 | 117.61 (1.12%) | 116.45 (0.12%) | 115.13 (-1.01%) | 117.72 (1.22%) |
| 129 | 120.20 | 120.37 (0.14%) | 120.66 (0.38%) | 120.43 (0.19%) | 121.49 (1.07%) |
| 218 | 157.36 | 167.29 (6.31%) | 157.53 (0.11%) | 157.09 (-0.17%) | 160.21 (1.81%) |
| 219 | 153.30 | 151.61 (-1.10%) | 152.15 (-0.75%) | 151.34 (-1.28%) | 152.66 (-0.42%) |
| 256 | 161.17 | 160.56 (-0.38%) | 159.17 (-1.24%) | 158.45 (-1.69%) | 159.80 (-0.85%) |
| 512 | 218.47 | 218.43 (-0.02%) | 218.29 (-0.08%) | 217.83 (-0.29%) | 219.39 (0.42%) |
| 513 | 217.15 | 216.39 (-0.35%) | 215.00 (-0.99%) | 214.51 (-1.21%) | 218.73 (0.73%) |
| 1024 | 306.88 | 288.96 (-5.84%) | 287.39 (-6.35%) | 284.33 (-7.35%) | 290.88 (-5.21%) |
| 2048 | 418.53 | 389.72 (-6.88%) | 414.91 (-0.86%) | 415.78 (-0.66%) | 388.72 (-7.12%) |
| 2559 | 472.22 | 441.46 (-6.52%) | 469.05 (-0.67%) | 459.91 (-2.61%) | 441.88 (-6.43%) |
| 2560 | 472.00 | 439.50 (-6.89%) | 465.55 (-1.37%) | 470.50 (-0.32%) | 441.55 (-6.45%) |
| 2561 | 485.28 | 452.58 (-6.74%) | 479.68 (-1.15%) | 489.79 (0.93%) | 457.62 (-5.70%) |
| 4096 | 616.31 | 606.24 (-1.63%) | 609.50 (-1.11%) | 622.65 (1.03%) | 623.14 (1.11%) |
| 8192 | 1002.05 | 992.94 (-0.91%) | 1013.64 (1.16%) | 1009.62 (0.76%) | 994.78 (-0.73%) |
| 16192 | 1693.77 | 1676.49 (-1.02%) | 1715.39 (1.28%) | 1678.52 (-0.90%) | 1714.51 (1.22%) |
| 16193 | 1958.20 | 1951.78 (-0.33%) | 1970.81 (0.64%) | 1949.62 (-0.44%) | 1984.13 (1.32%) |
| 16384 | 2059.27 | 2037.35 (-1.06%) | 2045.68 (-0.66%) | 2004.14 (-2.68%) | 2025.16 (-1.66%) |
| 32768 | 3512.37 | 3544.13 (0.90%) | 3595.81 (2.38%) | 3489.24 (-0.66%) | 3529.47 (0.49%) |
| 65536 | 6615.53 | 6584.05 (-0.48%) | 6692.37 (1.16%) | 6508.86 (-1.61%) | 6637.58 (0.33%) |
| 131072 | 12686.34 | 12559.93 (-1.00%) | 12776.38 (0.71%) | 12526.14 (-1.26%) | 12572.71 (-0.90%) |
| 262144 | 25061.70 | 24880.33 (-0.72%) | 25389.26 (1.31%) | 24762.02 (-1.20%) | 25105.98 (0.18%) |
| 524288 | 51025.94 | 50891.32 (-0.26%) | 51771.69 (1.46%) | 50841.64 (-0.36%) | 51268.93 (0.48%) |
| 1048575 | 106394.70 | 106271.05 (-0.12%) | 107954.71 (1.47%) | 105648.07 (-0.70%) | 107056.48 (0.62%) |

## Reproduce the four-node measurements

Use the approved idle group and a clean, published checkout at
9a760d2e4400957d80eeb67e1fec934645e0eb25 for the controller and every rank.
The base is the same experiment through efcf5246e23f725521d8835d803944fc643b2ac7.
The two revisions differ by the [kernel trials](pipeline.md), active
only as specified by the profiles. No image, upstream revision, weight
or deployment default changed.

Each profile inherits the same 64 KiB TP4 ring, 32 sequences, 16,384
batched tokens, long prefill threshold 16,192 and 2,560-token CED.
Stock, weightless and looping aliases were enabled. The timing requests
use a single stock stream. The separate score checks also exercise
alternate histories. This is a latency study with concurrent capacity
held fixed, without a mixed-load throughput claim.

* `bands` uses short column exchange only at 1,536–3,072 rows.
* `longbands` uses wide groups at 8,192 rows and above.
* `ahead` uses the second raw buffer in indexed extend attention.
* `stack` tests the interaction of `bands` with `ahead`. Large groups
  regressed separately and were excluded.

Order was band1, long1, ahead1, ahead2, long2, band2, stack1 and
stack2. Every label means a new boot across the whole group. The first
six reverse order on the repeats. The last two test the combination.
The holder was `spark-lab: c82-span`, window `dgx1-1797165289`. As in
the [earlier run](lengths.md), use a fresh window token on a rerun.
Check all reservations and the live and shape plans before any apply.
Review the original production restore target first. The sync controller
has the trial revision published and checked out before the initial sync.

```sh
E=experiments/2026-12-13-c82-cold-prefill
R=$HOME/spark-lab/agents/quality-82-live/cold-2560
O=$HOME/spark-lab/agents/quality-82-live/ced-perf
W=$HOME/spark-lab/agents/quality-82-live/spark-ds41f
rev=9a760d2e4400957d80eeb67e1fec934645e0eb25
python3 scripts/lab.py window open --production-config config/cluster.json --note c82-span
# Per label with the matching arm, using the previous full group when idle
profile="$E/$arm.json"
bin/spark --cluster-config "$previous" cluster stop --parallel --apply
# First boot only, from the controller checkout
bin/spark --cluster-config "$profile" cluster sync --revision "$rev" --apply
bin/spark --cluster-config "$profile" cluster start --replace --apply
bin/spark --cluster-config "$profile" doctor --live
ref=manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json
# Historical first seven commands used this reference instead
if [ "$label" != stack2 ]; then
    ref=manifests/benchmarks/2026-11-26-spark-ds41f-1126-tp4.json
fi
bin/spark --cluster-config "$profile" bench --suites quality,prefill,prefix \
  --prefill-text filler --prefill-sizes 2048,32768,65536,131072 \
  --prefill-repeats 3 --prefix-tokens 32768 --seed 0 --compare "$ref" --output "$R/$label"
# Read the report for the expected comparison failure before continuing
python3 -I -B -u "$E/verify.py" "$R/$label-exact" "$O/base2-exact"
bin/spark --cluster-config "$profile" doctor --live
python3 -B -I -u "$W/$E/range_exact.py" "$label" "$window" > "$R/$label.range"
```

Record the deployment revision, image digest and available memory per
rank before the range run. The guard checks the holder and exact window
token between requests. Each length uses a new cache salt, no cache
hit, deterministic IDs, greedy decoding and the top five log probabilities.
Only the fingerprint is retained here. The exact-length test checks
one generated token, including the final token at the context limit.
It does not establish accuracy on all tasks or histories.

After the last range check, review the stop and restore plans and
verify the group remains idle. The original controller revision is
55e1e3c915fc5e3fe674e75171d0998b6421224d.

```sh
bin/spark --cluster-config "$E/stack.json" cluster stop --parallel --apply
bin/spark --cluster-config config/cluster.json cluster sync --revision 55e1e3c915fc5e3fe674e75171d0998b6421224d --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
```
