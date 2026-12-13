# Decoder work and bandwidth at 2,560 replay rows

Follow the [original experiment](README.md) at cdf2a54f585. These are
independent diagnostic profiles on 8075d44ac9e8be3628d301aa8d5276fddfe7cbfb.
Each inherits edgevec's full 2,560 replay, 16,384 batched tokens,
16,192 long-prefill threshold, 32 sequences, 1017 model, r21 image and
unchanged 64 KiB four-node ring. Use al1 and al2 for the same replay
geometry and the existing 1126 manifest for the release target.
The comparison never boots a released build for measurement.

**Outcome.** No new serving winner. The 2K routed projection and
combine intervals account for 51.0% of the measured model time.
The small gains in the independent routing trial left 92.5 ms to
recover at 2K. The wider projection trial reached 10,447 tok/s at
128K, still 1.79% behind 1126. Both passed exact comparisons.
The seven pinned RIPAL results were unchanged on the wider tile.

## Reproduction

After checking every reservation, open with
`python3 scripts/lab.py window open --production-config config/cluster.json --note c82-flow`
on the original production checkout. Follow [the serving commands](README.md#method)
after reviewing each plan. Fetch and check out the exact revision in a
separate clean controller, use it for the first sync and take the
production group down together. Boot successive profiles using
`cluster start --replace --apply` on all ranks after the previous run
has finished and the group is idle. No deployment sync between
profiles at the same revision. For the independent CPU checks mount
the whole package model directory read-only in the pytest command so
the test can load the exact routing expression. All 48 tests passed.

* `live` drops routed experts only for the prefix about to be removed
  before the next layer. All KV writes and all query inputs keep
  their original widths. Layer 20, auxiliary outputs and the entire
  last window are preserved. The next layer's input includes all its
  original guard rows. Eligibility remains limited to one final
  prefill. The CPU test checks each eligible width from 513 to 2,560,
  each affected layer, protected taps and disabled controls.
* `wo` changes the decoder output exchange only, leaving the full
  previous expert computation in place. Reuse the encoder WO-A exchange
  and run WO-B locally for the original rank-ordered partials. The
  activation quantization already exists in WO-A. This changes where
  the projection is performed and adds three peer WO-B matrices per
  decoder layer. Twenty layers × three × (5,120 × 2,048 weights and
  160 × 64 scale bytes) implies 600.59 MiB per rank before any
  workspace or packing differences. The observed SP minimum is 219,
  so the final 128-row layer stays replicated. With a partitioned
  layer 20, 26,752 SP rows at full width × 3/4 remote × 10,240 or
  2,112 bytes gives 205,455,360 or 42,375,168 bytes per rank. At
  2,000 rows those counts are 193,781,760 and 39,967,488. These
  are logical payloads and exclude protocol and topology overhead.
* `stages` uses the original edgevec algorithms. Insert events on
  the foreground CUDA stream plus host timestamps at each boundary.
  Sync once at the end of the final prefill, then log per-rank
  durations. Timing overhead makes this a diagnostic only.

## Serving measurements

Use `routed1`, `routed2` for `live` and `exchange1`, `exchange2` for
`wo`. Use the original short screen for each fresh boot, with
`suites=quality,prefill,prefix`, `sizes=2048,32768` and `n=3`. Use
`check=routed1check` and `check=exchange1check` for the extra calls
to verify.py on the first boot of each. [Numeric record](flow.json)
includes every measured request and each boot's reported interval.

| Boot | 2K tok/s | 32K tok/s | Cold ms | Warm ms | Min GiB |
|---|---:|---:|---:|---:|---:|
| al1 and al2 mean | 4615 | 9976 | 3208.5 | 145.5 | 14.59 minimum |
| routed1 | 4632 | 10030 | 3211 | 144 | 15.31 |
| routed2 | 4674 | 10034 | 3181 | 144 | 15.33 |
| exchange1 | 4649 | 9750 | 3192 | 151 | 14.64 |
| exchange2 | 4632 | 9938 | 3209 | 152 | 14.80 |
| 1126 recorded | 5928 | 10237 | 3106 | 203 | 13.85 |

All four passed five quality cases and returned failure for 2K
throughput vs 1126. Both first boots matched the saved 2,560-token
control on 68 requests, 408 generated IDs and all chosen and top-five
log probabilities, with 18 advanced cache hits each. During routed1
the sink reported a few flagged draft rows and clipped speculation.
No mismatch or failed completion resulted. The synthetic checks do
not establish full RIPAL accuracy. No swap growth, thermal slowdown or
discarded samples.

The extra masked prefix is at most 128 rows per affected layer. The routing change averaged +0.83% at 2K and +0.57% at 32K vs the
preceding two edgevec boots. Those changes are small compared with
measurement variation and the runs were not interleaved by boot.
The WO exchange averaged −1.32% at 32K with a 5.2% interval for
exchange1. Both warm results were slower than the routed pair.
Neither experiment clears the 1126 target. Leave both out of release.
A later [full context comparison](lengths.md) verifies the skipped
expert tiles. Retain the routing change in the optimized per-layer
experiment. Reproduce the original controls at the revisions above.

## Packed attention to WO-A

After exchange2 stop all four nodes. Use the same isolated GPU command
as [the kernel measurements](README.md#kernel-measurements), replacing
the script with `python3 -B -u /trial/compact.py` (pack1) then
`python3 -B -u /trial/compact.py graph` (pack2), from scratch checkout
792057fe9b0d2a62effe2710204082811ef78caf. The two forms of extend both
use the same 16-coordinate scale reuse. The compact form stores the
existing E4M3 values plus a UE8M0 byte per 32 coordinates. Expand
inside the WO-A tile before the existing BF16 MMA, preserving four
ordered FP32 shards and the output quantizer. This changes the
intermediate from 16,384 to 8,448 bytes per row. Test both 96 × 64
and 64 × 128 tiles with K = 64. Use 16 heads, two groups, K = 4,096
per group, 1,024 outputs per group. No changes to the scheduler.

[All 18 cases](packed.json) matched the original reconstructed BF16
bits and WO-A output values and scales before and after timing.
Ten alternating events per case measure the whole operation in µs.
Only the eager test also times the boundary. Peak PyTorch allocation
was 1,190,159,360 bytes. At 2,560 rows with index pages of 128, the
MLA median moved from 1,927.23 to 1,915.93 µs, while WO-A went from
603.15 to 819.26 µs. Each WO-A column tile expands its input again.
Compact at the original tile cost 5.64–10.25% eager and 5.93–7.85%
captured. The wider compact tile also lost to its BF16 control in
every case. Reject compression here.

The paired BF16 control with 128 columns improved 16,192 rows by
2.05% eager and 2.85% captured, with 0.75–1.29% gains at 2,560.
At 513 rows it cost 3.46–6.68% and the 2,000-row results were mixed.
These are isolated kernel results, excluding communication and WO-B.

## Where the time goes

After the isolated tests start the `stages` profile at 8075d44ac9e
on all ranks. Use `label=parts1`, then repeat at `label=parts2`.
Use `suites=prefill`, `sizes=2048,4096,32768,131072` and `n=1`.
Capture before each replacement, with stage_summary.py at 2504032579b
or 49cbb59afa4, identical on both.

```sh
for node in dgx1 dgx2 dgx3 dgx4; do
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'C82STAGE ' | sed -E 's/^.*C82STAGE //'" > "$R/$label-$node.events"
done
python3 -B "$W/$E/stage_summary.py" "$R" "$label"
```

[Per-rank sums](phases.json) include CUDA and host times in ms for
each boot. The original 1,280 layer records stay on the controller.
Average CUDA event intervals across the four ranks and two boots.
These intervals are on the foreground stream. Each includes work or
waits visible up to the next recorded boundary. They cannot separate
overlapped kernels or directly measure link utilization. Host submission
can wait on earlier kernels, particularly at the encoder boundary.
Adding it to device time would double-count waits.

Count the final prefill chunk only. Rows are the size at entry,
before replay selection. The two large final chunks 13,810 and
15,607 correspond to the 128K and 32K requests respectively. Earlier
encoder-only chunks are outside these numbers. Decoder rows then
shrink by layer. Do not compare these timings as full request rates.

| Entry rows | Layers | Total | Routed gate + down | Combine + exchange | WO | Attention front | MLA | FFN prep | Move + tails | Other |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | Encoder | 226.06 | 76.56 | 39.88 | 31.97 | 17.68 | 24.56 | 16.88 | 0.06 | 18.48 |
| 2,000 | Decoder | 180.25 | 63.98 | 26.75 | 28.69 | 13.44 | 18.70 | 12.18 | 7.45 | 9.06 |
| 3,987 | Encoder | 395.64 | 120.53 | 72.19 | 53.41 | 30.31 | 52.27 | 29.93 | 0.07 | 36.93 |
| 3,987 | Decoder | 209.35 | 64.27 | 31.29 | 33.29 | 15.24 | 21.21 | 12.68 | 18.68 | 12.69 |
| 13,810 | Encoder | 1263.90 | 335.20 | 230.77 | 143.76 | 122.74 | 197.44 | 106.89 | 0.06 | 127.04 |
| 13,810 | Decoder | 213.87 | 65.92 | 28.61 | 31.74 | 21.21 | 21.16 | 14.00 | 19.44 | 11.79 |
| 15,607 | Encoder | 1398.37 | 377.62 | 261.05 | 162.93 | 113.75 | 221.22 | 118.09 | 0.07 | 143.63 |
| 15,607 | Decoder | 207.72 | 65.26 | 28.79 | 31.58 | 17.91 | 20.86 | 12.54 | 18.84 | 11.94 |

* Encoder covers 0–19, decoder covers 20–39. WO includes WO-A, WO-B
  and their output communication. Attention front includes projections,
  KV and index work up to the sparse call. Other is the pre and post
  mHC intervals, including Engram where applicable.
* FFN prep combines input exchange, work before routing and dispatch.
  The combine interval starts after the routed down projection and
  ends when the FFN has returned, including any waits and shared work.
  Move + tails includes repartition, global boundary preparation, GLP,
  auxiliary outputs and bookkeeping.
* At 2,000 rows projections and combine together consumed 207.17 ms
  of 406.31 ms (51.0%). At 15,607 rows those same intervals consumed
  638.67 ms of 1,398.37 ms in the encoder alone. The 2K decoder's
  entire move + tails interval was 7.45 ms. The gap to 1126 at 2K
  is roughly 96 ms, so optimizing metadata alone cannot close it.

## Follow-up on the positive BF16 control

After parts2, stop the idle group and sync all four ranks to
49cbb59afa4e07f76f15b257929360cafe8ddafd from the clean controller.
Use `wo128`, labels `bfproj1` and `bfproj2`, two fresh starts.
Use `suites=quality,prefill,prefix`, `sizes=2048,32768,65536,131072`
and `n=3`. Use `check=bfproj1check` and `check=bfproj2check` for the
two exact comparisons. All four ranks on both boots reported use
of the 64 × 128 × 64 kernel during warmup (3,488 rows).

This profile mounts one extra file, tilelang/wo.py. For group count 2,
2,048 output columns and K = 4,096, use 128 output columns per tile
only when the projection receives 2,560 or more rows. Keep 64 columns
below that. Use the original BF16 representation and four FP32 shards
everywhere. The diagnostic has no compressed handoff, causal routing
change, decoder WO-B replication or active stage tracing.

Rates are prompt tokens/s. The last column is mean request time less
the time for the actual prompt length at the recorded 1126 rate,
in ms. The edgevec control uses al1 and al2 from the earlier round.
2K is a negative control because it stays on the original tile.

| Requested | bfproj1 | bfproj2 | Mean | vs edgevec | vs 1126 | Gap ms |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 4562.90 | 4622.50 | 4592.70 | -0.47% | -22.52% | 98.10 |
| 32K | 10004.33 | 9989.03 | 9996.68 | +0.21% | -2.35% | 74.83 |
| 64K | 10340.39 | 10352.62 | 10346.50 | +0.07% | -1.72% | 105.84 |
| 128K | 10468.32 | 10426.53 | 10447.42 | -0.07% | -1.79% | 218.21 |

Prefix cold and warm took 3,208 and 151 ms on the first boot,
3,221 and 151 ms on the second. Minimum available memory was 15.19
and 15.36 GiB. No thermal slowdown, swap growth or discarded sample.
The 32K changes are smaller than each boot's reported interval.
The largest size did not improve on average. Neither boot met the
2K performance gate. Both passed 5/5 quality and 68/68 comparisons
with 18 advanced cache hits, matching 816 generated tokens and scores
over the two boots. Reject the extra kernel and its dispatch change.
No candidate-82 files or defaults were changed.

Run `python3 -B "$E/check_flow.py"` on the evidence commit to verify
the sample counts, kernel medians and exact results and repeat the
arithmetic in this record.

For the last quality pass repeat the [local RIPAL instructions](README.md#local-ripal-check)
with `label=bfproj2`. The seven prompts ranged from 76,880 to 104,367
tokens. The verifier compared every generated token with r20, using
the same 2,560-token reconstruction policy. All 5,115 IDs and their
scores matched, maximum absolute difference zero. All seven outputs
were well formed. Only tasks 1 and 9 were fully correct. The other
five had the same word edits as before. The grader exited 1 for the
remaining task errors. The numeric summary in flow.json omits all
private text. No external API requests were used.

## Decision and restoration

Retain the evidence on the experiment branch. These trials alone
do not qualify a release change. The 2K gap is larger than the entire
decoder WO and repartition intervals together. In future expert work,
measure the down projection, combine and exchange together and
charge all redundant tiles, address generation and synchronization.
The experiment with two-dimensional tiles shows why reducing a
temporary's working set alone is insufficient.

After the final score, check idle state and reservations, stop the
four-node group together, sync the original revision and use the
[restoration commands](README.md#restoration).
The controller returned all nodes to 55e1e3c915fc5e3fe674e75171d0998b6421224d,
1209 image `sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
The original service was ready in 77.5 s. The controller reported
two new kernel cache files per rank during startup. The live doctor
passed and the window closed at 11:24:49 UTC on December 13, 2026.
The independent check verified all four revisions, running images,
clean checkouts, no hold, HTTP 200 on health and both public models
at 1,048,576 tokens. The existing weight-fragmentation advisory on
dgx2 and dgx3 remained. No weights were modified.

The evidence check passed on the scratch DGX at 7ee10ba4474.
No upstream patch series changed. The scratch checkout had no
prepared build context. These tests used the pinned images and
read-only overlays without a new image build.
