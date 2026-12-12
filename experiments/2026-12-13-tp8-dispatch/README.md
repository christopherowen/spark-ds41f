# TP8 switched all-reduce dispatch

**Proposed experiment on the original 1209 image.** No wheel changes or new dependencies.
The [candidate](candidate.json) overrides one environment variable on every rank.
Use the released `tp8-switched` profile as the control.

## Hypothesis

For 5,120 BF16 values per row, 16 rows occupy 163,840 bytes. The release's
1 MiB threshold admits up to 102 complete rows. Reducing the threshold to
160 KiB moves eligible larger decode reductions to rank-ordered reduce-scatter
and all-gather. Test whether less traffic at high concurrency outweighs the
extra collective launch. Watch for slower small batches near the crossover.
The independent exchange and all-gather size limits stay unchanged.

## Protocol

Start from the [1209 release](https://github.com/christopherowen/spark-ds41f/releases/tag/spark-ds41f-1209)
and add only this experiment. Use the same eight ranks, wiring, stock image,
weights, cache allocation, client revision and cooling policy in both arms.
Verify the node map, listener and deployment origin before any cluster operation.
The candidate inherits the stock listener. Use an isolated test network.

Publish the experiment commit on your deployment branch before syncing.
Use the same `origin` on every rank and set `set.deployment.repository` and
`set.deployment.branch` in the local `config/site.json` to that repository and
branch. The inherited default points to upstream main. Review the site shape
and select `tp8-switched` with `bin/spark site shape tp8-switched --apply`
on the test site before syncing so the remote checks use the same shape.
The candidate doctor can warn about the intentional dispatch threshold change.

Run the following from the head for each profile. Use the
[coordinated startup procedure](../../docs/setup.md#7-first-start) between
validation and measurement. Supply the actual local URL if the site changes it.

```sh
# Control
set -- --cluster-config config/cluster.json --shape tp8-switched
# For the candidate use this instead
# set -- --cluster-config experiments/2026-12-13-tp8-dispatch/candidate.json
bin/spark "$@" doctor
bin/spark "$@" cluster sync
# Review and apply the sync plan on the idle testbed before checking start.
bin/spark "$@" cluster start
# After coordinated startup on the selected profile
url=http://127.0.0.1:8000
python3 scripts/sonar_determinism.py "$url" --tokens 192 --long-lines 700 --wide
bin/spark "$@" bench --url "$url" --compare none \
  --suites quality,decode,prefill,prefix --concurrency 1,8,16,32 \
  --prefill-sizes 32768,262144 --prefill-text source
```

Use two independent candidate boots and the same-shape recorded reference pair.
If that workload has no reference, collect the missing control pair first.
Retain every receipt, including failures. Match token IDs and logprobs to the
control before interpreting speed. Compare all boot pairings at 32 streams,
reporting per-user and aggregate decode, TTFT, prefill, KV pressure, memory,
swap and temperatures. Keep the change only if the throughput gain exceeds
both repeat margins without a reproducible regression elsewhere. Reject any
determinism failure, request error or memory guard violation. Restore the
unmodified release profile on every rank.

## Decision

Pending native Sonar receipts on this exact control and candidate. No promotion.
