# What the shared expert timer measures

This is an offline review of the TP1 timing records at `4eda26e40d821c804bf33d0c00278216ffac085e`, based on `35219781cc47`. The control and treatment used the r2 image, 5,903 slots and a copy limit of 30. The variable is the sparse attention schedule at five and six rows. The new measurement arms start from candidate `180101ae333` and use r7. No new boots, memory measurements or service results. The historical runs, errors and commands remain with the records.

**The earlier 83% figure locates a change between two markers. It does not locate 83% of a service loss.** The same layer pattern almost vanishes at the first routed launch marker. Some time is moving between overlapping phases. The records still show a cost through that marker and cannot distinguish slower shared kernels from delays in issuing or starting them.

## Move the endpoint

Four same-host pairs, 946 matched six-row prose steps each, parallel minus compact. Each row is an average of the four host differences. Times in this table are **microseconds per layer**. The first two columns are consecutive device intervals. The third is their sum. The CPU interval is contained within that sum.

| Layers | Shared | Gap after shared | Through launch marker | CPU after route wait | Outside CPU interval |
|---|---:|---:|---:|---:|---:|
| 0–1, unchanged schedule | +0.10 | +0.51 | +0.61 | +1.27 | −0.66 |
| 2–19 | +1.02 | +2.67 | +3.69 | +3.14 | +0.55 |
| 20–39 | +4.64 | −0.69 | +3.95 | +0.46 | +3.49 |
| 20–38 | +4.81 | −0.82 | +3.99 | +0.42 | +3.57 |
| 37–38 | +4.59 | −1.19 | +3.40 | −0.66 | +4.05 |
| 39, no next target | +1.47 | +1.70 | +3.17 | +1.26 | +1.91 |

The 2–19 versus 20–39 difference falls from 3.63 to 0.26 µs per layer. Through the launch marker, the last two groups are also close despite the missing predictor at layer 39. This weakens a diagnosis based on layer 39 alone. These are averages. Individual host changes in the combined interval vary substantially. In contrast, the change **outside** the CPU interval is larger on layers 20–39 than on 2–19 on all four hosts.

The same comparison by step number, now in **microseconds per six-row step**. Later bins contain a different mix of responses. Every host has the same counts.

| Steps | Count per host | Shared | Gap | Through launch marker | CPU after route wait | Outside CPU interval |
|---|---:|---:|---:|---:|---:|---:|
| 1–32 | 256 | +83.7 | +47.0 | +130.7 | +59.6 | +71.1 |
| 33–64 | 256 | +103.6 | +73.5 | +177.1 | +108.6 | +68.5 |
| 65–96 | 256 | +125.3 | +20.9 | +146.3 | +66.9 | +79.4 |
| 97–128 | 166 | +142.0 | −18.7 | +123.3 | +22.4 | +100.9 |
| 129 onward | 12 | +143.6 | +14.9 | +158.5 | +57.9 | +100.6 |
| All | 946 | +111.3 | +35.2 | +146.5 | +68.3 | +78.2 |

The shared change grows monotonically across the first four bins on every host. The combined interval does not. Its change from the first to the fourth bin even differs in sign by host. There is no basis here for assigning the whole slope to extra indexed history. A resident-only cut with identical counts (76,867 paired layers) still shows +3.45 µs through the marker, +1.06 µs in the CPU interval and +2.39 µs outside it. A new demand read for this layer is unnecessary for that result.

### Why these intervals nest

In the fixed probe at `982cfd8c98b`, inspect `stage_timer.py` and `expert_slots/cache.py` around lines 7192–7224. On the main GPU stream the order is routed marker, reader mark, deferred shared work, shared marker and launch marker. The host can enqueue shared work before the GPU reaches the reader mark. The [reader](../../packages/spark_ds41/spark_ds41/expert_slots/_reader.c#L1314) waits only through that mark. Once the wait returns, the host starts its timed route work and timestamps the end immediately before submitting the launch marker. This creates a causal ordering even though the two clocks have different origins.

Subtracting that CPU duration from the outer device duration estimates the combined time before the CPU interval starts and after it ends. It includes mark delivery, polling, submission overhead, stream dependencies and the part of device work that extends beyond the host interval. It does not measure GPU idle time or a matrix kernel. The last marker precedes the routed launch itself. The saved per-layer records omit post-attention mixing, so they cannot reconstruct a complete layer from the attention and expert columns alone.

## Match prompts across three separate interventions

Use only the four prose and three code requests with identical answer hashes, prompt lengths and draft counters across all 24 host logs. Average the two rotated assignments per request, then give each request equal weight. Each comparison is parallel minus compact under the stated condition, in **microseconds per step**. The interaction is the change in that difference. These trials overlap the [older request review](review.md). None are additional boots or stackable gains.

| Group | Change | Shared before | Shared after | Interaction | Start of each layer through shared, after |
|---|---|---:|---:|---:|---:|
| Prose | FFN prefetch off | +133.8 | +108.8 | −24.9 | +57.7 |
| Prose | Mapped ID write | +136.3 | +181.4 | +45.1 | −210.7 |
| Prose | Delay reader until IDs written | +141.8 | +144.5 | +2.7 | −259.9 |
| Code | FFN prefetch off | +148.2 | +121.9 | −26.3 | +231.6 |
| Code | Mapped ID write | +141.2 | +198.1 | +56.9 | −120.8 |
| Code | Delay reader until IDs written | +156.5 | +152.9 | −3.6 | −52.1 |

* Each intervention leaves the shared increase positive on all seven prompts. Disabling prefetch reduces it on all seven, but increases the cost of the path through shared by about 200 µs on prose. With the mapped ID write, the extra time writing IDs drops from 203.0 to 1.2 µs and the shared penalty increases on all seven prompts. Even then the sum of layer starts through shared ends is **210.7 µs shorter** on prose. This sums disjoint portions of layers, excluding the intervening routed work.
* Delaying reader service also removes the extra ID transfer time. Its effect on the shared penalty has mixed signs and is small on average. This delay leaves earlier copies in flight and lets later copies overlap shared. It also hurts the absolute wall time of both schedules in the original comparison. The table compares schedules within each intervention. It does not recommend delaying the reader.
* The [projection](../../packages/spark_ds41/spark_ds41/model/attention.py#L4726) submits the FFN prefetch after WO. The [side stream](../../packages/spark_ds41/spark_ds41/tilelang/l2_prefetch_base.py#L261) waits on the main stream first. Therefore stores from this layer's attention partials cannot directly evict newly prefetched FFN lines from this same issue. Cache state left behind, outstanding memory traffic and the timing of independent slot transfers are still possible factors. The [budget](../../packages/spark_ds41/spark_ds41/model/model.py#L322) goes to mixing, normalization, router and then gate/up before down. TP1 gate/up alone has 23,592,960 MXFP8 weight bytes. With that segment present, a 12 MB window cannot reach down.
* The deferred call [submits the same projections](../../packages/spark_ds41/spark_ds41/model/moe.py#L356) to the same stream. The reader can enqueue H2D copies [while waiting](../../packages/spark_ds41/spark_ds41/expert_slots/_reader.c#L1340) and [after it returns](../../packages/spark_ds41/spark_ds41/expert_slots/cache.py#L7200). A sample with no outstanding pieces at the mark and no issues through route readiness can still have later transfers during shared. The device event around a Python call includes any gap until its last operation reaches the GPU.

### Which prompt lost the saving?

The mapped-ID comparison has an important distinction. On every matched prompt the sum of layer starts through the shared return is shorter with parallel attention. The rest of the layer is much more variable. These are the changed columns under each group's `by_request` in `mapped_ids`, averaged over the two assignments. All times are changes in µs per step. The shared interval is included in the next column. The third and fourth numeric columns add to the fifth before rounding. Wall is an independent host measurement.

| Request | To gate | Shared | Through shared | Remaining layer work | All layer spans | Wall |
|---|---:|---:|---:|---:|---:|---:|
| Prose 7 | −491 | +178 | −218 | −5 | −223 | −428 |
| Prose 9 | −454 | +184 | −179 | +276 | +97 | +288 |
| Prose 13 | −538 | +186 | −246 | +86 | −160 | +7 |
| Prose 15 | −473 | +177 | −200 | +72 | −128 | −20 |
| Code 10 | −447 | +204 | −136 | +225 | +89 | +16 |
| Code 12 | −323 | +194 | −23 | +355 | +332 | +131 |
| Code 22 | −491 | +196 | −203 | −344 | −547 | −717 |

On prose 9 the saving disappears in the work after shared, which includes the waits before routed work, the routed work itself, combination and return. Its reader wait rises 83 µs, the smallest increase of the four prose prompts. On prose 13 the sum of layer spans still improves by 160 µs even though step wall grows by 7 µs. The host clock spans work outside the layers and can overlap GPU execution. Do not label their difference as a device stall. Across the four prompts, the mean time saved to gate is 489 µs. Routing, the prefetch join and handoff give back 97 µs, shared gives back 181 µs, and the remaining work gives back 107 µs. The layer spans retain 103 µs. The mean wall change is −38 µs. These equal-prompt means differ from the earlier step-weighted means.

### What can actually block what

The [TP1 slot-cache installation](../../packages/spark_ds41/spark_ds41/model/model.py#L3246) clears the auxiliary shared stream and defers the layer. The [slot-cache path](../../packages/spark_ds41/spark_ds41/expert_slots/cache.py#L7177) enqueues shared before the first routed launch. The overlap between the routed and shared kernels discussed in [the general launch policy](../../packages/spark_ds41/spark_ds41/tilelang/pdl.py#L29) is a different execution path.

In both timing probes the shared **end marker is submitted before** `poll_completed_bg(send=False)`. The [native poll](../../packages/spark_ds41/spark_ds41/expert_slots/_reader.c#L3126) can still process completions and [order the consumer stream](../../packages/spark_ds41/spark_ds41/expert_slots/_reader.c#L445) after slot copies. This wait is queued behind the shared end marker. It can extend the measured gap. It cannot reach back and stall an earlier shared projection via that dependency. Slot transfers on their separate stream can still compete with the projection for bandwidth. This is a reason to retain the fence and record actual overlap.

The [new pair](branches.md) uses one launch event per layer plus snapshots of the reader's existing cumulative issue counter through the following route wait. It separates changes in expert IDs and crosses request depth with the layer groups. For the strict comparison, the reader must first see the route mark pending after all shared operations have been submitted. No previous slot pieces may remain unretired at the mark and no new ones can be issued through the following wait on the same stream. A later copy can conservatively exclude a sample even if shared completed first. Layer 39 has no following mark. Report coverage before interpreting this cut.

### Reproduce offline

Use a local checkout of the records commit as RECORDS. The reducer reads JSON only. The data underlying the tables are the per-host paired results, the six rotated crossover summaries and their host records. No extra copy of the full ID round B is counted. The workload is the original pinned Sonar run with six warmups and eight alternating pairs of greedy, 256-token responses. Warmups are excluded.

```sh
d=experiments/2026-12-30-storage-92
RECORDS=../attention-92
git -C "$RECORDS" rev-parse HEAD
git -C "$RECORDS" diff --exit-code 4eda26e40d8 -- experiments/2026-12-30-expert-timing-92/results
python3 -B "$d/shared_boundaries.py" "$RECORDS/experiments/2026-12-30-expert-timing-92/results"
```
