# What got slower after moving attention earlier

This is a new reduction of saved data. No machine was contacted. The observations come from the earlier TP1 timing experiment at `4eda26e40d8`, based on `35219781cc47`, on the r2 image with 5,903 slots and a copy limit of 30. A later candidate has a different vocabulary kernel and image. No fresh service result is implied.

## Is the extra shared time specific to a few requests?

The second route-ID crossover has 946 matched six-row prose steps and 469 matched six-row code steps on four hosts, with no unmatched requests. Exclude the six warmups. For each request, subtract the compact schedule with mapped ID writes (cell 1) from the parallel schedule with the same writes (cell 3). The entries below are **milliseconds per six-row step**. Reader wait overlaps the device intervals. The columns do not add to wall time.

| Request | Group | To expert gate | ID write | Next prediction | Shared interval | Reader wait | Wall |
|---:|---|---:|---:|---:|---:|---:|---:|
| 7 | prose | −0.5371 | +0.0009 | +0.0336 | +0.1835 | +0.1072 | −0.5639 |
| 8 | code | −0.4395 | −0.0003 | +0.0295 | +0.1927 | +0.3367 | −0.1853 |
| 9 | prose | −0.4949 | +0.0002 | +0.0315 | +0.1988 | −0.0034 | +0.6801 |
| 10 | code | −0.5368 | −0.0009 | +0.0311 | +0.1841 | +0.4483 | −0.1107 |
| 11 | prose | −0.4688 | −0.0013 | +0.0269 | +0.1731 | +0.0275 | +0.3108 |
| 12 | code | −0.4529 | −0.0025 | +0.0203 | +0.1967 | +0.1806 | −0.3397 |
| 13 | prose | −0.5425 | −0.0004 | +0.0320 | +0.1815 | +0.1147 | +0.0339 |
| 14 | code | −0.3859 | −0.0014 | +0.0228 | +0.1831 | +0.1298 | +0.1516 |
| 15 | prose | −0.5471 | 0.0000 | +0.0380 | +0.1829 | +0.1380 | −0.4102 |
| 16 | code | −0.4046 | +0.0028 | +0.0437 | +0.2017 | +0.4052 | −0.1544 |
| 17 | prose | −0.5977 | −0.0019 | +0.0306 | +0.1661 | +0.2442 | −0.4257 |
| 18 | code | −0.4809 | −0.0008 | +0.0299 | +0.1806 | −0.1778 | −0.3872 |
| 19 | prose | −0.4360 | +0.0036 | +0.0392 | +0.2168 | −0.2461 | +0.1984 |
| 20 | code | −0.3409 | −0.0006 | +0.0279 | +0.2239 | +0.0781 | +1.5356 |
| 21 | prose | −0.5370 | +0.0010 | +0.0376 | +0.1950 | +0.1914 | −0.1633 |
| 22 | code | −0.5958 | +0.0001 | +0.0327 | +0.1862 | +0.4074 | −1.1581 |

* The shared interval grew for 16 of 16 requests. The step-weighted change was +0.187 ms on prose and +0.193 ms on code. The largest absolute ID write change per request was 0.0036 ms. The next prediction interval also rose in every request, by 0.020–0.044 ms.
* Reader wait fell on 9, 18 and 19. On request 19 it fell by 0.246 ms while shared time rose by 0.217 ms. An increase in aggregate reader wait is not required for the penalty. Concurrent weight transfers remain a possible contributor.
* The complete step improved on 10 requests and regressed on 6. Step-weighted wall time changed by −0.052 ms on prose and −0.122 ms on code. These are instrumented crossovers on related prompts. The 16 directions are not independent boots. Do not book a service gain or combine them with earlier results.

Reproduce from the records branch in a checkout containing its commit. Use `means[3] - means[1]` per field for the step-weighted changes.

```sh
git show 4eda26e40d8:experiments/2026-12-30-expert-timing-92/results/exidb.json |
  python3 -B -c '
import json, sys
d = json.load(sys.stdin)
keys = "to_gate copy predict shared wait wall".split()
for k in ("one-prose", "one-code"):
    group = d[k]
    cells, means = group["cells"], group["means"]
    for i in sorted({int(x.split("-")[0]) for x in cells}):
        print(i, *(round(cells[f"{i}-3"][p]-cells[f"{i}-1"][p], 4) for p in keys))
    print(k, group["n"], *(round(means[3][p]-means[1][p], 4) for p in keys))
'
```

## Source review

The attention change selects the 32-head parallel path for five or six rows. Its [segment kernel](../../packages/spark_ds41/spark_ds41/tilelang/sparse_mla.py#L2028) writes active partials. Inactive segments write a zero normalizer and negative-infinity maximum. The [merge](../../packages/spark_ds41/spark_ds41/tilelang/sparse_mla.py#L2168) skips the vector load when the normalizer is zero with the default inactive-row guard. The compact decode specialization also requires that guard. This review found no uninitialized inactive-vector read on the selected path. At 64 heads and 512 channels, a live segment writes 128 KiB of FP32 output per row before the merge reads it. Five active segments across six rows would write 3.75 MiB. This bound does not establish a cache miss.

The [graph boundary](../../packages/spark_ds41/spark_ds41/tilelang/moe_experts.py#L737) comes after staging the current IDs and predicting the next layer. The [eager path](../../packages/spark_ds41/spark_ds41/expert_slots/cache.py#L7177) marks the stream, invokes the deferred shared layer, polls the reader and waits up to the mark. The [shared layer](../../packages/spark_ds41/spark_ds41/model/moe.py#L356) submits gate/up, activation with an optional cast, then down. A timer around the call includes dispatch delays. A counter started only after the route wait misses copies submitted during that interval.

The matched diagnostic pair now measures those three operations separately and records in-flight bytes, unretired pieces at the mark and copy activity through the wait. Split layer 39 from 20–38 because there is no next target to predict. Earlier layer-local estimates used the original ID copy. Their percentages do not transfer to the route-kernel experiment.

For a first cut, compare fully resident layers with matching route counts and a still-pending mark on both sides. Then exclude layers with previously unretired or newly issued copies in the mark window. Report sample sizes. This limits observed reader activity and rules out the CPU arriving after the mark to enqueue the shared layer. It does not isolate cache effects or prove the GPU was executing throughout each event interval. If a projection still regresses, inspect device kernel durations, launch gaps and cache traffic on the same host before changing scheduling or fences.
