#!/usr/bin/env python3
"""time_parts.py   How long the pair weights, the pair counts and the choice of victims take on the CPU: no engine, no reads, no GPU.

Made-up routes: 40 layers of 384 experts, 6 a row, each text with its own favourites (Zipf), 5,869 or 10,240 slots. The layers take turns as
in a step, so each finds its table as cold as the engine does. Milliseconds a step, the median of 200 steps; a prompt step counts 256 rows."""
import statistics
import time
from types import SimpleNamespace

import numpy as np

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots._native import load

LAYERS, EXPERTS, TOPK = 40, 384, 6


def pool_of(slots: int):
    pool = cache.GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=slots, device="cpu", allocate_on_init=False,
        defer_allocation=True, pair_eviction=True,
    )
    pool._mod, pool.fast_host_route = load(), True
    pool.pair_gain = np.ones((LAYERS, EXPERTS), dtype=np.float32)
    pool.views = [
        SimpleNamespace(view_id=i, num_experts=EXPERTS, pair_counts=None, pair_uses=None, pair_past=None, pair_ptrs=(), pair_steps=0)
        for i in range(LAYERS)
    ]
    return pool


def main() -> None:
    rng = np.random.default_rng(1)
    weight = 1.0 / np.arange(1, EXPERTS + 1) ** 0.9
    likely = [[rng.permutation(weight / weight.sum()) for _ in range(LAYERS)] for _ in range(8)]

    def routes(layer: int, rows: list[int]) -> np.ndarray:
        return np.concatenate([
            np.argsort(-(rng.gumbel(size=(n, EXPERTS)) + np.log(likely[r][layer])), axis=1)[:, :TOPK] for r, n in enumerate(rows)
        ]).astype(np.int32)

    pool = pool_of(5869)
    print("requests x rows   experts a layer   weigh   count   both in one call")
    for rows in ([3], [4], [3] * 4, [5] * 4, [3] * 8, [30]):
        spent, seen = {"weigh": [], "count": [], "both": []}, []
        for step in range(260):
            ids = [routes(layer, rows) for layer in range(LAYERS)]
            seen.append(np.mean([np.unique(x).size for x in ids]))
            pool.set_step_requests([f"r{i}" for i in range(len(rows))], np.array(rows))
            took = dict.fromkeys(spent, 0.0)
            for layer, x in enumerate(ids):
                t0 = time.perf_counter()
                if step % 2:
                    pool.update_pair_gain(layer, x)
                    took["both"] += time.perf_counter() - t0
                else:
                    pool.update_pair_gain(layer, x, count=False)
                    t1 = time.perf_counter()
                    pool.update_pair_gain(layer, x, weigh=False)
                    took["weigh"] += t1 - t0
                    took["count"] += time.perf_counter() - t1
            if step >= 60:
                for k in ("both",) if step % 2 else ("weigh", "count"):
                    spent[k].append(1000 * took[k])
        print(f"{len(rows)} x {rows[0]:2d} {np.mean(seen):20.1f}" + "".join(f"{statistics.median(v):9.3f}" for v in spent.values()))
    for n in (30, 256, 2048):
        took = []
        for _ in range(12):
            ids = [routes(layer, [n]) for layer in range(LAYERS)]
            pool.set_step_requests(["p"], np.array([n]))
            t0 = time.perf_counter()
            for layer, x in enumerate(ids):
                pool.update_pair_gain(layer, x, weigh=False)
            took.append(1000 * (time.perf_counter() - t0))
        print(f"a prompt step of {n:5d} rows, count only: {statistics.median(took):.2f} ms")


main()
