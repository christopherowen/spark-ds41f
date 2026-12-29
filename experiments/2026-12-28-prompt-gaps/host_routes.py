#!/usr/bin/env python3
"""What the CPU does with a prompt chunk's routes, as before and as now: milliseconds a layer, medians.

No GPU. Run it in the image with the checkout's spark_ds41 mounted (run.sh).
"""
import sys
import time

import numpy as np

from spark_ds41.expert_slots import cache

EXPERTS, TOPK = 384, 6


def sort_each_row(ids):
    if bool((ids < 0).any()):
        return False
    s = np.sort(ids, axis=1)
    return bool((s[:, 1:] > s[:, :-1]).all())


def before(ids):
    used = np.zeros(EXPERTS, dtype=np.float32)
    used[ids[ids >= 0]] = 1.0
    uniq = np.unique(ids[ids >= 0])
    return uniq, np.bincount(ids[ids >= 0], minlength=EXPERTS), used


def now(ids):
    routes = cache._count_routes(ids, EXPERTS)[1:]
    uniq = np.flatnonzero(routes).astype(ids.dtype)
    used = np.zeros(EXPERTS, dtype=np.float32)
    used[uniq] = 1.0
    return uniq, routes, used


def median(f, *args, n=60):
    spent = []
    for _ in range(n):
        start = time.perf_counter()
        result = f(*args)
        spent.append(time.perf_counter() - start)
    return 1000 * float(np.median(spent)), result


rng = np.random.default_rng(1)
popularity = np.log(1.0 / np.arange(1, EXPERTS + 1) ** 0.7)
print(f"numpy {np.__version__}")
print("| Rows | Type | Counts before | now | Distinct before | now |\n|---:|---|---:|---:|---:|---:|")
for rows in [int(r) for r in sys.argv[1:]] or [2048, 8192, 32768, 61440]:
    for dtype in (np.int32, np.int64):
        ids = np.argsort(-(rng.gumbel(size=(rows, EXPERTS)) + popularity), axis=1)[:, :TOPK].astype(dtype)
        a, old = median(before, ids)
        b, new = median(now, ids)
        assert all((x == y).all() for x, y in zip(old, new))
        c, one = median(sort_each_row, ids)
        d, two = median(cache._topk_valid_distinct, ids)
        assert one is two is True
        print(f"| {rows} | {dtype.__name__} | {a:.2f} | {b:.2f} | {c:.2f} | {d:.2f} |", flush=True)
