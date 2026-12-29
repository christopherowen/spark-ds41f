#!/usr/bin/env python3
"""cost.py STEP.json.gz   What a return of PyTorch's cache costs, without an engine: the real allocator gets the requests of a recorded prompt step
(4,040 rows, one Spark), scaled to other lengths. No kernel runs, so the wait for launched steps is not in it."""
import gzip, json, logging, sys, time
from types import SimpleNamespace

import torch

from spark_ds41.expert_slots import cache

step = json.load(gzip.open(sys.argv[1])); ms = lambda t: 1e3 * (time.perf_counter() - t); mib = lambda: torch.cuda.memory_reserved() / 2**20
logging.basicConfig(level=logging.INFO, format="    %(message)s"); torch.zeros(1, device="cuda")
pool = cache.GlobalExpertSlotPool(SimpleNamespace(num_experts=64), total_slots=16, device="cpu", allocate_on_init=False, defer_allocation=True)
pool.device = torch.device("cuda", 0)


def run(rows, scores=False):
    began, alive = time.perf_counter(), {}
    for what, key, size, scaled in step["events"]:
        if what: alive[key] = torch.empty(size * rows // step["rows"] if scaled else size, dtype=torch.uint8, device="cuda")
        else: alive.pop(key, None)
    if scores:
        for a in range(0, rows, 256): torch.empty(min(256, rows - a) * 129280 * 4, dtype=torch.uint8, device="cuda")
    return ms(began)


for name, call in (("available memory", cache._mem_available_bytes), ("PyTorch's reserved bytes", torch.cuda.memory_reserved)):
    began = time.perf_counter(); [call() for _ in range(2000)]; print(f"{name}: {ms(began) / 2:.1f} us a call")
for name, lengths, scores in (("366", [366], False), ("1,023", [1023], False), ("4,050", [4050], False), ("the boot's middle prompts", [366, 1023, 1360, 1961, 2810, 2955, 3020, 4050], False),
                              ("ten prompts with scores", [330, 400, 450, 500, 560, 630, 700, 800, 900, 1010], True), ("25 rising lengths below 1,024", list(range(40, 1024, 40)), False)):
    for _ in range(3):
        torch.cuda.empty_cache(); base = mib()
        for rows in lengths:
            if rows >= cache.BORROW_MIN_ROWS: torch.cuda.empty_cache()  # as the engine does before such a step
            run(rows, scores)
        held = mib() - base; blocks = torch.cuda.memory_stats()["segment.all.current"]; again = run(lengths[-1], scores); began = time.perf_counter(); pool._give_cache_back(0, 0); back = ms(began); fresh = run(lengths[-1], scores)
        print(f"{name}: {held:.0f} MiB in {blocks} blocks, back in {back:.1f} ms; the last length again takes {again:.1f} ms from the cache, {fresh:.1f} from the driver")
