"""Time the remaining partial search after indexing exact ends."""

import gc
import json
import statistics
import sys
import time

from cost import module, prompt, table


def measure(size):
    module.MAX_ENDS = size
    engine = table.Engine(module)
    ends = engine.ends
    ends._free_slots = list(range(size))
    for i in range(size // 2):
        req = engine.request(prompt(i))
        ends._slots[req.request_id] = ends._free_slots.pop()
        engine.serve(req, [327, 351, 561, 1000])
    assert len(ends._ends) == size
    gc.collect()
    for trial in range(3):
        for kind, at in (("exact", 228), ("new", 200), ("early", 0), ("private", 0)):
            us = []
            for i in range(96):
                p = prompt(size // 2 - 96 + i)
                if kind in ("new", "early"):
                    p.tokens[200 if kind == "new" else 90] = 30000 + i
                    p = table.Text(p.tokens)
                req = engine.request(p)
                req.salt = i if kind == "private" else None
                before = time.perf_counter_ns()
                hit = ends.find(req)
                us.append((time.perf_counter_ns() - before) / 1000)
                assert (hit[1] if hit else 0) == at
            print(json.dumps(dict(size=size, trial=trial, kind=kind,
                                  median_us=round(statistics.median(us), 2))), flush=True)


if __name__ == "__main__":
    module.generate_block_hash_extra_keys = lambda req, *_: (getattr(req, "salt", None), 0)
    for size in sys.argv[1:]:
        measure(int(size))
