"""Time the scheduler for its newest 96 repeated short prompts in a full table."""

from collections import defaultdict
import gc
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-31-more-saved-ends"))
import table

table.install_stand_ins()
module = table.load()


def prompt(item):
    # Each request arrives as freshly decoded integer IDs. Reusing the same
    # list would let Python shortcut 200 equality checks on object identity.
    return table.Text([0, 128803, *range(1000, 1198), 20000 + item,
                       *range(2100, 2128), 128804, 128822])


def measure(size):
    module.MAX_ENDS = size
    engine = table.Engine(module)
    ends = engine.ends
    ends._free_slots = list(range(size))
    answer = [327, 351, 561, 1000]
    for i in range(size // 2):
        req = engine.request(prompt(i))
        ends._slots[req.request_id] = ends._free_slots.pop()
        engine.serve(req, answer)
    assert len(ends._ends) == size
    assert len(ends._free_slots) == size // 2
    # Retrieving the same prompts and answers does not issue a drive write.
    # An unexpected new end would require a drive and fail the run here.
    ends.drive = object()
    costs = defaultdict(list)

    def wrap(name):
        original = getattr(ends, name)

        def measured(*args):
            key = name
            if name == "save":
                key = "prompt" if args[1] == args[0].num_prompt_tokens else "answer"
            start = time.perf_counter_ns()
            result = original(*args)
            costs[key].append(time.perf_counter_ns() - start)
            return result
        setattr(ends, name, measured)

    for name in ("find", "save", "_save_to_drive"):
        wrap(name)
    gc.collect()
    for trial in range(3):
        costs.clear()
        for i in range(size // 2 - 96, size // 2):
            req = engine.request(prompt(i))
            ends._slots[req.request_id] = ends._free_slots.pop()
            start = time.perf_counter_ns()
            at = engine.serve(req, answer)
            costs["total"].append(time.perf_counter_ns() - start)
            assert at == 228 and len(ends._ends) == size
        assert all(len(rows) == 96 for rows in costs.values())
        print(json.dumps(dict(size=size, trial=trial, us={
            k: round(statistics.median(v) / 1000, 2) for k, v in costs.items()
        })), flush=True)


if __name__ == "__main__":
    for capacity in sys.argv[1:]:
        measure(int(capacity))
