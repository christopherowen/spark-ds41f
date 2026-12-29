#!/usr/bin/env python3
"""What PyTorch keeps after prompts of many lengths: replay.py STEP.json LENGTHS [region=SHARE] [expandable] [flush]

STEP.json is the list of allocations and frees of one recorded prompt step (step.py makes it). Each length replays it with
PyTorch's real allocator on the GPU: sizes that go by the rows are scaled, the others stay. No kernel runs.
LENGTHS: rising, falling (28 lengths, 50 to 4,095, twice), dense (102 rising lengths), mixed (400, seeded), long (18 rising to 18,432),
longmixed (200 to 18,432), paused (as longmixed, while a longer prompt waits between two of its layers and keeps its hidden states),
scores (as mixed, each with prompt scores after it: pieces of 256 rows of logits).
region=SHARE takes one block of SHARE times the largest need before the first step and holds a small part of it, as the engine does.
flush empties the cache after steps above 4,096 rows, as the engine does today at the next step that only decodes.
"""
import json, random, sys, time

import torch

step = json.load(open(sys.argv[1])); kind, options = sys.argv[2], sys.argv[3:]
rising = list(range(50, 4096, 155)) + [4095]; dense = list(range(50, 4096, 40))
random.seed(1)
some = lambda n, most: [int(50 * (most / 50) ** random.random()) for _ in range(n)] + [most]
lengths = {"rising": rising * 2, "falling": rising[::-1] * 2, "dense": dense * 2, "mixed": some(400, 4095), "scores": some(400, 4095),
           "long": list(range(512, 18433, 1024)) * 2, "longmixed": some(200, 18432), "paused": some(200, 18432)}[kind]
torch.zeros(1, device="cuda")
if "expandable" in options:
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
mib = lambda n: round(n / 2**20)
block = lambda n: torch.empty(n, dtype=torch.uint8, device="cuda")


def run(rows, between=None):
    alive = {}
    for i, (what, key, size, scaled) in enumerate(step["events"]):
        if what:
            alive[key] = block(size * rows // step["rows"] if scaled else size)
        else:
            alive.pop(key, None)
        if between and i == len(step["events"]) // 2:
            between()


def need(rows):
    """The most that a step of so many rows has in use at once."""
    alive, now, most = {}, 0, 0
    for what, key, size, scaled in step["events"]:
        if what:
            alive[key] = max(512, -(-(size * rows // step["rows"] if scaled else size) // 512) * 512); now += alive[key]; most = max(most, now)
        else:
            now -= alive.pop(key, 0)
    return most


share = next((float(o[7:]) for o in options if o.startswith("region=")), 0)
largest = max(lengths)
if share:
    region = block(int(need(largest) * share) + (2 << 20)); start, end = region.data_ptr(), region.data_ptr() + region.nbytes
    del region
    anchor = block(2 << 20); assert start <= anchor.data_ptr() < end
first = torch.cuda.memory_stats()["num_device_alloc"]
held, times, asked, before = [], [], [], first
for rows in lengths:
    between = (lambda: run(random.choice(rising[:12]))) if kind == "paused" else None
    t0 = time.perf_counter()
    run(rows, between)
    if kind == "scores":
        hidden = block(rows * 10240)
        for a in range(0, rows, 256):
            block(min(256, rows - a) * 129280 * 4)
        del hidden
    times.append(time.perf_counter() - t0)
    s = torch.cuda.memory_stats()
    held.append(mib(s["reserved_bytes.all.current"]))
    if s["num_device_alloc"] > before:
        asked.append(rows); before = s["num_device_alloc"]
    if "flush" in options and rows > 4096:
        torch.cuda.empty_cache()
half = len(lengths) // 2
print(f"{kind} {' '.join(options) or 'as today'}: largest step needs {mib(need(largest))} MiB, kept at most {max(held)}, at the end {held[-1]}; "
      f"{s['num_device_alloc'] - first} blocks from the driver in {len(asked)} of {len(lengths)} steps {asked[:6]}; "
      f"allocator {1e3 * sum(times[:half]) / half:.1f} ms a step in the first half, {1e3 * sum(times[half:]) / (len(times) - half):.1f} in the second")
