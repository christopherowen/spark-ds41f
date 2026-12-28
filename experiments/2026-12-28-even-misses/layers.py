#!/usr/bin/env python3
"""A model of the expert slots over the chunks of one long prompt: which layers miss how many experts, and how long
the GPU waits for them. layers.py [CHUNKS [SLOTS]]

Times are those of the marks of steady 32K chunks (2026-12-27-one-spark-limits/runs/chunk-64k-1): 200 ms of a layer without
its experts, 250 ms for 365 experts, 12.5 GB/s from the drive, 17.8 MB an expert, two thirds of it before the first kernel."""
import math
import random
import sys

LAYERS, EXPERTS, WAVE = 21, 384, 96
REST, PER_EXPERT, READ = 200.0, 250.0 / 365, 17.8 / 12.5
CHUNKS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 4946


def victims(count, slots, chance, next_layer, protected, policy):
    """The slots that lose their experts. ``slots`` holds (layer, expert) or None."""
    held = [[] for _ in range(LAYERS)]
    free = []
    for s, what in enumerate(slots):
        if what is None:
            free.append((-5.0, s))
        else:
            held[what[0]].append((chance[what[0]][what[1]], s))
    fair = sum(map(len, held)) / LAYERS
    order = free
    for layer, mine in enumerate(held):
        wait = (layer - next_layer) % LAYERS
        done = layer < next_layer or next_layer == 0
        if policy == "even":
            mine.sort()
        for rank, (c, s) in enumerate(mine):
            if s in protected:
                continue
            level = len(mine) - rank
            if policy == "even" and done and level > fair:
                last = 1 / 64 + level / (64 * 2 * EXPERTS)
            else:
                last = wait / (64 * LAYERS)
            order.append((math.floor(c * 32) / 32 - last, s))
    order.sort()
    return [s for _, s in order[:count]]


def prompt(policy, ahead_max, seed=0):
    rng = random.Random(seed)
    use = []
    for _ in range(LAYERS):
        row = [rng.gammavariate(0.45, 1.0) for _ in range(EXPERTS)]
        mean = sum(row) / EXPERTS
        use.append([1.0 - math.exp(-r / mean * 512) for r in row])
    slot_of = [[-1] * EXPERTS for _ in range(LAYERS)]
    slots = [None] * SLOTS
    lines = []

    def load(layer, experts, protected, next_layer):
        taken = victims(len(experts), slots, use, next_layer, protected, policy)
        for s, e in zip(taken, experts):
            if slots[s] is not None:
                slot_of[slots[s][0]][slots[s][1]] = -1
            slots[s], slot_of[layer][e] = (layer, e), s
        return set(taken)

    now = drive = 0.0  # drive: when it is done with what it was given
    for chunk in range(CHUNKS):
        begun, waited, missed, read = now, 0.0, [], 0
        for layer in range(LAYERS):
            used = [e for e in range(EXPERTS) if rng.random() < use[layer][e]]
            cold = [e for e in used if slot_of[layer][e] < 0]
            missed.append(len(cold))
            if drive > now:  # what was read ahead has to be there
                waited += drive - now
                now = drive
            drive = now
            gpu, protected = now + PER_EXPERT * (len(used) - len(cold)), {slot_of[layer][e] for e in used} - {-1}
            for i in range(0, len(cold), WAVE):
                wave = cold[i : i + WAVE]
                protected = load(layer, wave, protected, (layer + 1) % LAYERS)
                read += len(wave)
                first, drive = drive + 2 / 3 * READ * len(wave), drive + READ * len(wave)
                work = PER_EXPERT * len(wave)
                end = max(max(gpu, first) + work, drive + work / 3)
                waited += end - gpu - work
                gpu = end
            following = (layer + 1) % LAYERS  # its likely experts are read during the next attention
            if chunk + 1 < CHUNKS or following:
                likely = [e for e in range(EXPERTS) if slot_of[following][e] < 0 and use[following][e] > 0.6]
                likely.sort(key=lambda e: -use[following][e])
                likely = likely[: max(0, min(ahead_max, int((gpu + REST - drive) / READ)))]
                if likely:
                    load(following, likely, protected, following)
                    read += len(likely)
                    drive += READ * len(likely)
            now = gpu + REST
        lines.append((now - begun, waited, read, missed))
    return lines


for name, policy, ahead in (("today", "now", 14), ("misses spread evenly", "even", 14), ("more read ahead", "now", 160), ("both", "even", 160)):
    lines = prompt(policy, ahead)
    print(f"\n{name}: {sum(l[0] for l in lines) / 1000:.1f} s for {CHUNKS} chunks")
    for i, (ms, waited, read, missed) in enumerate(lines):
        if i < 4 or i == CHUNKS - 1:
            print(f"  chunk {i}: {ms / 1000:5.2f} s, {waited / 1000:4.2f} of them waiting; {read} read; not there when a layer needs them: {' '.join(map(str, missed))}")
