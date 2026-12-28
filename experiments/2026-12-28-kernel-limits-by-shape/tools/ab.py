"""Times ways to write the same bytes against each other, in alternating pairs, and compares what they write.

    compare(arms, base, outputs, served=None, note={...})

`arms` maps a name to a function that launches it on copy `i` of its arguments; `outputs(i)` lists the tensors copy `i` writes. A sample is one launch on each
of up to `count` copies (cold, served) or a train of launches of copy 0 (warm), behind a 64 MiB write that empties the L2 cache and keeps the GPU busy while the
host queues the launches. `served(i)` puts back into the cache what the kernel before writes: the state in which decode launches it.

The GPU timer moves in steps of 1.024 us (found in 2026-12-28-mma-throughput), so a warm train lasts 500 us, a cold sample shorter than 250 us is taken four
times as often, and samples are averaged without the lowest and the highest eighth instead of taking a median. A single launch is reported in steps of about 2 us, whenever it
starts (`timer.py`), so short kernels need a train in every state: `copies` makes the separate arguments that keep it cold. Ten blocks of eight pairs. The base is also
timed against itself (`control`): a difference counts only outside what the control shows. One JSON line a case goes to AB_OUT.
"""
import json, math, os, random, statistics, sys, time

import torch

BLOCKS, PAIRS, FLUSH = int(os.environ.get("AB_BLOCKS", "10")), 8, 64 << 20
TRAIN_US, TICK_US = 500, 1.024
HOST_US, FLUSH_US = 10, 250  # at most, to queue a launch; at least, a 64 MiB write
OUT = os.environ.get("AB_OUT")
buffers = []


L2 = 12 << 20  # what a cold train may put back into the cache for the `served` state: half of it


def copies(tensors, most=32, room=2 << 30):
    """Separate copies of a kernel's arguments: up to `most` within `room` bytes. What is no tensor is shared."""
    size = sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))
    return [[t.clone() if isinstance(t, torch.Tensor) else t for t in tensors] for _ in range(max(1, min(most, room // max(size, 1))))]


def bytes_in(tensors):
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))


def timed(launch, count, state, served):
    for _ in range(1 + count * HOST_US // FLUSH_US):  # the GPU must be busy until the host has queued the whole train
        buffers[0].zero_()
    if state == "warm":
        launch(0)
    elif state == "served":
        for i in range(count):
            served(i)
    if count * 8 < TRAIN_US:  # a wait of random length: a short sample starts anywhere between two steps of the timer
        buffers[1][: random.randrange(1, buffers[1].numel())].zero_()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for i in range(count):
        launch(0 if state == "warm" else i)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1e3 / count


def middle(values):
    values, cut = sorted(values), len(values) // 8
    return statistics.fmean(values[cut: len(values) - cut])


def pair(base, other, count, state, served, fits):
    count = min(count, fits) if state == "served" else count
    one = max(statistics.fmean(timed(base, 1, state, served) for _ in range(4)), 1)
    launches = min(math.ceil(TRAIN_US / one), 128 if state == "warm" else count)
    pairs = PAIRS if one * launches > TRAIN_US / 2 else 4 * PAIRS
    blocks, all_ = [], ([], [])
    for _ in range(BLOCKS):
        block = ([], [])
        for p in range(pairs):
            for arm in ((0, 1) if p % 2 else (1, 0)):
                block[arm].append(timed((base, other)[arm], launches, state, served))
        blocks.append(100 * (middle(block[0]) / middle(block[1]) - 1))
        for k in (0, 1):
            all_[k].extend(block[k])
    return {"base_us": round(middle(all_[0]), 2), "with_us": round(middle(all_[1]), 2), "faster_pct": round(statistics.median(blocks), 2),
            "spread_pct": [round(min(blocks), 2), round(max(blocks), 2)], "launches": launches, "pairs": pairs,
            "tick_pct": round(100 * TICK_US / (one * launches), 2)}


def bytes_of(tensors):
    return [t.contiguous().reshape(-1).view(torch.uint8).clone() for t in tensors]


def compare(arms, base, outputs, count=8, served=None, states=None, note=None, same=None, each=0):
    """`each`: the bytes one launch reads and writes; a `served` train is kept short enough for the cache."""
    fits = max(1, L2 // each) if each else count
    if not buffers:
        buffers.extend(torch.empty(size, dtype=torch.uint8, device="cuda") for size in (FLUSH, 1 << 20))
    written = {}
    for name, launch in arms.items():
        for t in outputs(0):
            t.view(torch.uint8).fill_(0xA5) if t.is_contiguous() else t.zero_()
        launch(0)
        torch.cuda.synchronize()
        got = outputs(0)
        written[name] = bytes_of(same(got) if same else got)
    until = time.time() + 0.05
    while time.time() < until:
        for launch in arms.values():
            timed(launch, 1, "warm", served)
    row = dict(note or {}, arms={})
    written["control"] = written[base]
    for name, launch in [("control", arms[base]), *arms.items()]:
        if name == base:
            continue
        equal = all(torch.equal(a, b) for a, b in zip(written[base], written[name]))
        row["arms"][name] = {"same_bytes": equal, **{s: pair(arms[base], launch, count, s, served, fits)
                                                     for s in states or (("cold", "served", "warm") if served else ("cold", "warm"))}}
    if OUT:
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
    text = " ".join(f"{k}={v}" for k, v in (note or {}).items() if k != "sources")
    for name, r in row["arms"].items():
        print(f"{text:58s} {name:16s} {'same' if r['same_bytes'] else 'DIFFERENT'}  "
              + "  ".join(f"{s} {v['base_us']:8.2f} > {v['with_us']:8.2f} us {v['faster_pct']:+6.1f}% [{v['spread_pct'][0]:+.1f}, {v['spread_pct'][1]:+.1f}]"
                          for s, v in r.items() if s != "same_bytes"), flush=True)
    return row
