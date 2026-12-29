"""Does the size of the physical blocks alone change the speed of the expert kernels and of copies?

    block_size.py OUT.jsonl [TURNS [POOL_GIB]]        in the engine's image, as root with SYS_ADMIN (physical addresses), no engine running

One process takes nearly all free memory in single 64 KiB pages and reads their physical addresses. For each arm it gives back
the same amount from the same stretch of ONE memory half, so that the halves cannot play a part:

    whole   every second block of 512 MiB, whole
    2 MiB   every second 2 MiB of all these blocks
    pages   every second page of 64 KiB of all these blocks

The slot table is then allocated as the engine does it, one cudaMalloc per array, filled with the same random bytes, and timed;
after that the memory is taken back for the next arm. `share` says how much of the table really lies in the pages given back.
"""

import ctypes
import gc
import json
import mmap
import os
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool
from spark_ds41.tilelang import linear, moe

OUT, TURNS, POOL_GIB = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5, float(sys.argv[3]) if len(sys.argv) > 3 else 24
PAGE, BLOCK, BORDER = 65536, 8192, 0x1080000000 >> 16  # bytes; pages of 512 MiB; first page of the upper half
LEAVE_GIB, SOAK_GIB = 8.0, 4.0  # MemAvailable while the memory is held, and after the driver has soaked up large blocks that were left
SPARE_GIB = 0.75  # given back beyond the table
NOHUGEPAGE, DONTNEED, POPULATE_WRITE = 15, 4, 23
E, TOPK, HIDDEN, INTER = 384, 6, 5120, 2304
LAUNCHES = 40  # layers of one step
assert os.sysconf("SC_PAGE_SIZE") == PAGE
with open("/proc/self/oom_score_adj", "w") as adj:
    adj.write("1000")  # if memory runs out, this process goes first

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def available_gib(field="MemAvailable"):
    with open("/proc/meminfo") as file:
        return next(int(line.split()[1]) for line in file if line.startswith(field + ":")) / 2**20


def free_lists():
    with open("/proc/buddyinfo") as file:
        return [int(n) for n in next(line for line in file if " Normal " in line).split("Normal")[1].split()]


def advise(first, pages, what):
    if libc.madvise(base + int(first) * PAGE, int(pages) * PAGE, what):
        raise OSError(ctypes.get_errno(), f"madvise({what})")


def take(first, pages):
    step = 4096
    with ThreadPoolExecutor(8) as workers:
        list(workers.map(lambda at: advise(at, min(step, first + pages - at), POPULATE_WRITE), range(first, first + pages, step)))


def frames():
    """The physical page of every page held, 0 where none is."""
    with open("/proc/self/pagemap", "rb", buffering=0) as file:
        entries = np.frombuffer(os.pread(file.fileno(), held * 8, base // PAGE * 8), dtype=np.uint64)
    assert len(entries) == held
    got = np.where(entries >> np.uint64(63), entries & np.uint64((1 << 55) - 1), 0).astype(np.int64)
    assert got.any(), "no physical addresses: SYS_ADMIN is missing"
    return got


def choose(arm, pages):
    """Pages of this process (by their place in it) to give back, the last one first in physical order."""
    frame = frames()
    order = np.argsort(frame)
    order = order[frame[order] > 0]
    sorted_frames = frame[order]
    block, count = np.unique(sorted_frames // BLOCK, return_counts=True)
    whole = block[count == BLOCK]
    halves = [whole[whole < BORDER // BLOCK], whole[whole >= BORDER // BLOCK]]
    half = max(halves, key=len)
    region = half[: len(half) // 2 * 2]
    region = region[: 2 * -(-pages // BLOCK)]
    assert len(region) * BLOCK >= 2 * pages, f"only {len(half)} whole blocks held in one half, {2 * -(-pages // BLOCK)} needed"
    inside = np.isin(sorted_frames // BLOCK, region)
    order, at = order[inside], sorted_frames[inside]
    unit = {"whole": BLOCK, "2 MiB": 32, "pages": 1}[arm]
    if arm == "whole":
        picked = np.isin(at // BLOCK, region[::2])
    else:
        picked = at // unit % 2 == 0
    return order[picked], at[picked], "upper" if half is halves[1] else "lower"


def give_back(places):
    """Runs of neighbours in one call each, highest physical address first: the kernel hands out first what came last."""
    cut = np.flatnonzero(np.diff(places) != 1) + 1
    starts, ends = np.concatenate(([0], cut)), np.concatenate((cut, [len(places)]))
    for start, end in zip(starts[::-1].tolist(), ends[::-1].tolist()):
        advise(places[start], end - start, DONTNEED)


def still_free(at):
    with open("/proc/kpageflags", "rb", buffering=0) as file:
        flags = np.frombuffer(os.pread(file.fileno(), (int(at.max()) + 1) * 8, 0), dtype=np.uint64)
    return int((flags[at] >> np.uint64(10) & np.uint64(1)).sum())


device = torch.device("cuda", 0)
torch.cuda.init()
began = time.monotonic()
held = int((available_gib() - LEAVE_GIB) * 2**30) // PAGE
base = libc.mmap(None, held * PAGE, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x4000, -1, 0)
assert base not in (None, ctypes.c_void_p(-1).value)
advise(0, held, NOHUGEPAGE)
take(0, held)
block, count = np.unique(frames() // BLOCK, return_counts=True)
whole = block[(count == BLOCK) & (block > 0)]
most = max(int((whole < BORDER // BLOCK).sum()), int((whole >= BORDER // BLOCK).sum()))
# Half of the blocks are used; two pairs stay in reserve, because a page of the kernel may settle in one on the way.
POOL_GIB = min(POOL_GIB, (most // 2 - 2) * 0.5 - SPARE_GIB)
print(f"holds {held * PAGE / 2**30:.1f} GiB after {time.monotonic() - began:.1f} s; whole blocks held: {len(whole)}, {most} in one half; "
      f"a table of {POOL_GIB:.1f} GiB; {available_gib():.1f} GiB available", flush=True)
assert POOL_GIB >= 4, "too few whole blocks on this node"
plan = moe.MoeExpertsV41Plan(E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,),
                             world_size=1, num_slots=E, slot_map=True)
plan.declare_kernels()
meta = ExpertPackMeta.from_plan(plan)
slot_bytes = GlobalExpertSlotPool(meta, total_slots=1000, slot_memory="device", device=device).estimated_allocation_bytes() / 1000
SLOTS = int(POOL_GIB * 2**30 / slot_bytes)
none = [(torch.zeros(SLOTS * n * k + 1, dtype=torch.int32, device=device), torch.zeros(1, dtype=torch.uint32, device=device))
        for n, k in ((meta.n_blocks_13, meta.k_blocks_13), (meta.n_blocks_2, meta.k_blocks_2))]
gen = torch.Generator(device).manual_seed(20261229)
ROWS = (1, 4, 8)
steps = {rows: [(linear.cast_mxfp8(torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device=device, generator=gen)),
                 torch.rand(rows, E, device=device, generator=gen).topk(TOPK, -1).indices,
                 torch.softmax(torch.randn(rows, TOPK, device=device, generator=gen), -1),
                 torch.randperm(SLOTS, device=device, generator=gen)[:E].to(torch.int32)) for _ in range(LAUNCHES)] for rows in ROWS}
PROMPT = 2048
prompt = (linear.cast_mxfp8(torch.randn(PROMPT, HIDDEN, dtype=torch.bfloat16, device=device, generator=gen)),
          (torch.randn(E, device=device, generator=gen) - torch.log(-torch.log(torch.rand(PROMPT, E, device=device, generator=gen).clamp(1e-20, 1 - 1e-7)))).topk(TOPK, -1).indices,
          torch.softmax(torch.randn(PROMPT, TOPK, device=device, generator=gen), -1),
          torch.randperm(SLOTS, device=device, generator=gen)[:E].to(torch.int32),
          torch.randn(PROMPT, HIDDEN, dtype=torch.bfloat16, device=device, generator=gen))
workspace = torch.empty(max(moe.workspace_bytes(plan.workspace_specs(rows, torch.int64)) for rows in (*ROWS, PROMPT)), dtype=torch.uint8, device=device)
outs = {rows: torch.zeros(LAUNCHES, rows, HIDDEN, dtype=torch.bfloat16, device=device) for rows in ROWS}
prompt_out = torch.zeros(PROMPT, HIDDEN, dtype=torch.bfloat16, device=device)
some = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(1))[:64].tolist()
host = torch.empty(32 << 20, dtype=torch.uint8, pin_memory=True).random_(0, 256)
torch.cuda.synchronize()


def timed(run, times):
    a, b, spent = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
    for turn in range(times + 2):
        torch.cuda.synchronize()
        a.record()
        run()
        b.record()
        torch.cuda.synchronize()
        if turn > 1:
            spent.append(a.elapsed_time(b))
    return round(st.median(spent), 4)


def graph_of(run):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph


def measure(pool):
    fill = torch.Generator(device).manual_seed(7)
    for role in pool.weights:
        for array in role:
            if array is not None:
                for part in array.reshape(-1).view(torch.uint8).split(1 << 28):
                    part.random_(0, 256, generator=fill)
    weights = tuple(w[:3] + none[i] + w[5:] for i, w in enumerate(pool.weights))
    result = {}

    def decode(rows):
        for layer, (x, ids, share, slot_of) in enumerate(steps[rows]):
            plan.run(x, ids, share, weights, outs[rows][layer], workspace=workspace, expert_to_slot=slot_of)

    for rows in ROWS:
        decode(rows)
        graph = graph_of(lambda: decode(rows))
        result[f"decode {rows} rows, 40 layers"] = timed(graph.replay, 24)
        del graph
    result["prompt 2048 rows"] = timed(lambda: plan.run_l2_ticket_direct(
        prompt[0], prompt[1], prompt[2], weights, prompt_out, workspace=workspace, shared=prompt[4], expert_to_slot=prompt[3]), 12)
    tiles = pool.w13_tiles.reshape(-1).view(torch.uint8)
    size = tiles.numel() // SLOTS // 64 * 64
    parts = [tiles[slot * (tiles.numel() // SLOTS):][:size] for slot in some]
    words = [part[: size // 8 * 8].view(torch.int64) for part in parts]
    graph = graph_of(lambda: [word.sum() for word in words])
    result[f"read 64 slots, {size >> 20} MiB each"] = timed(graph.replay, 24)
    del graph
    result["bits"] = int(sum(out.view(torch.int16).to(torch.int64).sum() for out in outs.values())) ^ int(prompt_out.view(torch.int16).to(torch.int64).sum())
    result["copy to 64 slots"] = timed(lambda: [part.copy_(host[:size], non_blocking=True) for part in parts], 12)
    return result


torch.cuda.empty_cache()
soak = []  # the driver takes whole blocks that nobody holds before any smaller piece: they are used up first and kept
while available_gib() > SOAK_GIB + 0.25:
    soak.append(torch.zeros(128 << 20, dtype=torch.uint8, device=device))
print(f"soaked {len(soak) / 8:.1f} GiB, {available_gib():.1f} GiB available, free blocks {free_lists()}", flush=True)
ARMS = ["whole", "2 MiB", "pages"]
with open(OUT, "a", buffering=1) as log:
    for turn in range(TURNS):
        order = ARMS[turn % 3:] + ARMS[: turn % 3]
        for arm in order if turn % 2 == 0 else order[::-1]:
            start = time.monotonic()
            need = int((POOL_GIB + SPARE_GIB) * 2**30) // PAGE
            places, at, half = choose(arm, need)
            give_back(places)
            time.sleep(1.5)  # the lists of single pages that every processor keeps go back to the free lists
            before, lists = still_free(at), free_lists()
            pool = GlobalExpertSlotPool(meta, total_slots=SLOTS, slot_memory="device", device=device)
            pool._ensure_allocated()
            torch.cuda.synchronize()
            used = before - still_free(at)
            row = {"t": round(time.time(), 1), "turn": turn, "arm": arm, "half": half, "slots": SLOTS, "given_gib": round(len(places) * PAGE / 2**30, 2),
                   "free_before": lists, "share": round(used * PAGE / (SLOTS * slot_bytes), 3), **measure(pool)}
            del pool
            gc.collect()
            torch.cuda.empty_cache()
            for _ in range(40):  # until the driver has given the memory back
                if available_gib("MemFree") >= len(places) * PAGE / 2**30:
                    break
                time.sleep(0.1)
            take(0, held)
            row["took_s"] = round(time.monotonic() - start, 1)
            row["available_gib"] = round(available_gib(), 1)
            log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
