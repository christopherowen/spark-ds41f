# SPDX-License-Identifier: Apache-2.0
"""Recorded routes through GlobalExpertSlotPool and _reader.c, with pair_eviction off and on.
No engine, no reads, no GPU. From the root of the repository:

    PYTHONPATH=packages/spark_ds41 python3 experiments/2026-12-25-pair-eviction/replay.py RECORDINGS [MODE ...]

MODE: single, streams, later, start, simulated-rejections, cpu (default: all but cpu).
RECORDINGS is a folder, not part of this repository, with

    prose, benchmark, chat-1, chat-2, chats-1, chats-2 (.npz): `experts`, uint8 [step, layer, 48],
        one bit per expert that the step used in that layer, and `counted`, bool [step];
    rows-prose, rows-code, rows-chat (.npz): `tokens`, int32 [position], and `routes`,
        int16 [layer, position, 6], the experts of every token of a text.
"""
import argparse, importlib.util, time
from pathlib import Path

import numpy as np
import torch

from spark_ds41.expert_slots import _native, cache
from spark_ds41.expert_slots.hotlist import load_expert_hotlist

E = 384
parser = argparse.ArgumentParser()
parser.add_argument("recordings", type=Path)
parser.add_argument("modes", nargs="*")
parser.add_argument("--reader", help="a build of _reader.c, where _native.load() cannot build it")
args = parser.parse_args()
if args.reader:
    spec = importlib.util.spec_from_file_location("_expert_slots_reader", args.reader)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    _native.load = lambda: reader


def ordinary_memory(shape, dtype=torch.uint8, *, align=0, device=None):
    t = torch.zeros(shape, dtype=dtype)
    return t, t


cache.alloc_pinned_aligned = ordinary_memory
META = cache.ExpertPackMeta(  # tiny experts: only the choice of the slots matters here
    E, 8, 8, 8, 1, 1, 1, 0, 1, 1, 1, 0, 64, 8, 0, 16, 4096, 64, 8, 0, 8, 4096, True)
HOT = {layer: np.argsort(-counts, kind="stable") for layer, counts in load_expert_hotlist(E).items()}


def new_pool(slots, pair, layers=40):
    pool = cache.GlobalExpertSlotPool(
        META, total_slots=slots, half_life_steps=128.0, device="cpu", pair_eviction=pair)
    for layer in range(layers):
        view = pool.register_layer(meta=META, pack_path=Path("/nonexistent"))
        view.reserve_initial_slots(HOT[layer][: slots // layers + (layer < slots % layers)].tolist())
    return pool


def step(pool, routes, rows=False):
    """One decode step: routes[layer] holds expert ids, [row, 6] with rows. Returns the misses."""
    misses = 0
    for view, ids in zip(pool.views, routes):
        tick = pool.step_tick()
        if rows and len(ids) > 1:
            pool._record_step_heat_snapshot(view.view_id, ids)
        split = pool._mod.decode_split_routes(
            ids.ctypes.data, ids.size, 0, E, view.expert_to_slot_np.ctypes.data,
            view._hit_i32_np.ctypes.data, view._miss_i32_np.ctypes.data, view._combine_pos_np.ctypes.data,
            pool.slot_probationary.ctypes.data, pool.slot_last_call.ctypes.data, pool.slot_score.ctypes.data,
            view.expert_scores.ctypes.data, tick, pool.max_score, 1, pool.total_slots)
        if pool.pair_gain is not None:
            pool.update_pair_gain(view.view_id, ids.reshape(-1))
        missing = np.frombuffer(split[4], np.int32).tolist()
        if missing:
            hits = set(np.frombuffer(split[5], np.int32).tolist())
            pool.allocate_slots(view.view_id, missing, protected_slots=hits, stream_synced=True, tick=tick)
            misses += len(missing)
    return misses


def load(name):
    with np.load(args.recordings / f"{name}.npz") as f:
        return dict(f)


def ids(bits):
    return [np.flatnonzero(np.unpackbits(b, bitorder="little")).astype(np.int32) for b in bits]


def compare(name, slots, routes, counted, before=(), layers=40, rows=None):
    mean = []
    for pair in (False, True):
        pool = new_pool(slots, pair, layers)
        for r in before:
            step(pool, r)
        misses, last = [], None
        for t, r in enumerate(routes):
            if last:  # the pool's own rollback of the rejected rows of the step before
                pool._apply_rejected_counts_spans(np.array([last[0] - last[1]]), [(0, last[0])])
            misses.append(step(pool, r, rows is not None))
            last = rows and rows[t]
        mean.append(np.mean(np.array(misses)[counted]))
        pool.close()
    n = int(np.sum(counted)) if counted.dtype == bool else len(counted)
    print(f"{name:36s} {slots:6d} {n:6d} {mean[0]:9.2f} {mean[1]:9.2f} {100 * (mean[1] / mean[0] - 1):+7.1f}%", flush=True)


def simulated_rejections(text):
    """Steps of 1 to 4 rows. Every draft is accepted with a chance of 60%, up to three. After the
    first rejected one the rows take their routes from an earlier place of the text, where the
    same token was followed by a different one, as the routes of a wrong draft."""
    f = load(f"rows-{text}")
    tokens, routes, rng = f["tokens"].tolist(), f["routes"].astype(np.int32), np.random.RandomState(1)
    out, rows, at = [], [], 2000
    while at + 10 < len(tokens) and len(out) < 2500:
        good = 1
        while good <= 3 and rng.randint(0, 2**32, dtype=np.uint32) % 1000 < 600:
            good += 1
        used, end = list(range(at, at + good)), at + good - 1
        if good <= 3:
            wrong = [x for x in range(end - 1, 1, -1) if tokens[x] == tokens[end] and tokens[x + 1] != tokens[end + 1]]
            pick = next((x for x in wrong if tokens[x - 1] == tokens[end - 1]), wrong[0] if wrong else 0) + 1
            if pick > 1:
                used += [x for x in range(pick, pick + 4 - good) if x < at]
        out.append([np.ascontiguousarray(layer[used]) for layer in routes])
        rows.append((len(used), good))
        at += good
    return out, rows


def streams(n, steps):
    """n texts in one batch. Eight are the four, each a second time from its middle."""
    f = {k: load(k)["experts"] for k in ("chat-1", "chat-2", "chats-1", "chats-2")}
    parts = [(k, 0) for k in f] + [("chat-1", 440), ("chat-2", 440), ("chats-1", 900), ("chats-2", 900)]
    used = [np.take(f[k], np.arange(at, at + steps) % len(f[k]), axis=0) for k, at in parts[:n]]
    return [ids(bits) for bits in np.bitwise_or.reduce(used)]


modes = args.modes or ["single", "streams", "later", "start", "simulated-rejections"]
if modes != ["cpu"]:
    print(f"{'missing experts per step':36s} {'slots':>6s} {'steps':>6s} {'off':>9s} {'on':>9s} {'change':>8s}")
for slots in (5288, 10240):
    for name in ("prose", "benchmark", "chat-1", "chat-2", "chats-1", "chats-2") if "single" in modes else ():
        f = load(name)
        compare(name, slots, [ids(b) for b in f["experts"]], f["counted"])
    for n in (2, 4, 8) if "streams" in modes else ():
        compare(f"{n} streams", slots, streams(n, 800), np.arange(100, 800))
    for name, others in (("chat-1", ("chats-1", "chats-2", "chat-2")), ("chat-2", ("chats-1", "chats-2", "chat-1")),
                         ("chats-1", ("chat-1", "chat-2", "chats-2"))) if "later" in modes else ():
        before = [ids(b) for o in others for b in load(o)["experts"]]
        compare(f"{name} after {len(before)} other steps", slots, [ids(b) for b in load(name)["experts"][:870]], np.arange(870), before)
    for name in ("benchmark", "chat-1", "chat-2", "chats-1", "chats-2") if "start" in modes else ():
        compare(f"{name}, first 120 steps", slots, [ids(b) for b in load(name)["experts"][:120]], np.arange(120))
    for text in ("prose", "code", "chat") if "simulated-rejections" in modes else ():
        routes, rows = simulated_rejections(text)  # 20 layers were recorded, so half the slots
        compare(f"{text}, simulated rejections", slots // 2, routes, np.arange(250, len(routes)), layers=20, rows=rows)
if "cpu" in modes:
    texts = {n: streams(int(n[0]), 600) if n[0] in "48" else [ids(b) for b in load(n)["experts"][:600]]
             for n in ("benchmark", "chat-1", "4 streams", "8 streams")}
    print("update_pair_gain alone, ms per step of 40 layers: text, experts per layer, mean")
    for name, routes in texts.items():
        pool, ms = new_pool(5288, True), []
        for r in routes:
            t0 = time.perf_counter()
            for layer, used in enumerate(r):
                pool.update_pair_gain(layer, used)
            ms.append(1e3 * (time.perf_counter() - t0))
        print(f"{name:10s} {np.mean([len(x) for r in routes for x in r]):5.1f} {np.mean(ms[50:]):7.3f}", flush=True)
        pool.close()
    print("routing and victims, ms per step of 40 layers: slots, text, then off, on, on, off")
    for slots in (5288, 10240):
        for name, routes in texts.items():
            each = []
            for pair in (False, True, True, False):
                pool, ms = new_pool(slots, pair), []
                for r in routes:
                    t0 = time.perf_counter()
                    step(pool, r)
                    ms.append(1e3 * (time.perf_counter() - t0))
                each.append(np.mean(ms[150:]))
                pool.close()
            print(f"{slots:6d} {name:10s} " + " ".join(f"{x:7.3f}" for x in each), flush=True)
