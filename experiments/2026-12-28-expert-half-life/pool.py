"""The real GlobalExpertSlotPool on recorded steps, without an engine, reads or a GPU.

RUNS holds the recordings of experiments/2026-12-28-draft-price-by-experts (branch exp/2026-12-28-draft-price-by-experts):
MODE.pkl and MODE/client.json for `natural` (the engine as it is) and `all` (every draft verified, one token a step kept).
"""
import json, pickle
from pathlib import Path

import numpy as np
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.hotlist import load_expert_hotlist

E, LAYERS = 384, 40


def ordinary_memory(shape, dtype=torch.uint8, *, align=0, device=None):
    t = torch.zeros(shape, dtype=dtype)
    return t, t


cache.alloc_pinned_aligned = ordinary_memory
META = cache.ExpertPackMeta(  # tiny experts: only the choice of the slots matters here
    E, 8, 8, 8, 1, 1, 1, 0, 1, 1, 1, 0, 64, 8, 0, 16, 4096, 64, 8, 0, 8, 4096, True)
HOT = {layer: np.argsort(-counts, kind="stable") for layer, counts in load_expert_hotlist(E).items()}


def load(runs, mode):
    """One dict per answer: its prompt's experts by layer, and its steps in order."""
    asked = json.load(open(Path(runs) / mode / "client.json"))["requests"]
    answers = [dict(name=a["name"], prefill=[], prompt=None, steps=[]) for a in asked]
    starts = np.array([a["started"] for a in asked])
    with open(Path(runs) / f"{mode}.pkl", "rb") as f:
        while True:
            try:
                kind, t, *rest = pickle.load(f)
            except EOFError:
                break
            i = int(np.searchsorted(starts, t)) - 1
            if i < 0:
                continue  # the engine's own warm-up
            if kind == "prefill":
                answers[i]["prefill"].append((rest[0], rest[2].astype(np.int32)))
                continue
            s = rest[0]
            if not s["staged"]:
                continue
            seq, n, _ = (int(v) for v in s["misc"])
            if seq == n:  # a prompt of at most 32 tokens takes the path of a decode step
                answers[i]["prompt"] = np.stack([r[:n] for r in s["routes"]])
                continue
            answers[i]["steps"].append(dict(
                t=s["t"], at=seq - n, n=n, live=int((s["routes"][0][:, 0] >= 0).sum()), ids=s["ids"][:n].astype(np.int64),
                conf=s["conf"][: n - 1].astype(float), routes=np.stack([r[:n] for r in s["routes"]]),
                missing=sum(len(m) for m in s["missing"]), held=s["held"], hits=s["guess_hits"]))
    return answers


def new_pool(slots, half_life=128.0, window=0.5):
    pool = cache.GlobalExpertSlotPool(META, total_slots=slots, half_life_steps=half_life, device="cpu", pair_eviction=True,
                                      lru_window_frac=window)
    for layer in range(LAYERS):
        view = pool.register_layer(meta=META, pack_path=Path("/nonexistent"))
        view.reserve_initial_slots(HOT[layer][: slots // LAYERS + (layer < slots % LAYERS)].tolist())
    return pool


def prompt(pool, answer):
    for layer, ids in answer["prefill"]:
        view = pool.views[layer]
        tick = pool.step_tick(is_prefill=True)
        slots = view.expert_to_slot_np[ids]
        have = slots >= 0
        pool.touch_hits(view.view_id, ids[have].astype(np.intp), slots[have].astype(np.intp), is_prefill=True, tick=tick)
        if (~have).any():
            pool.allocate_slots(view.view_id, ids[~have].tolist(), protected_slots=set(slots[have].tolist()),
                                is_prefill=True, stream_synced=True, tick=tick)
    if answer["prompt"] is not None:
        step(pool, answer["prompt"])
        pool._step_heat_journal.clear()  # nothing of a prompt is rejected


def step(pool, routes, early=None):
    """A decode step of routes [layer, row, 6]. Returns the missing experts of each layer. ``early`` maps the slots of
    experts read before the step to their layers: they stay until their layer has run."""
    missed = []
    for view, ids in zip(pool.views, routes):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        tick = pool.step_tick()
        if len(ids) > 1:
            pool._record_step_heat_snapshot(view.view_id, ids)
        split = pool._mod.decode_split_routes(
            ids.ctypes.data, ids.size, 0, E, view.expert_to_slot_np.ctypes.data,
            view._hit_i32_np.ctypes.data, view._miss_i32_np.ctypes.data, view._combine_pos_np.ctypes.data,
            pool.slot_probationary.ctypes.data, pool.slot_last_call.ctypes.data, pool.slot_score.ctypes.data,
            view.expert_scores.ctypes.data, tick, pool.max_score, 1, pool.total_slots)
        pool.update_pair_gain(view.view_id, ids.reshape(-1))
        missing = np.frombuffer(split[4], np.int32).tolist()
        if missing:
            keep = set(np.frombuffer(split[5], np.int32).tolist())
            if early:
                keep |= {slot for slot, layer in early.items() if layer > view.view_id}
            pool.allocate_slots(view.view_id, missing, protected_slots=keep, stream_synced=True, tick=tick)
        missed.append(missing)
    return missed


def rejected(pool, rows, kept):
    """The pool's own correction once it is known that only the first ``kept`` rows of the step before were accepted."""
    pool._apply_rejected_counts_spans(np.array([rows - kept]), [(0, rows)])


def step_time(answers):
    """Milliseconds a step takes: fixed, per row and per missing expert, from the recorded steps."""
    x, y = [], []
    for a in answers:
        for s, nxt in zip(a["steps"], a["steps"][1:]):
            if 0.01 < nxt["t"] - s["t"] < 0.6:
                x.append((1.0, s["live"], s["missing"])); y.append(1e3 * (nxt["t"] - s["t"]))
    x, y = np.array(x), np.array(y)
    w = np.linalg.lstsq(x, y, rcond=None)[0]
    keep = np.abs(y - x @ w) < 5 * np.std(y - x @ w)
    return np.linalg.lstsq(x[keep], y[keep], rcond=None)[0], float(y[keep].mean())
