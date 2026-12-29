"""pytest -p plan_watch: when a step's result is wrong, which expert is wrong, and what happened to its slot before.

It waits for nothing before the failure. FIX=NAME[,NAME] waits for the GPU after that method of the pool or view, FIX=before:NAME before it.
"""
import os
import sys

import numpy as np
import torch

from spark_ds41.expert_slots import cache

Pool, View = cache.GlobalExpertSlotPool, cache.PooledLayerSlotView
fixes = os.environ.get("FIX", "").split(",")
history, steps, inside = [], [0], [False]
equal, run = torch.equal, View.run


def note(pool, what, slots=None):
    history.append((steps[0], what, slots, "GPU idle" if torch.cuda.current_stream().query() else "GPU BUSY"))


def wrap(owner, name, describe):
    real = getattr(owner, name)

    def call(self, *args, **kw):
        if inside[0]:
            return real(self, *args, **kw)
        if f"before:{name}" in fixes:
            torch.cuda.synchronize()
        before = (self.mapped_slots, self.lent_slots) if isinstance(self, Pool) else None
        out = real(self, *args, **kw)
        what = describe(self, args, kw, out, before)
        if what:
            note(self, f"{name}: {what[0]}", what[1])
        if name in fixes:
            torch.cuda.synchronize()
        return out

    setattr(owner, name, call)


def gave(self, args, kw, out, before):
    return f"layer {args[0]}", {int(s): int(e) for e, s in zip(*out)}


def changed(self, args, kw, out, before):
    now = (self.mapped_slots, self.lent_slots)
    if now != before:
        return f"{args}, mapped and lent {before} -> {now}", range(min(now[0] - now[1], before[0] - before[1]), max(now[0], before[0]))


owners = {}


def emptied(self, args, kw, out, before):
    now = {s: (int(self.slot_owner_layer[s]), int(self.slot_owner_expert[s])) for s in range(args[0])}
    was = owners.pop(id(self))
    moved = {s: v for s, v in now.items() if v != was[s] and v[0] >= 0}
    return f"{args}, {len(moved)} moved", {**{s: "a move wrote it" for s in moved}, **{s: "emptied" for s in range(*args)}}


real_empty = Pool._empty_slots


busy = []


def remembered(self, first, end):
    if os.environ.get("DELAY"):  # the GPU has work left when the experts move
        busy[:] = busy or [torch.randn(4096, 4096, device="cuda")]
        for _ in range(int(os.environ["DELAY"])):
            busy[0] @ busy[0]
    owners[id(self)] = {s: (int(self.slot_owner_layer[s]), int(self.slot_owner_expert[s])) for s in range(end)}
    return real_empty(self, first, end)


Pool._empty_slots = remembered
wrap(Pool, "_empty_slots", emptied)
wrap(Pool, "allocate_slots", gave)
for method in ("_lend_slots", "return_scratch", "_release_memory", "_take_memory_back", "_lend_to_step"):
    if hasattr(Pool, method):
        wrap(Pool, method, changed)


def ran(self, plan, x, ids, *args, **kw):
    if not inside[0]:
        steps[0] += 1
        note(self.pool, f"step {steps[0]}: layer {self.view_id}, {ids.shape[0]} rows")
    return run(self, plan, x, ids, *args, **kw)


def compared(a, b):
    same = equal(a, b)
    f = sys._getframe(1)
    if same or f.f_code.co_name != "step" or inside[0]:
        return same
    inside[0] = True
    v = f.f_locals
    n, lid, ids, view = v["n"], v["lid"], v["ids"], v["views"][v["lid"]]
    pool, wrong = view.pool, (a != b).any(1)
    print(f"WRONG in step {steps[0]}: layer {lid}, {int(wrong.sum())} of {n} rows, {int((a != b).sum())} of {a.numel()} values")
    bad = []
    for e in np.unique(ids.cpu().numpy()).tolist():
        one, got, want = torch.where(ids == e, ids, -1), torch.empty_like(a), torch.empty_like(a)
        v["plan"].run(v["part"], one, v["tw"][:n], view.weights, got, workspace=None, shared=v["shared"][:n], expert_to_slot=view.expert_to_slot_gpu, wait_w2=None)
        v["ref_plan"].run(v["part"], one, v["tw"][:n], v["refs"][lid], want, shared=v["shared"][:n])
        torch.cuda.synchronize()
        if not equal(got, want):
            bad.append(e)
    print(f"   experts that are wrong in their slots now: {[(e, int(view.expert_to_slot_np[e])) for e in bad]}; mapped {pool.mapped_slots}, lent {pool.lent_slots}, "
          f"bytes of a slot {[getattr(x, 'nbytes', x.size) // pool.total_slots for x in pool._mapped_arrays]}")
    for e in bad[:4]:
        s = int(view.expert_to_slot_np[e])
        print(f"   slot {s}, expert {e}:")
        for when, what, slots, gpu in [h for h in history if h[2] is None or s in h[2]][-14:]:
            print(f"     step {when}, {gpu}: {what}" + (f", expert or state {slots[s]}" if isinstance(slots, dict) else ""))
    sys.stdout.flush()
    inside[0] = False
    return same


View.run, torch.equal = ran, compared
