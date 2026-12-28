"""Times the decode expert kernels with a layer's experts in one memory half against both. In the engine's image, one GPU, no engine.

    expert_halves.py EXPERTS OUT      EXPERTS: directory of layer_NNN.bin; OUT: directory shared with gate.sh, which looks up addresses
"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch

from spark_ds41.direct_io import direct_loader
from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool
from spark_ds41.tilelang import expert_offload, linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan, workspace_bytes

EXPERTS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
E, TOPK, HIDDEN, INTER, LAYERS, ROWS = 384, 6, 5120, 2304, 40, 6
SLOTS, RETURNED = 5472, 526  # of tp1-4k.json; the last 526 have no memory yet when the engine is up
DENSE, FLUSH, CHUNK, BORDER = 11 << 30, 512 << 20, 65536, 0x1080000000
LIVE, MISSES, MOST = (2, 3, 4), 2, 15
ROUNDS, REPEATS = 6, 16
ARMS = ("any", "mixed 1", "mixed 2", "same", "cross")
HIT_LAYERS, MISS_LAYERS = 15.3, 24.7
device = torch.device("cuda", 0)
rng = np.random.default_rng(20261228)


def say(*what):
    print(time.strftime("%H:%M:%S", time.gmtime()), *what, flush=True)


# ---- the kernels and the pool, as the engine makes them -------------------------------------------------------------

plan = MoeExpertsV41Plan(E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,),
                         world_size=1, num_slots=SLOTS, slot_map=True)
decode_only = {k: v for k, v in plan.kernels().items() if not k.startswith(("mid_", "prefill_", "tall_"))}
plan.kernels = lambda: decode_only
plan._dispatches = lambda: tuple(plan.decode_dispatch.values())
plan.declare_kernels()
say("kernels ready:", *decode_only)

sponge = direct_loader._allocate_order13_sponge(device, required_bytes=DENSE)
dense = torch.empty(DENSE, dtype=torch.uint8, device=device)
dense[:: 1 << 21].zero_()
say(f"sponge {sum(t.numel() for t in sponge) / 2**30:.1f} GiB, dense {DENSE / 2**30:.0f} GiB")
sponge.clear()
torch.cuda.empty_cache()
meta = ExpertPackMeta.from_plan(plan)
pool = GlobalExpertSlotPool(meta, total_slots=SLOTS, slot_memory="device", prefill_memory_slots=RETURNED, device=device)
views = [pool.register_layer(meta=meta, pack_path=EXPERTS / f"layer_{layer:03d}.bin") for layer in range(LAYERS)]
for view in views:
    view._ensure_file_registered()
MAPPED = pool.mapped_slots
say(f"pool: {MAPPED} slots with memory, {(meta.w13_tiles_slot_bytes + meta.w2_tiles_slot_bytes) * MAPPED / 2**30:.1f} GiB of tiles")
flush = torch.ones(FLUSH // 8, dtype=torch.int64, device=device)


# ---- which half each slot lies in -----------------------------------------------------------------------------------

def upper_share():
    """[slots, 2]: the share of a slot's W1/W3 and W2 tiles in the upper half. gate.sh finds the marks in physical memory."""
    magic = 0x5EED000000000000 | time.time_ns() & 0xFFFFFFFFFFFF
    counts, first = [], 0
    for tiles, size in ((pool.w13_tiles, meta.w13_tiles_slot_bytes), (pool.w2_tiles, meta.w2_tiles_slot_bytes)):
        assert size % CHUNK == 0
        words = tiles.reshape(-1).view(torch.int64)[: MAPPED * size // 8]
        n = MAPPED * size // CHUNK
        words[:: CHUNK // 8] = magic
        words[1 :: CHUNK // 8] = torch.arange(first, first + n, device=device)
        counts.append((first, n))
        first += n
    flush.sum().item()
    torch.cuda.synchronize()
    (OUT / "magic.new").write_text(f"{magic:x}")
    (OUT / "magic.new").rename(OUT / "magic")
    while not (OUT / "marks").exists():
        time.sleep(0.2)
    address = np.zeros(first, np.int64)
    for line in open(OUT / "marks"):
        chunk, at = line.split()
        address[int(chunk)] = int(at, 16)
    (OUT / "marks").unlink()
    say(f"found {np.count_nonzero(address)} of {first} chunks")
    assert np.count_nonzero(address) > 0.999 * first
    upper = np.where(address > 0, address >= BORDER, np.nan)
    return np.stack([np.nanmean(upper[a : a + n].reshape(MAPPED, -1), axis=1) for a, n in counts], 1)


share = upper_share()
np.save(OUT / "share.npy", share)
whole = ((share == 0) | (share == 1)).all(1)
kinds = {(a, b): np.flatnonzero((share[:, 0] == a) & (share[:, 1] == b)) for a in (0, 1) for b in (0, 1)}
say("slots by half of W1/W3 and of W2 (U upper, L lower):", {"LU"[a] + "LU"[b]: len(v) for (a, b), v in kinds.items()},
    f"in pieces {(~whole).sum()}")


# ---- experts, routes and slots of a round ---------------------------------------------------------------------------

def draw():
    """Per layer: 15 experts, and for each arm a slot for each of them."""
    left = {k: list(rng.permutation(v)) for k, v in kinds.items()}
    slots = {arm: np.zeros((LAYERS, MOST), np.int64) for arm in ARMS}
    halves = {}
    for arm, wanted in (("same", ((0, 0), (1, 1))), ("cross", ((0, 1), (1, 0)))):
        used = []
        for layer in range(LAYERS):  # from the kind with more slots left
            kind = max(wanted, key=lambda k: len(left[k]))
            assert len(left[kind]) >= MOST, f"too few slots for {arm}"
            slots[arm][layer] = [left[kind].pop() for _ in range(MOST)]
            used.append("LU"[kind[0]] + "LU"[kind[1]])
        halves[arm] = {k: used.count(k) for k in set(used)}
    taken = np.concatenate([slots["same"].ravel(), slots["cross"].ravel()])
    rest = rng.permutation(np.setdiff1d(np.flatnonzero(whole), taken))
    for i, arm in enumerate(("mixed 1", "mixed 2")):
        slots[arm][:] = rest[i * LAYERS * MOST : (i + 1) * LAYERS * MOST].reshape(LAYERS, MOST)
    others = np.setdiff1d(np.arange(MAPPED), np.concatenate([taken, rest[: 2 * LAYERS * MOST]]))
    split = np.flatnonzero(~whole)  # as many of them as a draw from all slots would have
    n = rng.binomial(LAYERS * MOST, len(split) / MAPPED)
    pick = np.concatenate([rng.choice(split, n, replace=False),
                           rng.choice(np.setdiff1d(others, split), LAYERS * MOST - n, replace=False)])
    slots["any"][:] = rng.permutation(pick).reshape(LAYERS, MOST)
    experts = np.stack([rng.choice(E, MOST, replace=False) for _ in range(LAYERS)])
    return experts, slots, halves


def routes(live):
    """[layers, rows, 6] places in a layer's experts: six new ones, then three known and three new a row. Dead rows are -1."""
    out = np.full((LAYERS, ROWS, TOPK), -1)
    for layer in range(LAYERS):
        out[layer, 0] = rng.permutation(6)
        for row in range(1, live):
            seen = 6 + 3 * (row - 1)
            out[layer, row] = rng.permutation(np.concatenate([rng.choice(seen, 3, replace=False), np.arange(seen, seen + 3)]))
    return out


x = [linear.cast_mxfp8(torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device)) for _ in range(LAYERS)]
shared = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
weight = torch.softmax(torch.randn(ROWS, TOPK, device=device), -1)
out = torch.zeros(LAYERS, ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
y_all = torch.zeros(ROWS * TOPK, HIDDEN, dtype=torch.bfloat16, device=device)
workspace = torch.empty(workspace_bytes(plan.workspace_specs(ROWS, torch.int64)), dtype=torch.uint8, device=device)


def on_gpu(a, dtype=torch.int64):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dtype)


def layer_without_misses(layer, ids, maps):
    plan.run(x[layer], ids["all"][layer], weight, views[layer].weights, out[layer], workspace=workspace, shared=shared,
             expert_to_slot=maps[layer])


def layer_with_misses(layer, ids, maps):
    for part in ("hits", "misses"):
        dispatch, layout, y = plan.run_routed(x[layer], ids[part][layer], weight, views[layer].weights, workspace=workspace,
                                              expert_to_slot=maps[layer])
        expert_offload.copy_valid_routes(y, layout["route_pos"], y_all, HIDDEN)
    dispatch.combine(y_all, {"route_pos": ids["places"][layer], "layout_weights": layout["layout_weights"]}, out[layer], shared=shared)


PATHS = {"no miss": (layer_without_misses, ("decode_w13_1bit",), ("decode_w2_1bit",)),
         "misses": (layer_with_misses, ("late_gate_up", "gate_up", "swiglu"), ("late_down", "down"))}


spare = torch.zeros(1, device=device)


def nothing(*_, **__):
    """In place of a kernel that is left out. It must be a kernel: ``decode_w2_1bit`` reads its tiles before it waits, which is safe
    only when the dispatch is over by then; if not, it leaves its counters of finished routes wrong for every later call."""
    spare.add_(1)


def counters_left():
    return int(torch.count_nonzero(plan._decode_done_cnt))


def sweep(run, ids, maps):
    """Milliseconds of the 40 layers on the GPU, and of handing them to it."""
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    flush.sum()
    begin.record()
    t0 = time.perf_counter()
    for layer in range(LAYERS):
        run(layer, ids, maps)
    end.record()
    host = time.perf_counter() - t0
    end.synchronize()
    return begin.elapsed_time(end), host * 1e3


def check(ids, maps, experts, slots, live):
    """Where the outputs of the arms differ: in the slots' bytes, or in how the kernels follow each other."""
    for tiles, size, name in ((pool.w13_tiles, meta.w13_tiles_slot_bytes, "W1/W3"), (pool.w2_tiles, meta.w2_tiles_slot_bytes, "W2")):
        words = tiles.reshape(-1).view(torch.int64)[: MAPPED * size // 8].view(MAPPED, -1)
        for arm in ARMS[1:]:
            bad = [(layer, i) for layer in range(LAYERS) for i in range(MOST)
                   if not torch.equal(words[int(slots["any"][layer, i])], words[int(slots[arm][layer, i])])]
            if bad:
                say(f"live {live}: {name} tiles of `{arm}` differ from `any` for (layer, expert) {bad[:8]}, {len(bad)} in all")
    for path, (run, _, _) in PATHS.items():
        def outputs(arm, wait, cold):
            if cold:
                flush.sum()
            for layer in range(LAYERS):
                run(layer, ids, maps[arm])
                if wait:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            return out[:, :live].clone()
        if path == "no miss" and live == 3 and os.environ["CHECK"] == "2":  # what leaving out W1/W3 without a kernel in its place does
            kernel, plan.decode_w13_1bit = plan.decode_w13_1bit, lambda *_: None
            for _ in range(20):
                outputs("any", False, True)
            plan.decode_w13_1bit = kernel
            say(f"W2 straight after the dispatch, 20 sweeps: {counters_left()} counters left over")
            plan._decode_done_cnt.zero_()
        reference = outputs("any", True, False)
        for cold in (False, True):
            for wait in (True, False):
                wrong = 0
                for arm in ARMS * 8:
                    got = outputs(arm, wait, cold)
                    if torch.equal(got, reference):
                        continue
                    wrong += 1
                    if wrong > 4:
                        continue
                    for layer in torch.nonzero((got != reference).flatten(1).any(1)).flatten().tolist():
                        rows, cols = torch.nonzero(got[layer] != reference[layer], as_tuple=True)
                        gap = (got[layer].float() - reference[layer].float()).abs().max().item()
                        say(f"  `{arm}` layer {layer}: rows {sorted(set(rows.tolist()))}, {len(cols)} values in columns {cols.min()}..{cols.max()} "
                            f"(blocks of 128: {sorted(set((cols // 128).tolist()))[:12]}), off by {gap:.3g} at most, values up to {reference[layer].float().abs().max():.3g}")
                say(f"live {live}, {path}, {'cold' if cold else 'warm'} cache, {'waiting' if wait else 'not waiting'} after each layer: {wrong} of {8 * len(ARMS)} sweeps differ")


# ---- rounds ---------------------------------------------------------------------------------------------------------

results = {}  # (path, live rows, part) -> one {arm: median ms} a round
hosts, differ, placed = [], 0, []
for number in range(ROUNDS):
    experts, slots, halves = draw()
    placed.append(halves)
    t0 = time.perf_counter()
    for arm in ARMS:
        pool._read_experts(pool._reader, [(views[layer].file_idx, int(e), int(s)) for layer in range(LAYERS)
                                          for e, s in zip(experts[layer], slots[arm][layer])])
    pool.sync_copies()
    torch.cuda.synchronize()
    say(f"round {number + 1}: {len(ARMS) * LAYERS * MOST} experts read in {time.perf_counter() - t0:.1f} s; layers by half {halves}")
    maps = {}
    for arm in ARMS:
        table = np.full((LAYERS, E), -1)
        np.put_along_axis(table, experts, slots[arm], 1)
        maps[arm] = on_gpu(table, torch.int32)
    for live in LIVE:
        place = routes(live)
        named = np.where(place >= 0, np.take_along_axis(experts, place.reshape(LAYERS, -1).clip(0), 1).reshape(place.shape), -1)
        missing = place >= 6 + 3 * (live - 1) - MISSES
        ids = {"all": on_gpu(named), "hits": on_gpu(np.where(missing, -1, named)), "misses": on_gpu(np.where(missing, named, -1)),
               "places": on_gpu(np.where(place >= 0, np.arange(ROWS * TOPK).reshape(ROWS, TOPK), -1), torch.int32)}
        if os.environ.get("CHECK"):
            check(ids, maps, experts, slots, live)
            continue
        for path, (run, w13, w2) in PATHS.items():
            for part, off in (("both", ()), ("W1/W3", w2), ("W2", w13)) if live == 3 else (("both", ()),):
                kept = {k: getattr(plan, k) for k in off if hasattr(plan, k)}
                for k in kept:
                    setattr(plan, k, nothing)
                seen, ms = {}, {arm: [] for arm in ARMS}
                for repeat in range(-2, REPEATS):  # the first two warm up and compare the outputs
                    for arm in rng.permutation(ARMS):
                        gpu, host = sweep(run, ids, maps[arm])
                        if repeat >= 0:
                            ms[arm].append(gpu)
                            hosts.append((host, gpu))
                        elif not off:
                            seen[arm] = out[:, :live].clone()
                if seen:
                    wrong = [arm for arm in ARMS if not torch.equal(seen["any"], seen[arm])]
                    differ += len(wrong)
                    if wrong:
                        say(f"round {number + 1}, {path}, {live} live rows: outputs differ from `any` for {wrong}")
                    assert seen["any"].float().abs().sum() > 0
                for k, kernel in kept.items():
                    setattr(plan, k, kernel)
                assert counters_left() == 0, f"{path}, {part}: counters of finished routes left over"
                results.setdefault((path, live, part), []).append({arm: float(np.median(v)) for arm, v in ms.items()})


if os.environ.get("CHECK"):
    say("checked")
    raise SystemExit

# ---- table ----------------------------------------------------------------------------------------------------------

T95 = {5: 2.571, 4: 2.776, 3: 3.182, 2: 4.303, 1: 12.71}[ROUNDS - 1]


def mean(values):
    v = np.asarray(values)
    return f"{v.mean():+.2f} ± {T95 * v.std(ddof=1) / math.sqrt(len(v)):.2f}"


def saved(rounds, arm):
    """Milliseconds a step of 40 layers gains against ``mixed``, one number a round."""
    return np.array([(r["mixed 1"] + r["mixed 2"]) / 2 - r[arm] for r in rounds])


lines = ["| path | live rows | part | " + " | ".join(ARMS) + " | `same` saves | `cross` saves | `mixed 1` - `mixed 2` |",
         "|---|---:|---|" + "---:|" * (len(ARMS) + 3)]
for (path, live, part), rounds in results.items():
    lines.append(f"| {path} | {live} | {part} | " + " | ".join(f"{np.mean([r[a] for r in rounds]):.2f}" for a in ARMS)
                 + f" | {mean(saved(rounds, 'same'))} | {mean(saved(rounds, 'cross'))} | {mean([r['mixed 1'] - r['mixed 2'] for r in rounds])} |")
lines.append("")
for arm in ("same", "cross"):
    for live in LIVE:
        step = (HIT_LAYERS * saved(results["no miss", live, "both"], arm) + MISS_LAYERS * saved(results["misses", live, "both"], arm)) / LAYERS
        lines.append(f"step with {live} live rows, {HIT_LAYERS} layers without a miss and {MISS_LAYERS} with: `{arm}` saves {mean(step)} ms")
lines.append(f"outputs that differ between arms: {differ}")
late = [h > g for h, g in hosts]
lines.append(f"handing over took longer than the GPU's work in {sum(late)} of {len(late)} sweeps (median {np.median([h for h, _ in hosts]):.1f} ms)")
print("\n".join(lines))
(OUT / "table.md").write_text("\n".join(lines) + "\n")
json.dump({"results": [dict(path=p, live=l, part=q, rounds=r) for (p, l, q), r in results.items()], "layers_by_half": placed,
           "slots": {"LU"[a] + "LU"[b]: len(v) for (a, b), v in kinds.items()}, "in_pieces": int((~whole).sum())},
          open(OUT / "timing.json", "w"), indent=1)
