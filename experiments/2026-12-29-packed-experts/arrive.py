#!/usr/bin/env python3
"""arrive.py FILE[@LEAST]...   How long does a layer take whose experts partly come from the drive? In the image.

Each argument is a prepared file of one layer; visits with at least LEAST missing experts (packed.PACKED_FROM if not given) use NAME.packed beside it if there is one. For every file the experts of a decode step (ROWS rows of 6
experts) run with the kernels and slots of serving; some of them are not in memory. Timed is the whole call until the GPU has finished, one layout after the
other in turns, with the same choice of experts. AHEAD=ms puts a kernel of that length in front, as the layer's attention would be."""
import os, sys, time
from pathlib import Path
import numpy as np, torch
from spark_ds41.expert_slots import packed
from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool
from spark_ds41.tilelang import linear, moe

packed.UNPACK_MOST = int(os.environ.get("MOST", packed.UNPACK_MOST))
SLOTS, ROWS, TURNS = 150, int(os.environ.get("ROWS", 6)), int(os.environ.get("TURNS", 60)); AHEAD = float(os.environ.get("AHEAD", 0)); arms = [(Path(a.partition("@")[0]), int(a.partition("@")[2] or packed.PACKED_FROM)) for a in sys.argv[1:]]; MISSING = [int(n) for n in os.environ.get("MISSING", "0 1 2 3 5 8 12").split()]
plan = moe.MoeExpertsV41Plan(384, 6, 5120, 2304, swiglu_limit=10.0, out_dtype=torch.bfloat16, num_slots=SLOTS, slot_map=True, world_size=1); plan.declare_kernels(); meta = ExpertPackMeta.from_plan(plan)
pools = []
for file, packed.PACKED_FROM in arms:
    pool = GlobalExpertSlotPool(meta, total_slots=SLOTS, half_life_steps=32.0, prefill_protect_rows=8); view = pool.register_layer(meta=meta, pack_path=file); pool.finalize_allocation(); view.preload_experts_from_disk(list(range(SLOTS - 10))); held = packed.open_packed(file)
    pools.append((f"{file.parent.name}, {100 * (1 - held.info['packed_bytes'] / held.info['plain_bytes']):.2f}% smaller from {packed.PACKED_FROM} on" if held else file.parent.name, pool, view))
big = torch.randint(0, 255, (1 << 28,), dtype=torch.int32, device="cuda"); x = linear.cast_mxfp8(torch.randn(ROWS, 5120, dtype=torch.bfloat16, device="cuda")); tw = torch.full((ROWS, 6), 1 / 6, device="cuda"); shared = torch.zeros(ROWS, 5120, dtype=torch.bfloat16, device="cuda")
def visit(view, ids):
    out = torch.empty(ROWS, 5120, dtype=torch.bfloat16, device="cuda"); ids = torch.from_numpy(ids).cuda(); torch.cuda.synchronize(); t = time.perf_counter()
    if AHEAD: big[: int(AHEAD * 5.6e7)].amax()
    view.run(plan, x, ids, tw, out, shared=shared); torch.cuda.synchronize(); return (time.perf_counter() - t) * 1e3, out
rng = np.random.default_rng(1)
for missing in MISSING:
    times = {name: [] for name, _, _ in pools}
    for turn in range(TURNS + 5):
        have = [set(view.resident_experts()) for _, _, view in pools]; both = sorted(set.intersection(*have)); gone = sorted(set(range(384)) - set.union(*have)); unique = min(ROWS * 6, max(30, 4 * ROWS))
        chosen = np.concatenate([rng.choice(gone, missing, replace=False), rng.choice(both, unique - missing, replace=False)]) if missing else rng.choice(both, unique, replace=False)
        while True:
            ids = np.stack([rng.choice(chosen, 6, replace=False) for _ in range(ROWS)]).astype(np.int32)
            if ROWS * 6 >= unique: ids.ravel()[rng.permutation(ROWS * 6)[:unique]] = rng.permutation(chosen)
            if all(len(set(row)) == 6 for row in ids): break
        outs = []
        for name, _, view in (pools if turn % 2 else pools[::-1]): ms, out = visit(view, ids); times[name].append(ms); outs.append(out)
        assert all(torch.equal(outs[0], o) for o in outs[1:]), "the outputs differ"
        time.sleep(0.002)
    print(f"{missing:2} missing: " + "; ".join(f"{name}: {np.median(v[5:]):6.3f} ms (mean {np.mean(v[5:]):6.3f})" for name, v in times.items()), flush=True)
for name, pool, _ in pools: s = pool._mod.stats(pool._reader); print(name, {k: s[k] for k in ("total_bytes_read", "pieces_unpacked", "unpack_launches", "copy_wait_ns")})
