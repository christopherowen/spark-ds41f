"""Times the decode expert kernels over 40 layers with W1/W3, W2 and the small buffers each in a chosen half of the DRAM.
In the engine's image, one GPU, no engine; started by kernels.sh.

    placed_experts.py EXPERTS OUT      EXPERTS: directory of layer_NNN.bin; OUT: directory shared with kernels.sh, which looks up addresses

A slot region is 608 slots whose W1/W3 lie in one half and whose W2 lie in one half: UL has W1/W3 in the upper and W2 in the lower one. "sL" has W1/W3
in small pieces. The arm "mixed" draws from the four pure regions. Every arm runs twice, with the kernels' other buffers (inputs, outputs, scale codes,
workspace) in the upper half (/U) and in the lower (/L).
"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from placed import GRANULE, Memory
from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool
from spark_ds41.tilelang import expert_offload, linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan, workspace_bytes

EXPERTS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
E, TOPK, HIDDEN, INTER, LAYERS, ROWS = 384, 6, 5120, 2304, 40, 6
REGIONS, REGION = ["UL", "LU", "UU", "LL"], 608
FLUSH, MISSES, MOST = 512 << 20, 2, 15
LIVE = tuple(int(x) for x in os.environ.get("LIVE", "2,3,4").split(","))
ROUNDS, REPEATS = int(os.environ.get("ROUNDS", 6)), int(os.environ.get("REPEATS", 10))
GIB = float(os.environ.get("GIB", 92))
HIT_LAYERS, MISS_LAYERS = 15.3, 24.7
device = torch.device("cuda", 0)
rng = np.random.default_rng(20261228)


def say(*what):
    print(time.strftime("%H:%M:%S", time.gmtime()), *what, flush=True)


memory = Memory(GIB, OUT)
say(memory.story)
if len(memory.free["s"]) > 4000:  # enough for the W1/W3 of a region
    REGIONS.append("sL")
SLOTS = REGION * len(REGIONS)
ARMS = os.environ["ARMS"].split(",") if os.environ.get("ARMS") else [f"{region}/{other}" for region in ("mixed", *REGIONS) for other in "UL"]

plan = MoeExpertsV41Plan(E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,),
                         world_size=1, num_slots=SLOTS, slot_map=True)
decode_only = {k: v for k, v in plan.kernels().items() if not k.startswith(("mid_", "prefill_", "tall_"))}
plan.kernels = lambda: decode_only
plan._dispatches = lambda: tuple(plan.decode_dispatch.values())
plan.declare_kernels()
say("kernels ready:", *decode_only)


# ---- the pool on that memory ----------------------------------------------------------------------------------------

meta = ExpertPackMeta.from_plan(plan)
roles = {}


class Placed:
    """In place of the pool's own allocation: tiles by region, codes and bases in the upper half."""

    def __init__(self, nbytes, body, device_id, pieces=()):
        slot = nbytes // SLOTS
        role = {meta.w13_tiles_slot_bytes: 0, meta.w2_tiles_slot_bytes: 1}.get(slot)
        if role is None:
            pieces = memory.take("U", -(-nbytes // GRANULE))
        else:
            assert REGION * slot % GRANULE == 0
            pieces = [p for region in REGIONS for p in memory.take(region[role], REGION * slot // GRANULE)]
            roles[role] = pieces
        self.behind = memory.behind(pieces)
        self.tail_bytes, self.tail_mapped = 0, True
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (self.behind.data_ptr(), False), "version": 3}


class NoSorting:
    """In place of the pool's own sorted memory: ``Placed`` brings the memory."""

    def __init__(self, *_):
        pass

    def __bool__(self):
        return False

    def release(self):
        pass


cache._MappedDeviceArray, cache._SortedPieces = Placed, NoSorting
pool = GlobalExpertSlotPool(meta, total_slots=SLOTS, slot_memory="device", prefill_memory_slots=8, device=device)
views = [pool.register_layer(meta=meta, pack_path=EXPERTS / f"layer_{layer:03d}.bin") for layer in range(LAYERS)]
for view in views:
    view._ensure_file_registered()
region_slots = {r: np.arange(i * REGION, min((i + 1) * REGION, SLOTS - 8)) for i, r in enumerate(REGIONS)}
flush = torch.ones(FLUSH // 8, dtype=torch.int64, device=device)
upper = {role: (memory.at[roles[role]] >= 0x1080000000).mean(1) for role in roles}
say("share in the upper half by region, W1/W3 and W2:", {r: [round(float(upper[k][i * len(upper[k]) // len(REGIONS):(i + 1) * len(upper[k]) // len(REGIONS)].mean()), 2)
                                                        for k in (0, 1)] for i, r in enumerate(REGIONS)})


# ---- the kernels' other buffers, once in either half ----------------------------------------------------------------

x = [linear.cast_mxfp8(torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device)) for _ in range(LAYERS)]
shared = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
weight = torch.softmax(torch.randn(ROWS, TOPK, device=device), -1)


def moved(value, half):
    """The same value on memory of that half, also inside tuples and MXFP8 rows."""
    if isinstance(value, torch.Tensor):
        out = memory.tensor(half, value.shape, value.dtype)
        return out.copy_(value)
    if value is None or not hasattr(value, "_replace") and not isinstance(value, tuple):
        return value
    parts = [moved(v, half) for v in value]
    return type(value)(*parts) if hasattr(value, "_replace") else tuple(parts)


class Buffers:
    """``half``: one letter for all, or one each for the inputs, W1/W3's scale codes, the workspace, W2's scale codes and the outputs."""

    made = {}

    def once(self, name, half, make):
        return self.made.setdefault((name, half), None) or self.made.__setitem__((name, half), make(half)) or self.made[name, half]

    def __init__(self, half):
        inputs, codes13, work, codes2, outputs = half if len(half) == 5 else half * 5
        self.x, self.shared, self.weight = self.once("inputs", inputs, lambda h: ([moved(v, h) for v in x], moved(shared, h), moved(weight, h)))
        self.out, self.y_all = self.once("outputs", outputs, lambda h: (memory.tensor(h, (LAYERS, ROWS, HIDDEN), torch.bfloat16),
                                                                        memory.tensor(h, (ROWS * TOPK, HIDDEN), torch.bfloat16)))
        self.workspace = self.once("workspace", work, lambda h: (memory.tensor(h, (workspace_bytes(plan.workspace_specs(ROWS, torch.int64)),), torch.uint8),))[0]
        self.codes = [t for name, h, of in (("codes13", codes13, (pool.w13_codes, pool.w13_base)), ("codes2", codes2, (pool.w2_codes, pool.w2_base)))
                      for t in self.once(name, h, lambda h, of=of: tuple(memory.tensor(h, t.shape, t.dtype) for t in of))]

    def copy_codes(self):
        for mine, t in zip(self.codes, (pool.w13_codes, pool.w13_base, pool.w2_codes, pool.w2_base)):
            mine.copy_(t)

    def weights(self, layer):
        (t13, tail13, _, ptr13, data13, _), (t2, tail2, _, ptr2, data2, _) = views[layer].weights
        return (t13, tail13, self.codes[0], ptr13, data13, self.codes[1]), (t2, tail2, self.codes[2], ptr2, data2, self.codes[3])


say("inputs are", type(x[0]).__name__)
buffers = {half: Buffers(half) for half in dict.fromkeys(arm.split("/")[1] for arm in ARMS)}
memory.release_rest()
say(f"memory left on the node: {cache._mem_available_bytes() / 2**30:.1f} GiB")


# ---- experts, routes and slots of a round ---------------------------------------------------------------------------

def draw():
    """Per layer 15 experts, and in every region a slot for each of them. "mixed" takes every fourth from each pure region."""
    slots = {r: rng.permutation(s)[: LAYERS * MOST].reshape(LAYERS, MOST) for r, s in region_slots.items()}
    pick = np.stack([rng.permutation(np.arange(MOST) % 4) for _ in range(LAYERS)])
    slots["mixed"] = np.choose(pick, [slots[r] for r in REGIONS[:4]])
    return np.stack([rng.choice(E, MOST, replace=False) for _ in range(LAYERS)]), slots


def routes(live):
    out = np.full((LAYERS, ROWS, TOPK), -1)
    for layer in range(LAYERS):
        out[layer, 0] = rng.permutation(6)
        for row in range(1, live):
            seen = 6 + 3 * (row - 1)
            out[layer, row] = rng.permutation(np.concatenate([rng.choice(seen, 3, replace=False), np.arange(seen, seen + 3)]))
    return out


def on_gpu(a, dtype=torch.int64):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dtype)


def layer_without_misses(layer, ids, maps, b):
    plan.run(b.x[layer], ids["all"][layer], b.weight, b.weights(layer), b.out[layer], workspace=b.workspace, shared=b.shared, expert_to_slot=maps[layer])


def layer_with_misses(layer, ids, maps, b):
    for part in ("hits", "misses"):
        dispatch, layout, y = plan.run_routed(b.x[layer], ids[part][layer], b.weight, b.weights(layer), workspace=b.workspace, expert_to_slot=maps[layer])
        expert_offload.copy_valid_routes(y, layout["route_pos"], b.y_all, HIDDEN)
    dispatch.combine(b.y_all, {"route_pos": ids["places"][layer], "layout_weights": layout["layout_weights"]}, b.out[layer], shared=b.shared)


PATHS = {"no miss": (layer_without_misses, ("decode_w13_1bit",), ("decode_w2_1bit",)),
         "misses": (layer_with_misses, ("late_gate_up", "gate_up", "swiglu"), ("late_down", "down"))}
spare = torch.zeros(1, device=device)


def nothing(*_, **__):
    """In place of a kernel that is left out: ``decode_w2_1bit`` must follow a kernel, not the dispatch."""
    spare.add_(1)


def sweep(run, ids, maps, b):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    flush.sum()
    begin.record()
    for layer in range(LAYERS):
        run(layer, ids, maps, b)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)


# ---- rounds ---------------------------------------------------------------------------------------------------------

results, differ = {}, 0
for number in range(ROUNDS):
    experts, slots = draw()
    pool._read_experts(pool._reader, [(views[layer].file_idx, int(e), int(s)) for r in REGIONS for layer in range(LAYERS) for e, s in zip(experts[layer], slots[r][layer])])
    pool.sync_copies()
    torch.cuda.synchronize()
    for b in buffers.values():
        b.copy_codes()
    maps = {}
    for region in ("mixed", *REGIONS):
        table = np.full((LAYERS, E), -1)
        np.put_along_axis(table, experts, slots[region], 1)
        maps[region] = on_gpu(table, torch.int32)
    for live in LIVE:
        place = routes(live)
        named = np.where(place >= 0, np.take_along_axis(experts, place.reshape(LAYERS, -1).clip(0), 1).reshape(place.shape), -1)
        missing = place >= 6 + 3 * (live - 1) - MISSES
        ids = {"all": on_gpu(named), "hits": on_gpu(np.where(missing, -1, named)), "misses": on_gpu(np.where(missing, named, -1)),
               "places": on_gpu(np.where(place >= 0, np.arange(ROWS * TOPK).reshape(ROWS, TOPK), -1), torch.int32)}
        for path, (run, w13, w2) in PATHS.items():
            for part, off in (("both", ()), ("W1/W3", w2), ("W2", w13)) if live == 3 else (("both", ()),):
                kept = {k: getattr(plan, k) for k in off if hasattr(plan, k)}
                for k in kept:
                    setattr(plan, k, nothing)
                seen, ms = {}, {arm: [] for arm in ARMS}
                for repeat in range(-2, REPEATS):
                    for arm in rng.permutation(ARMS):
                        region, half = arm.split("/")
                        gpu = sweep(run, ids, maps[region], buffers[half])
                        if repeat >= 0:
                            ms[arm].append(gpu)
                        elif not off:
                            seen[arm] = buffers[half].out[:, :live].clone()
                if seen:
                    wrong = [arm for arm in ARMS if not torch.equal(seen[ARMS[0]], seen[arm])]
                    differ += len(wrong)
                    if wrong:
                        say(f"round {number + 1}, {path}, {live} live rows: outputs differ from `{ARMS[0]}` for {wrong}")
                    assert seen[ARMS[0]].float().abs().sum() > 0
                for k, kernel in kept.items():
                    setattr(plan, k, kernel)
                assert int(torch.count_nonzero(plan._decode_done_cnt)) == 0, f"{path}, {part}: counters of finished routes left over"
                results.setdefault((path, live, part), []).append({arm: float(np.median(v)) for arm, v in ms.items()})
    say(f"round {number + 1} done")


# ---- table ----------------------------------------------------------------------------------------------------------

T95 = {5: 2.571, 4: 2.776, 3: 3.182, 2: 4.303, 1: 12.71}[ROUNDS - 1]


def mean(values):
    v = np.asarray(values)
    return f"{v.mean():+.2f} ± {T95 * v.std(ddof=1) / math.sqrt(len(v)):.2f}"


lines = ["| path | live rows | part | " + " | ".join(ARMS) + " |", "|---|---:|---|" + "---:|" * len(ARMS)]
for (path, live, part), rounds in results.items():
    lines.append(f"| {path} | {live} | {part} | " + " | ".join(f"{np.mean([r[arm] for r in rounds]):.2f}" for arm in ARMS) + " |")
lines += ["", f"Milliseconds a step of 40 layers (15.3 without a missing expert, 24.7 with) is shorter than with `{ARMS[0]}`:", "",
          "| live rows | " + " | ".join(ARMS[1:]) + " |", "|---:|" + "---:|" * (len(ARMS) - 1)]
for live in LIVE:
    hit, miss = results["no miss", live, "both"], results["misses", live, "both"]
    lines.append(f"| {live} | " + " | ".join(mean([(HIT_LAYERS * (h[ARMS[0]] - h[arm]) + MISS_LAYERS * (m[ARMS[0]] - m[arm])) / LAYERS for h, m in zip(hit, miss)])
                                            for arm in ARMS[1:]) + " |")
lines += ["", f"outputs that differ between arms: {differ}"]
(OUT / "table.md").write_text("\n".join(lines) + "\n")
(OUT / "timing.json").write_text(json.dumps([dict(path=p, live=l, part=q, rounds=r) for (p, l, q), r in results.items()], indent=1))
print("\n".join(lines), flush=True)
