"""The time of a prompt layer's expert kernels by the kind of memory that holds the experts.

    prompt_weights.py ROUNDS [ROWS] [HEIGHT] [KINDS]      in the engine's image, no engine running

The plan is the one-Spark engine's (384 experts, six a row). Its kernels take 64 rows of an expert at a time: the 96-row ones exist only
where a step of 512 rows has more routes than the 32-row ones start at, which with a table of slots is not so. HEIGHT 96 moves that start
to ROWS or 8,192 rows, and the plan then has them. KINDS: device,pinned,... (all four). Experts hold random
bytes, the same in each kind of memory. Routes: some experts are popular and some are not (log-normal, sigma 1), as in prompts. A wave is
96 experts: the most used, the least used or a random draw; "all" is the whole layer at once. Copies: 96 experts from pinned to GPU memory by a kernel on
the same stream, the cost of moving them there instead."""
import ctypes, mmap, statistics as st, sys

import numpy as np
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool, _scatter_valid_routes_bf16
from spark_ds41.tilelang import linear, moe
from spark_ds41.tilelang.moe import MoeExpertsV41Plan, workspace_bytes

ROUNDS, ROWS, HEIGHT = (int(a) for a in (sys.argv[1:4] + ["32768", "64"][len(sys.argv[:4]) - 2:])[:3])
KINDS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["device", "pinned", "host-node", "huge-pages", "half-huge"]
if HEIGHT == 96:
    moe.TALL_PREFILL_ROWS = min(ROWS, 8192)
E, TOPK, HIDDEN, INTER, WAVE = 384, 6, 5120, 2304, 96
device = torch.device("cuda", 0)
torch.cuda.init()
gen = torch.Generator(device).manual_seed(20261228)

plan = MoeExpertsV41Plan(E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,),
                         world_size=1, num_slots=E, slot_map=True)
names = "tall_" if HEIGHT == 96 else "prefill_"
wanted_kernels = {k: v for k, v in plan.kernels().items() if k.startswith(names)}
plan.kernels = lambda: wanted_kernels
dispatches = tuple(plan._dispatch_for(ROWS, t) for t in plan.idx_dtypes)
plan._dispatches = lambda: dispatches
plan.declare_kernels()
assert plan._uses_column_strips(ROWS) and plan.tile_height(ROWS) == HEIGHT, "not the kernels that were asked for"
meta = ExpertPackMeta.from_plan(plan)
print(f"an expert: {meta.expert_stride / 1e6:.1f} MB; a tile: {plan.tile_height(ROWS)} rows", flush=True)


class HostNode(cache._MappedDeviceArray):
    """Memory of the host's node from CUDA."""

    def __init__(self, nbytes):
        super().__init__(nbytes, nbytes, 0)

    def _map(self, start, nbytes):
        prop, handle = cache._CUmemProp(type=1, location_type=3, location_id=0), ctypes.c_uint64()
        size, address = ctypes.c_size_t(nbytes), ctypes.c_uint64(self._reserved.value + start)
        self._call("cuMemCreate", ctypes.byref(handle), size, ctypes.byref(prop), ctypes.c_uint64(0))
        self._call("cuMemMap", address, size, ctypes.c_size_t(0), handle, ctypes.c_uint64(0))
        self._handles[start] = (handle, nbytes)
        access = cache._CUmemAccess(1, self.device_id, 3)
        self._call("cuMemSetAccess", address, size, ctypes.byref(access), ctypes.c_size_t(1))


class HugePages:
    """Huge pages of the process, registered with CUDA."""

    def __init__(self, nbytes):
        size = (nbytes + (4 << 20) - 1) & -(2 << 20)
        self.map = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.map.madvise(mmap.MADV_HUGEPAGE)
        start = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        at = (start + (2 << 20) - 1) & -(2 << 20)
        ctypes.memset(at, 0, nbytes)
        cudart = cache._get_cudart()
        if cudart.cudaHostRegister(ctypes.c_void_p(at), ctypes.c_size_t(nbytes), 2):
            raise RuntimeError("cudaHostRegister failed")
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (at, False), "version": 3}


def held_by(make):
    def alloc(shape, dtype=torch.uint8, **_):
        nbytes = int(np.prod(shape)) * dtype.itemsize
        return torch.as_tensor(make(nbytes), device=device).view(dtype).view(shape)

    return alloc


makers = {"device": None, "pinned": None, "half-huge": held_by(lambda n: cache._MappedDeviceArray(n, n, 0, n // 2)), "host-node": held_by(HostNode), "huge-pages": held_by(HugePages)}
# Scale codes outside an expert's two values, a table for each layer in GPU memory: none here.
no_exceptions = [(torch.zeros(E * n * k + 1, dtype=torch.int32, device=device), torch.zeros(1, dtype=torch.uint32, device=device))
                 for n, k in ((meta.n_blocks_13, meta.k_blocks_13), (meta.n_blocks_2, meta.k_blocks_2))]
usual, weights, first = cache.alloc_device_aligned, {}, None
for kind in KINDS:
    make = makers[kind]
    cache.alloc_device_aligned = make or usual
    try:
        pool = GlobalExpertSlotPool(meta, total_slots=E, slot_memory="pinned" if kind == "pinned" else "device", device=device)
        pool._ensure_allocated()
        weights[kind] = tuple(w[:3] + no_exceptions[i] + w[5:] for i, w in enumerate(pool.weights))
    except Exception as error:
        print(f"{kind}: {error}", flush=True)
        continue
    finally:
        cache.alloc_device_aligned = usual
    arrays = [t for role in weights[kind] for t in role[:3] + role[5:] if t is not None]
    if first is None:
        for t in arrays:
            raw = t.reshape(-1).view(torch.uint8)
            for part in raw.split(1 << 28):
                part.random_(0, 256, generator=gen)
        first = arrays
    else:
        for t, f in zip(arrays, first):
            t.copy_(f)

popularity = torch.randn(E, device=device, generator=gen)
noise = -torch.log(-torch.log(torch.rand(ROWS, E, device=device, generator=gen).clamp(1e-20, 1 - 1e-7)))
ids = (popularity + noise).topk(TOPK, -1).indices
del noise
uses = torch.bincount(ids.reshape(-1), minlength=E)
order = uses.argsort(descending=True)
waves = {"most used": order[:WAVE], "random": torch.randperm(E, device=device, generator=gen)[:WAVE], "least used": order[-WAVE:], "all": order}
print("routes an expert: median", int(uses.median()), "| a wave's routes and the times its weights are read:",
      ", ".join(f"{n} {int(uses[w].sum())} / {float((uses[w] / HEIGHT).ceil().sum() / len(w)):.1f}" for n, w in waves.items()), flush=True)
x = linear.cast_mxfp8(torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device, generator=gen))
route_weights = torch.softmax(torch.randn(ROWS, TOPK, device=device, generator=gen), -1)
workspace = torch.empty(workspace_bytes(plan.workspace_specs(ROWS, torch.int64)), dtype=torch.uint8, device=device)
strips = torch.zeros(plan.num_strips, ROWS * TOPK, plan.strip_cols, dtype=torch.bfloat16, device=device)
slot_of = torch.arange(E, dtype=torch.int32, device=device)
spent, sums = {}, {}
for turn in range(ROUNDS + 2):
    kinds = list(weights)
    for name, wave in waves.items():
        mask = torch.zeros(E, dtype=torch.bool, device=device)
        mask[wave] = True
        wanted = torch.where(mask[ids], ids, -1)
        for kind in kinds[turn % len(kinds):] + kinds[:turn % len(kinds)]:
            marks = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            torch.cuda.synchronize()
            marks[0].record()
            plan.run_stripped_scatter(x, wanted, route_weights, weights[kind], strips, _scatter_valid_routes_bf16, workspace=workspace,
                                      expert_to_slot=slot_of, wait_w2=marks[1].record)
            marks[2].record()
            torch.cuda.synchronize()
            if turn == 0:
                sums[name, kind] = int(strips.view(torch.int16).sum(dtype=torch.int64))
            elif turn > 1:
                spent.setdefault((name, kind), []).append((marks[0].elapsed_time(marks[1]), marks[1].elapsed_time(marks[2])))
print(f"{'wave':12s} {'memory':12s} {'W1/W3, ms':>10s} {'W2, ms':>8s} {'both':>8s}  outputs")
for (name, kind), rows in spent.items():
    up, down = (st.median(r[i] for r in rows) for i in (0, 1))
    print(f"{name:12s} {kind:12s} {up:10.2f} {down:8.2f} {up + down:8.2f}  {'same' if sums[name, kind] == sums[name, 'device'] else 'DIFFERENT'}")
if "pinned" in weights:
    pairs = [(d, s) for a, b in zip(weights["device"], weights["pinned"])
             for d, s in zip(a[:3] + a[5:], b[:3] + b[5:]) if d is not None]
    took = []
    for _ in range(6):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        for d, s in pairs:
            n = d.shape[0] // E * WAVE
            torch.bitwise_or(s[:n].reshape(-1).view(torch.int64), 0, out=d[:n].reshape(-1).view(torch.int64))
        b.record()
        torch.cuda.synchronize()
        took.append(a.elapsed_time(b))
    print(f"copying {WAVE} experts by a kernel: {st.median(took):.2f} ms")
