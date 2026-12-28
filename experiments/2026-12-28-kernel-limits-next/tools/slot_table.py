"""Does the memory of the small tables that the expert layout reads matter? `slot_table.py SPARKS [ROWS...]`

One and two Sparks. The CPU writes the expert-to-slot table (1.5 KB a layer) and, in steps with missing experts, the lists of present experts; kernels read them.
`base` keeps them in cudaHostAlloc memory, as the engine does. `table`: the table in locked and registered memory, which the L2 caches. `both`: the lists too.
`gpu`: table and lists in GPU memory, which the CPU cannot write in place: the bound. Only the layout kernels are timed, each launch with arguments of its own, so
the L2 holds none of them before. `mask` times the lookup of the prefill masks (torch operators) the same way.
Needs SparkNet with `sparknet/oneshot/host_memory.py` on the path.
"""
import ctypes
import sys

import numpy as np
import torch
from sparknet.oneshot.host_memory import LockedHostMemory

import ab
from ab import compare
from expert_tiers import EXPERTS, HIDDEN, TOPK
from spark_ds41.expert_slots.cache import alloc_pinned_aligned, as_cuda_zero_copy
from spark_ds41.tilelang import moe
from tile_heights import D, recorded
from vllm.config import VllmConfig, set_current_vllm_config

ROWS = (12, 24, 48, 64, 96, 192, 512, 1024, 2048, 4096, 8192)
COPIES = 24
kept = []


def served(shape, dtype):
    host, view = alloc_pinned_aligned(shape, dtype, device=D)
    kept.append(host)
    return host, view


def locked(shape, dtype):
    nbytes = int(np.prod(shape)) * dtype.itemsize
    memory = LockedHostMemory(max(nbytes, 65536), "the slot table's timing")
    kept.append(memory)
    raw = (ctypes.c_uint8 * nbytes).from_address(memory.address)
    host = torch.from_numpy(np.ctypeslib.as_array(raw)).view(dtype).view(shape)
    return host, as_cuda_zero_copy(host, device=torch.device(D), owner=memory)


def gpu(shape, dtype):
    view = torch.empty(shape, dtype=dtype, device=D)
    return view, view


def main():
    sparks = int(sys.argv[1])
    ab.PAIRS = 4
    rng = np.random.default_rng(28)
    inter = {1: 2304, 2: 1152}[sparks]
    slots = torch.from_numpy(rng.permutation(4096)[:EXPERTS].astype(np.int32))
    with set_current_vllm_config(VllmConfig()):
        plan = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True,
                                     slot_map=True, world_size=sparks)
        plan.declare_kernels()
        for rows in [int(a) for a in sys.argv[2:]] or ROWS:
            dispatch = plan._dispatch_for(rows, torch.int32)
            ids = torch.from_numpy(np.concatenate([recorded(min(rows, 1023), "text", turn, rng) for turn in range(1 + rows // 1023)])[:rows].copy()).contiguous()
            weights = torch.rand((rows, TOPK), device=D)
            count = min(COPIES, max(4, 65536 // rows))
            spaces = [[torch.empty(shape, dtype=dtype, device=D) for shape, dtype in dispatch.workspace_specs(rows)] for _ in range(count)]

            def filled(kind, values):
                out = []
                for _ in range(count):
                    host, view = kind(tuple(values.shape), values.dtype)
                    host.copy_(values)
                    out.append(view)
                return out

            tables = {name: filled(kind, slots) for name, kind in (("host", served), ("locked", locked), ("gpu", gpu))}
            lists = {name: filled(kind, ids) for name, kind in (("host", served), ("locked", locked), ("gpu", gpu))}

            def arm(table, routes):
                return lambda i: dispatch.dispatch(lists[routes][i], weights, spaces[i], tables[table][i], rank_by_expert=not dispatch.sort_descending)

            def written(i):
                layout = dict(zip(dispatch._LAYOUT, spaces[i]))
                return [layout[name] for name in ("order", "route_pos", "tile_expert", "expert_count", "num_tiles")]

            note = dict(sparks=sparks, rows=rows, height=plan.tile_height(rows))
            compare({"base": arm("host", "gpu"), "table": arm("locked", "gpu"), "gpu": arm("gpu", "gpu")}, "base", written, count=count, states=("cold",),
                    note=note | {"routes": "all present"})
            if rows <= 170:  # a step whose routes come from the CPU's lists
                compare({"base": arm("host", "host"), "table": arm("locked", "host"), "both": arm("locked", "locked"), "gpu": arm("gpu", "gpu")}, "base", written,
                        count=count, states=("cold",), note=note | {"routes": "some missing"})
            if rows >= 512:
                present = torch.from_numpy(rng.random(EXPERTS) < 0.7)
                masks = {name: filled(kind, present) for name, kind in (("host", served), ("locked", locked), ("gpu", gpu))}
                routed, out = ids.to(D), [torch.empty((rows, TOPK), dtype=torch.int32, device=D) for _ in range(count)]
                valid, safe = routed >= 0, routed.clamp(0, EXPERTS - 1).long()

                def look(name):
                    return lambda i: out[i].copy_(torch.where(valid & masks[name][i][safe], routed, -1))

                compare({"base": look("host"), "mask": look("locked"), "gpu": look("gpu")}, "base", lambda i: [out[i]], count=count, states=("cold",),
                        note=note | {"routes": "masks"})
            kept.clear()


if __name__ == "__main__":
    main()
