"""How should a step whose expert output is split over the Sparks run, from the first split step to 1,024 rows? `deferred.py SPARKS [ROWS...]`

From 205 rows on two and three Sparks and from 409 on four (a sum of 2 and 4 MiB, SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES) a step's expert output is exchanged
between the Sparks instead of summed. The one-bit kernels never run there, so `tile_heights.py`, which gives every step the whole output, times something else
for these rows. Here every arm writes what the exchange sends: a block of rows for every Spark. The exchange itself is not timed.
Three and four Sparks: `base` is the path the engine takes; up to 768 rows it writes the whole output and copies each block, above that it writes bands of
columns. `bands`: bands with the engine's tiles. `bands+`: with the kernel that does the down projection and the sum in one, which the engine has from 512 rows.
`96`, `96 bands`, `96 bands+`: the same with 96-row tiles, which the engine has from 512 rows.
Two Sparks: tiles of 16, 32, 64 and 96 rows; the engine has no bands there, because the Sparks may miss different experts.
"""
import sys

import numpy as np
import torch

import ab
from ab import compare
from expert_tiers import EXPERTS, HIDDEN, TOPK, weights_of
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8
from tile_heights import D, plans as slot_plans, recorded
from vllm.config import VllmConfig, set_current_vllm_config

ROWS = {2: (205, 256, 320, 384, 448, 511, 512, 640, 768, 1023, 1024, 1280, 1535, 2047), 3: (205, 256, 288, 320, 384, 448, 511, 512, 568, 640, 768, 769, 1024),
        4: (409, 448, 511, 512, 568, 640, 768, 769, 1024)}
SERVED, FIRST, LAST_WHOLE = 512, 205, 768  # rows: the engine's 96-row tiles, the first split step, the last step without bands


def main():
    sparks = int(sys.argv[1])
    ab.HOST_US, ab.BLOCKS, ab.PAIRS = 4000, 4, 3
    gen, rng = torch.Generator(device=D).manual_seed(28), np.random.default_rng(28)
    options = dict(swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True, slot_map=False, world_size=sparks)
    with set_current_vllm_config(VllmConfig()):
        plans, slots, tiles = {}, {}, slot_plans(2) if sparks == 2 else {}
        if sparks == 2:
            plans = {name: plan for name, (plan, _, _) in tiles.items()}
            slots = {"expert_to_slot": torch.arange(EXPERTS, dtype=torch.int32, device=D)}
            for plan in plans.values():
                plan.declare_kernels()
        for start in (SERVED, FIRST) if sparks > 2 else ():
            moe.TALL_PREFILL_ROWS = start
            plans[start] = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, {3: 768, 4: 576}[sparks], **options)
            plans[start].declare_kernels()
        served = plans["base" if sparks == 2 else SERVED]
        weights = served.prepare_weights(*weights_of(served.intermediate, gen))
        torch.cuda.empty_cache()
        bands = moe.default_moe_bands(HIDDEN)
        for rows in [int(a) for a in sys.argv[2:]] or ROWS[sparks]:
            local = -(-rows // sparks)
            whole = torch.empty((sparks, local, HIDDEN), dtype=torch.bfloat16, device=D)
            banded = torch.empty((bands, sparks, local, HIDDEN // bands), dtype=torch.bfloat16, device=D)
            blocks = [(owner, owner * local, min(rows, (owner + 1) * local)) for owner in (*range(1, sparks), 0) if owner * local < rows]
            spaces = {s: torch.empty(moe.workspace_bytes(p.workspace_specs(rows, torch.int32)), dtype=torch.uint8, device=D) for s, p in plans.items()
                      if s not in tiles or tiles[s][1] <= rows <= tiles[s][2]}
            target, last = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=D), []
            for kind, turn in (("text", 0), ("text", 1), ("requests", 0)):
                if kind == "requests" and (rows > 96 * sparks):
                    continue
                routes = np.full((rows, TOPK), -1, np.int32)
                found = recorded(rows if kind == "text" else rows // 6 * 6, kind, turn, rng)
                routes[: len(found)] = found
                ids = torch.from_numpy(routes).to(D).contiguous()
                live = (ids >= 0).any(1)
                tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=D) * 0.5).bfloat16())
                routed = (torch.rand((rows, TOPK), generator=gen, device=D) + 0.1).contiguous()
                shared = torch.randn((rows, HIDDEN), generator=gen, device=D).bfloat16()

                def run_whole(start):
                    def launch(i):
                        moe.TALL_PREFILL_ROWS = SERVED
                        combine = plans[start].run(tokens, ids, routed, weights, None, spaces[start], shared, defer_out=target, **slots)
                        for owner, first, stop in blocks:
                            combine(first, stop, whole[owner, : stop - first])
                        last[:] = [whole]
                    return launch

                def run_bands(start, ticket_from):
                    def launch(i):
                        moe.TALL_PREFILL_ROWS = ticket_from
                        band = plans[start].run_banded(tokens, ids, routed, weights, spaces[start], bands=bands, shared=shared)
                        direct = getattr(band, "_sp_banded_direct", None)
                        for b in range(bands):
                            if direct is not None:
                                direct(b, banded[b], banded[b, 0], 0, sparks, local, 0)
                                continue
                            combine = band(b)
                            for owner, first, stop in blocks:
                                combine(first, stop, banded[b, owner, : stop - first])
                        last[:] = [banded]
                    return launch

                def in_order(_):
                    got = last[0]
                    got = got if got.dim() == 3 else got.permute(1, 2, 0, 3).reshape(sparks, local, HIDDEN)
                    return [got.reshape(-1, HIDDEN)[:rows][live]]  # `bands+` leaves rows that take no expert as they were

                if sparks == 2:
                    compare({name: run_whole(name) for name in spaces}, "base", lambda i: [whole], count=1, states=("cold",), same=in_order,
                            note=dict(sparks=sparks, rows=rows, kind=kind, turn=turn, height=served.tile_height(rows), experts=len(np.unique(routes[routes >= 0]))))
                    continue
                arms = {"base": run_whole(SERVED) if rows <= LAST_WHOLE else run_bands(SERVED, SERVED), "whole": run_whole(SERVED),
                        "bands": run_bands(SERVED, 1 << 20), "bands+": run_bands(SERVED, FIRST)}
                if rows < SERVED:
                    arms |= {"96": run_whole(FIRST), "96 bands": run_bands(FIRST, 1 << 20), "96 bands+": run_bands(FIRST, FIRST)}
                if rows <= LAST_WHOLE:
                    del arms["whole"]
                compare(arms, "base", lambda i: [whole, banded], count=1, states=("cold",), same=in_order,
                        note=dict(sparks=sparks, rows=rows, kind=kind, turn=turn, height=served.tile_height(rows), experts=len(np.unique(routes[routes >= 0]))))


if __name__ == "__main__":
    main()
