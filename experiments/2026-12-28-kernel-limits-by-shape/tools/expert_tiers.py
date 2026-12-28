"""Is the tile height that a row count gets the fastest one? The routed experts of one to four Sparks. `expert_tiers.py SPARKS`

`base` is the engine's own plan. The other arms are plans whose few-row tile is 32 or 64 rows, so that every row count uses it; same weights, same bytes.
The 96-row tiles with a slot table (one and two Sparks) belong to 2026-12-28-two-chunks-a-layer and are only timed where the engine's plan builds them.
Routes are drawn evenly over the experts and, as real text does, unevenly.
"""
import sys

import torch

import ab
from ab import compare
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8
from vllm.config import VllmConfig, set_current_vllm_config

EXPERTS, TOPK, HIDDEN, DEVICE = 384, 6, 5120, "cuda"
ROWS = (48, 64, 86, 128, 192, 256, 384, 512, 640, 768, 896, 1023, 1024, 1280, 1535, 1536, 2048, 4096)


def experts(n, k, gen):
    packed = torch.randint(0, 256, (EXPERTS, n, k // 2), dtype=torch.uint8, generator=gen, device=DEVICE)
    scales = torch.randint(118, 122, (EXPERTS, n, k // 32), dtype=torch.uint8, generator=gen, device=DEVICE)
    scales[1, 0, 0], scales[1, 0, 1] = 118, 123  # one expert needs wide scale codes, as in the package's tests
    return packed, scales


def main():
    sparks = int(sys.argv[1])
    inter, slotted = {1: 2304, 2: 1152, 3: 768, 4: 576}[sparks], sparks <= 2
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    ab.HOST_US = 4000  # a plan's run queues several kernels
    options = dict(swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True, slot_map=slotted, world_size=sparks)
    slots = {"expert_to_slot": torch.arange(EXPERTS, dtype=torch.int32, device=DEVICE)} if slotted else {}
    with set_current_vllm_config(VllmConfig()):
        plans = {"base": moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, **options)}
        for height in (32, 64):
            plans[f"tile{height}"] = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, decode_block_M=height, block_M=height, prefill_block_M=64, **options)
        for plan in plans.values():
            plan.declare_kernels()
        base = plans["base"]
        print(sparks, "tiers start at routes", base.mid_min_routes, base.prefill_min_routes, "96-row tiles", bool(base.tall_dispatch), flush=True)
        weights = base.prepare_weights(*experts(2 * inter, HIDDEN, gen), *experts(HIDDEN, inter, gen))
        torch.cuda.empty_cache()
        popular = torch.randn(EXPERTS, generator=gen, device=DEVICE)
        for rows in ROWS:
            for uneven in (0.0, 1.0):
                tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=DEVICE) * 0.5).bfloat16())
                noise = -torch.log(-torch.log(torch.rand((rows, EXPERTS), generator=gen, device=DEVICE).clamp(1e-7, 1 - 1e-7)))
                ids = (noise + uneven * popular).topk(TOPK, dim=1).indices.int().contiguous()
                routed = (torch.rand((rows, TOPK), generator=gen, device=DEVICE) + 0.1).contiguous()
                shared, out = torch.randn((rows, HIDDEN), generator=gen, device=DEVICE).bfloat16(), torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
                run = lambda plan: lambda i: plan.run(tokens, ids, routed, weights, out, shared=shared, **slots)
                whole, cuts = torch.empty_like(out), [rows * r // sparks for r in range(sparks + 1)]

                def deferred(target):  # a prompt split over Sparks: the exchange asks for each Spark's rows. Without a target: as before the change, no one-bit kernels
                    def launch(i):
                        combine = base.run(tokens, ids, routed, weights, None, shared=shared, defer_out=target, **slots)
                        for start, stop in zip(cuts, cuts[1:]):
                            combine(start, stop, out[start:stop])
                    return launch

                split = {"split_before": deferred(None), "split_after": deferred(whole)} if sparks > 1 else {}
                ab.BLOCKS, ab.PAIRS = 4, 3
                compare({name: run(plan) for name, plan in plans.items()} | split, "base", lambda i: [out], count=1, states=("cold",),
                        note=dict(experts=inter, sparks=sparks, rows=rows, uneven=uneven, height=base.tile_height(rows)))


if __name__ == "__main__":
    main()
