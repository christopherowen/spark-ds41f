"""The routed experts of a decode step by launched and live rows: the engine's plan, the fused kernel at more rows, and the two kernels with other pipelines.

    expert_routes.py SPARKS [ARM...]

A step launches 6 rows a request; the routes of a row that is not live are -1. Each launch of a train needs experts of its own, as each layer does, so their weights
come from memory. Same bytes from every arm.
"""
import sys

import torch

import ab
from ab import compare
from base import fit
from expert_tiers import DEVICE, EXPERTS, HIDDEN, TOPK, experts
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8
from vllm.config import VllmConfig, set_current_vllm_config

CASES = [(6, 3), (6, 1), (6, 6), (12, 3), (2, 2), (1, 1), (24, 3), (16, 16), (48, 3), (256, 256), (768, 768)]
SETS = 8


def main():
    sparks, wanted = int(sys.argv[1]), sys.argv[2:]
    inter, slotted = {1: 2304, 2: 1152, 3: 768, 4: 576}[sparks], sparks <= 2
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    slots = {"expert_to_slot": torch.arange(EXPERTS, dtype=torch.int32, device=DEVICE)} if slotted else {}
    make = lambda: moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True, slot_map=slotted, world_size=sparks)
    first = lambda stages, packed=False, threads=None: moe.w13_fused_swiglu_1bit(2 * inter, HIDDEN, topk=TOPK, block_M=16, block_N=128, num_stages=stages, swiglu_limit=10.0,
                                                                                 slot_map=slotted, packed_b=packed)
    second = lambda stages: moe.w2_fused_combine_1bit(HIDDEN, inter, topk=TOPK, block_M=16, block_N=128, num_stages=stages, slot_map=slotted)
    fused = lambda blocks, packed=False: moe._mega_decode_moe_1bit_impl(HIDDEN, inter, topk=TOPK, num_sms=blocks, w2_slabs_per_task=1, swiglu_limit=10.0, slot_map=slotted, packed_b=packed)
    arms = {
        "fused72": dict(mega_max_rows=768, decode_mega_1bit=lambda: fused(72)), "fused96": dict(mega_max_rows=768, decode_mega_1bit=lambda: fused(96)),
        "fused144": dict(mega_max_rows=768, decode_mega_1bit=lambda: fused(144)),
        "packed96": dict(mega_max_rows=768, decode_mega_1bit=lambda: fused(96, True)), "packed144": dict(mega_max_rows=768, decode_mega_1bit=lambda: fused(144, True)),
        "packed192": dict(mega_max_rows=768, decode_mega_1bit=lambda: fused(192, True)), "packed240": dict(mega_max_rows=768, decode_mega_1bit=lambda: fused(240, True)),
        "both2": dict(decode_w13_1bit=lambda: first(2), decode_w2_1bit=lambda: second(2)),
        "both2packed": dict(decode_w13_1bit=lambda: first(2, True), decode_w2_1bit=lambda: second(2)),
    }
    ab.BLOCKS, ab.PAIRS, ab.HOST_US = 5, 2, 200
    with set_current_vllm_config(VllmConfig()):
        plans = {"base": make()}
        plans["base"].declare_kernels()
        for name, changes in arms.items():
            if wanted and name not in wanted:
                continue
            plan = make()
            plan.declare_kernels()
            try:
                for key, value in changes.items():
                    setattr(plan, key, value() if callable(value) else value)
                if key.startswith("decode_"):
                    print(name, fit({key: getattr(plan, key)}), flush=True)
            except Exception as error:  # a pipeline that does not fit or compile
                print(name, type(error).__name__, str(error)[:200], flush=True)
                continue
            plans[name] = plan
        weights = plans["base"].prepare_weights(*experts(2 * inter, HIDDEN, gen), *experts(HIDDEN, inter, gen))
        torch.cuda.empty_cache()
        for rows, live in CASES:
            sets = []
            for _ in range(SETS):
                tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=DEVICE) * 0.5).bfloat16())
                ids = torch.rand((rows, EXPERTS), generator=gen, device=DEVICE).topk(TOPK, dim=1).indices.int().contiguous()
                alive = (torch.arange(rows, device=DEVICE) % 6 < live) if rows % 6 == 0 else torch.ones(rows, dtype=torch.bool, device=DEVICE)
                ids[~alive] = -1
                weight = (torch.rand((rows, TOPK), generator=gen, device=DEVICE) + 0.1).contiguous()
                weight[~alive] = 0
                sets.append((tokens, ids, weight, torch.randn((rows, HIDDEN), generator=gen, device=DEVICE).bfloat16(),
                             torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=DEVICE)))
            needed = sum(s[1][s[1] >= 0].unique().numel() for s in sets) / SETS
            run = lambda plan: lambda i: plan.run(sets[i][0], sets[i][1], sets[i][2], weights, sets[i][4], shared=sets[i][3], **slots)
            compare({name: run(plan) for name, plan in plans.items()}, "base", lambda i: [sets[i][4]], count=SETS, states=("cold",),
                    note=dict(experts=inter, sparks=sparks, rows=rows, live=live, needed=round(needed, 1)))


main()
