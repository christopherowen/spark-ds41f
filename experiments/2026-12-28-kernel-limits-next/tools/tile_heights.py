"""Which tile height is fastest for a step of ROWS rows whose experts are those of real text? `tile_heights.py SPARKS [ROWS...]`

The routes are the recorded ones of text-routes.npz, in layer EXPERT_LAYER, with that layer's experts from MODEL_DIR. Two kinds of steps:
`text`: a prompt, ROWS rows of neighbouring answers; `requests`: a decode step, six rows a request, three of them live, every request another place.
Every arm is a plan of the engine with other starts, so every arm runs kernels that the engine has. `base` is what the checkout serves.
"""
import os, pathlib, sys

import numpy as np
import torch

import ab
from ab import compare
from expert_tiers import EXPERTS, HIDDEN, TOPK, weights_of
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8
from vllm.config import VllmConfig, set_current_vllm_config

D = "cuda"
ROWS = {True: (48, 96, 128, 192, 256, 384, 512, 768, 1023, 1024, 1280, 1535, 1792, 2047), False: (48, 85, 96, 128, 192, 256, 320, 384, 512, 640, 768)}
LAYER = int(os.environ.get("EXPERT_LAYER", "20"))


def recorded(rows, kind, turn, rng):
    """The experts of ROWS rows, [rows, 6]; -1 for the rows of a decode step that are not live."""
    held = np.load(pathlib.Path(__file__).with_name("text-routes.npz"))
    texts = [held[f"arr_{i}"][LAYER] for i in range(len(held.files))]
    if kind == "text":
        return np.concatenate([texts[(9 * turn + i) % len(texts)] for i in range(1 + rows // 255)])[:rows].astype(np.int32)
    out = np.full((rows, TOPK), -1, np.int32)
    for request in range(rows // 6):
        text = texts[request % len(texts)]
        at = int(rng.integers(0, len(text) - 3))
        out[6 * request: 6 * request + 3] = text[at: at + 3]
    return out


def plans(sparks):
    """The engine's plan, and plans of the same kernels with other starts: {arm: (plan, first row count, last row count)}."""
    inter, slotted = {1: 2304, 2: 1152, 3: 768, 4: 576}[sparks], sparks <= 2
    options = dict(swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True, slot_map=slotted, world_size=sparks)
    make = lambda: moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, **options)
    names = ("SLOT_WIDE_MID_ROWS", "SLOT_MID_ROUTES", "SLOT_WIDE_PREFILL_ROWS", "SLOT_PREFILL_ROUTES", "TALL_SLOT_WIDE_PREFILL_ROWS", "TALL_SLOT_PREFILL_ROWS", "TALL_PREFILL_ROWS")
    served = {n: getattr(moe, n) for n in names}

    def with_starts(**starts):
        for name, value in (served | starts).items():
            setattr(moe, name, value)
        try:
            return make()
        finally:
            for name, value in served.items():
                setattr(moe, name, value)

    if slotted:
        from_routes = lambda mid, prefill, tall=2048: with_starts(
            SLOT_WIDE_MID_ROWS=64 * mid, SLOT_MID_ROUTES=mid, SLOT_WIDE_PREFILL_ROWS=64 * prefill, SLOT_PREFILL_ROUTES=prefill,
            TALL_SLOT_WIDE_PREFILL_ROWS=tall, TALL_SLOT_PREFILL_ROWS=tall)
        return {"base": (make(), 0, 1 << 20), "16": (from_routes(16, 24), 0, 1023), "32": (from_routes(1, 24), 64, 1535),
                "64": (from_routes(1, 2), 128, 2047), "96": (from_routes(1, 2, 1025), 1025, 1 << 20)}
    taller = with_starts()
    taller.decode_1bit_max_rows = 0
    tallest = with_starts(TALL_PREFILL_ROWS=128)
    tallest.decode_1bit_max_rows = 0
    return {"base": (make(), 0, 1 << 20), "32": (taller, 86, 511), "96": (tallest, 128, 1 << 20)}


def main():
    sparks = int(sys.argv[1])
    ab.HOST_US, ab.BLOCKS, ab.PAIRS = 4000, 4, 3
    gen, rng = torch.Generator(device=D).manual_seed(28), np.random.default_rng(28)
    with set_current_vllm_config(VllmConfig()):
        arms = plans(sparks)
        for plan, _, _ in arms.values():
            plan.declare_kernels()
        base = arms["base"][0]
        weights = base.prepare_weights(*weights_of(base.intermediate, gen))
        torch.cuda.empty_cache()
        slots = {"expert_to_slot": torch.arange(EXPERTS, dtype=torch.int32, device=D)} if sparks <= 2 else {}
        for rows in [int(a) for a in sys.argv[2:]] or ROWS[sparks <= 2]:
            for kind, turn in (("text", 0), ("text", 1), ("requests", 0)):
                if kind == "requests" and (rows % 6 or rows > 96 * sparks):
                    continue
                ids = torch.from_numpy(recorded(rows, kind, turn, rng)).to(D).contiguous()
                counts = torch.bincount(ids[ids >= 0].flatten().long(), minlength=EXPERTS)
                tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=D) * 0.5).bfloat16())
                routed = (torch.rand((rows, TOPK), generator=gen, device=D) + 0.1).contiguous()
                shared, out = torch.randn((rows, HIDDEN), generator=gen, device=D).bfloat16(), torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=D)
                run = lambda plan: lambda i: plan.run(tokens, ids, routed, weights, out, shared=shared, **slots)
                compare({name: run(plan) for name, (plan, first, last) in arms.items() if first <= rows <= last}, "base", lambda i: [out], count=1, states=("cold",),
                        note=dict(sparks=sparks, rows=rows, kind=kind, turn=turn, height=base.tile_height(rows), experts=int((counts > 0).sum()),
                                  tiles={h: int((counts + h - 1).div(h, rounding_mode="floor").sum()) for h in (16, 32, 64, 96)}))


if __name__ == "__main__":
    main()
