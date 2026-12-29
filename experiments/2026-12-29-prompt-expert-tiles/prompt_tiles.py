"""Which tiles should a short prompt's experts take on three and four Sparks, where a decode step of as many rows keeps its own?   prompt_tiles.py SPARKS [ROWS...]

Steps whose expert output is summed whole: up to 204 rows on three Sparks and 409 on four. Three kinds, with the recorded routes of text-routes.npz (layer EXPERT_LAYER):
`text`      a prompt: ROWS rows of neighbouring text
`mixed`     a prompt chunk beside decode steps: half the rows, at least 129, are text, the others requests of six rows, three of them live
`requests`  a decode step: six rows a request, three live
Arms: `base` is what the checkout serves, 16-row tiles with the one-bit scales. `strips`: 96-row tiles in four column strips, as from 512 rows on; its result cannot go
straight into the network's buffer. `whole`: 96-row tiles writing all columns at once; its sum is one launch, as the served one, so it can.
"""
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "2026-12-28-kernel-limits-next/tools"))
import ab
import numpy as np
import torch
from expert_tiers import EXPERTS, HIDDEN, TOPK, weights_of
from tile_heights import recorded

from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8
from vllm.config import VllmConfig, set_current_vllm_config

D = "cuda"
ROWS = {3: (144, 192, 204), 4: (144, 192, 258, 324, 384, 408)}


def mixed(rows, turn, rng):
    text = rows - max(0, min(rows // 2, rows - 129)) // 6 * 6
    return np.concatenate([recorded(text, "text", turn, rng), recorded(rows - text, "requests", turn, rng)])


def main():
    sparks = int(sys.argv[1])
    ab.HOST_US, ab.BLOCKS, ab.PAIRS = 2000, 5, 4
    gen, rng = torch.Generator(device=D).manual_seed(29), np.random.default_rng(29)
    options = dict(swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True, slot_map=False, world_size=sparks)

    def plan(first, **more):  # 96-row tiles from `first` rows on
        served, moe.TALL_PREFILL_ROWS = moe.TALL_PREFILL_ROWS, first
        try:
            made = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, {3: 768, 4: 576}[sparks], **options, **more)
        finally:
            moe.TALL_PREFILL_ROWS = served
        made.declare_kernels()
        return made

    with set_current_vllm_config(VllmConfig()):
        plans = {"base": plan(512), "strips": plan(128), "whole": plan(128, column_strips=1)}
        for name in ("strips", "whole"):
            plans[name].decode_1bit_max_rows = 0
        weights = plans["base"].prepare_weights(*weights_of(plans["base"].intermediate, gen))
        torch.cuda.empty_cache()
        for rows in [int(a) for a in sys.argv[2:]] or ROWS[sparks]:
            assert plans["whole"].tile_height(rows) == moe.TALL_BLOCK_M and not plans["whole"]._uses_column_strips(rows)
            spaces = {n: torch.empty(moe.workspace_bytes(p.workspace_specs(rows, torch.int32)), dtype=torch.uint8, device=D) for n, p in plans.items()}
            for kind, turn in (("text", 0), ("text", 1), ("text", 2), ("mixed", 0), ("mixed", 1), ("requests", 0)):
                routes = mixed(rows, turn, rng) if kind == "mixed" else recorded(rows, kind, turn, rng)
                ids = torch.from_numpy(routes).to(D).contiguous()
                counts = torch.bincount(ids[ids >= 0].flatten().long(), minlength=EXPERTS)
                tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=D) * 0.5).bfloat16())
                routed = (torch.rand((rows, TOPK), generator=gen, device=D) + 0.1).contiguous()
                routed[ids < 0] = 0
                shared, out = torch.randn((rows, HIDDEN), generator=gen, device=D).bfloat16(), torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=D)
                run = lambda n: lambda i: plans[n].run(tokens, ids, routed, weights, out, spaces[n], shared)
                ab.compare({n: run(n) for n in plans}, "base", lambda i: [out], count=1, states=("cold",),
                           note=dict(sparks=sparks, layer=int(os.environ.get("EXPERT_LAYER", "20")), rows=rows, kind=kind, turn=turn, experts=int((counts > 0).sum()),
                                     tiles={h: int((counts + h - 1).div(h, rounding_mode="floor").sum()) for h in (16, 96)}))


main()
