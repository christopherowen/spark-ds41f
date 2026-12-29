"""A split step's experts of 205 to 768 rows, in whole rows (as served without this change) and in bands (with it), on the checkout's kernels.   bands_today.py SPARKS [ROWS...]

Every arm writes what the exchange sends: a block of rows for every Spark. The exchange itself is not timed. The routes are recorded text, the weights the checkpoint's (MODEL_DIR).
Needs experiments/2026-12-28-kernel-limits-next/tools of ebe4dc34684 beside it: tile_heights.py and text-routes.npz.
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
ROWS = {3: (205, 256, 288, 320, 384, 448, 511, 512, 568, 640, 768), 4: (409, 448, 480, 511, 512, 568, 640, 768)}


def main():
    sparks = int(sys.argv[1])
    ab.HOST_US, ab.PAIRS = 3000, 4
    gen, rng = torch.Generator(device=D).manual_seed(30), np.random.default_rng(30)
    with set_current_vllm_config(VllmConfig()):
        plan = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, {3: 768, 4: 576}[sparks], swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS,
                                     narrow_codes=True, slot_map=False, world_size=sparks)
        plan.declare_kernels()
        weights = plan.prepare_weights(*weights_of(plan.intermediate, gen))
        torch.cuda.empty_cache()
        bands = plan._default_bands
        for rows in [int(a) for a in sys.argv[2:]] or ROWS[sparks]:
            local = -(-rows // sparks)
            whole = torch.empty((sparks, local, HIDDEN), dtype=torch.bfloat16, device=D)
            banded = torch.empty((bands, sparks, local, HIDDEN // bands), dtype=torch.bfloat16, device=D)
            blocks = [(owner, owner * local, min(rows, (owner + 1) * local)) for owner in (*range(1, sparks), 0) if owner * local < rows]
            space = torch.empty(moe.workspace_bytes(plan.workspace_specs(rows, torch.int32)), dtype=torch.uint8, device=D)
            target, last = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=D), []
            for turn in range(3):
                routes = recorded(rows, "text", turn, rng)
                ids = torch.from_numpy(routes).to(D).contiguous()
                tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=D) * 0.5).bfloat16())
                routed = (torch.rand((rows, TOPK), generator=gen, device=D) + 0.1).contiguous()
                shared = torch.randn((rows, HIDDEN), generator=gen, device=D).bfloat16()

                def in_rows(_):
                    combine = plan.run(tokens, ids, routed, weights, None, space, shared, defer_out=target)
                    for owner, first, stop in blocks:
                        combine(first, stop, whole[owner, : stop - first])
                    last[:] = [whole]

                def in_bands(_):
                    direct = plan.run_banded(tokens, ids, routed, weights, space, bands=bands, shared=shared)._sp_banded_direct
                    for b in range(bands):
                        direct(b, banded[b], banded[b, 0], 0, sparks, local, 0)
                    last[:] = [banded]

                def in_order(_):
                    got = last[0]
                    got = got if got.dim() == 3 else got.permute(1, 2, 0, 3).reshape(sparks, local, HIDDEN)
                    return [got.reshape(-1, HIDDEN)[:rows]]

                ab.compare({"rows": in_rows, "control": in_rows, "bands": in_bands}, "rows", lambda i: [whole, banded], count=1, states=("cold",), same=in_order,
                           note=dict(sparks=sparks, layer=int(os.environ.get("EXPERT_LAYER", "20")), rows=rows, turn=turn, height=plan.tile_height(rows), experts=len(np.unique(routes))))


main()
