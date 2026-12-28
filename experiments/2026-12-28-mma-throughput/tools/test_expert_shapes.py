"""The expert kernels at the sizes of one to four Sparks, from one row to a long prompt: 384 experts, a slot table on one and two Sparks.

The repository's tests use smaller sizes, which are other kernels. At the base commit a plan with a slot table never builds the 96-row prompt
kernels: its 32-row tiles start at 1,024 rows, and the 96-row ones are only built if they start above that (TALL_PREFILL_ROWS is 512). This is
being fixed on another branch, so here they start at 2,048 rows for those shapes. Run under mma_pairs.py (tests.sh)."""
import os

import pytest
import torch
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8

EXPERTS, HIDDEN, INTER = 384, 5120, 2304
DECODE = (1, 3, 6, 12, 16, 24, 32, 48, 64)
PROMPT = (128, 256, 512, 1024, 1536, 2048, 8192, 16384)


def experts(n, k, gen):
    """Random packed E2M1 weights and scale exponents that fit the 1-bit codes, with 4% exceptions."""
    packed = torch.randint(0, 256, (EXPERTS, n, k // 2), dtype=torch.uint8, generator=gen, device="cuda")
    low = torch.randint(118, 126, (EXPERTS, n, 1), dtype=torch.uint8, generator=gen, device="cuda")
    scales = low + torch.randint(0, 2, (EXPERTS, n, k // 32), dtype=torch.uint8, generator=gen, device="cuda")
    other = torch.randint(0, 25, scales.shape, dtype=torch.uint8, generator=gen, device="cuda") == 0
    return packed, torch.where(other, torch.randint(115, 132, scales.shape, dtype=torch.uint8, generator=gen, device="cuda"), scales)


@pytest.mark.parametrize("sparks,topk,counts", [(1, 6, DECODE + PROMPT), (4, 6, DECODE + PROMPT), (2, 6, DECODE + PROMPT), (3, 6, DECODE + PROMPT), (1, 3, DECODE), (4, 3, DECODE)],
                         ids=lambda v: str(v) if isinstance(v, int) else "counts0")
def test_experts(sparks, topk, counts, monkeypatch):
    table = sparks < 3
    if table:
        monkeypatch.setattr(moe, "TALL_PREFILL_ROWS", 2048)
    inter = INTER // sparks
    plan = moe.MoeExpertsV41Plan(EXPERTS, topk, HIDDEN, inter, swiglu_limit=10.0, idx_dtypes=(torch.int32,), narrow_codes=True, slot_map=table, world_size=sparks)
    plan.declare_kernels()
    gen = torch.Generator("cuda").manual_seed(sparks)
    weights = plan.prepare_weights(*experts(2 * inter, HIDDEN, gen), *experts(HIDDEN, inter, gen))
    torch.cuda.empty_cache()
    slots = dict(expert_to_slot=torch.arange(EXPERTS, dtype=torch.int32, device="cuda")) if table else {}
    for rows in map(int, os.environ["ROWS"].split()) if os.environ.get("ROWS") else counts:
        tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device="cuda") * 0.5).bfloat16())
        ids = torch.rand((rows, EXPERTS), generator=gen, device="cuda").topk(topk, dim=-1).indices.int().contiguous()
        route_weights = torch.softmax(torch.randn((rows, topk), generator=gen, device="cuda"), dim=-1).contiguous()
        shared = (torch.randn((rows, HIDDEN), generator=gen, device="cuda") * 0.1).bfloat16()
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        plan.run(tokens, ids, route_weights, weights, out, shared=shared, **slots)
        print("rows", rows, "tile", plan.tile_height(rows), "strips", plan._uses_column_strips(rows), "ticket", plan.can_run_l2_ticket_direct(rows), "bands", plan.can_run_banded(rows))
        if plan.can_run_l2_ticket_direct(rows):
            plan.run_l2_ticket_direct(tokens, ids, route_weights, weights, torch.empty_like(out), shared=shared, **slots)
        if plan.can_run_banded(rows):
            run_band = plan.run_banded(tokens, ids, route_weights, weights, shared=shared, **slots)
            width, local = HIDDEN // plan._default_bands, rows // sparks
            direct = getattr(run_band, "_sp_banded_direct", None)
            if direct and rows % sparks == 0:
                send = torch.empty((sparks, local, width), dtype=torch.bfloat16, device="cuda")
                direct(0, send, torch.empty((local, width), dtype=torch.bfloat16, device="cuda"), 0, sparks, local, 0)
            run_band = plan.run_banded(tokens, ids, route_weights, weights, shared=shared, **slots)
            run_band(1)(0, rows, torch.empty((rows, width), dtype=torch.bfloat16, device="cuda"))
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
