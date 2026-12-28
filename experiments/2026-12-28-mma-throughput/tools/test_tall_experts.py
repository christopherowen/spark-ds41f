"""The prompt's 96-row expert kernels with a slot table, at the sizes of one Spark and of two.

At the base commit such a plan never builds them: its 32-row tiles start at 1,024 rows, and the 96-row ones are only built if they start above
that (TALL_PREFILL_ROWS is 512). Here they start at 2,048 rows. Run under mma_pairs.py (tests.sh), which times and compares both builds."""
import pytest
import torch
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8

EXPERTS, TOPK, HIDDEN = 384, 6, 5120


def experts(n, k, seed):
    """Random packed E2M1 weights and their scale exponents; expert 1 needs wide scale codes, as in the repository's own tests."""
    gen = torch.Generator("cuda").manual_seed(seed)
    packed = torch.randint(0, 256, (EXPERTS, n, k // 2), dtype=torch.uint8, generator=gen, device="cuda")
    scales = torch.randint(118, 122, (EXPERTS, n, k // 32), dtype=torch.uint8, generator=gen, device="cuda")
    scales[1, 0, 0], scales[1, 0, 1] = 118, 123
    return packed, scales


@pytest.mark.parametrize("inter,sparks", [(2304, 1), (1152, 2)])
def test_tall_experts(inter, sparks, monkeypatch):
    monkeypatch.setattr(moe, "TALL_PREFILL_ROWS", 2048)
    plan = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True,
                                 slot_map=True, world_size=sparks, late_rows=16)
    assert plan.tall_dispatch
    plan.declare_kernels()
    weights = plan.prepare_weights(*experts(2 * inter, HIDDEN, 1), *experts(HIDDEN, inter, 2))
    torch.cuda.empty_cache()
    slots = torch.arange(EXPERTS, dtype=torch.int32, device="cuda")
    for rows in (2048, 4096, 8192, 16384):
        assert plan.tile_height(rows) == 96
        gen = torch.Generator("cuda").manual_seed(rows)
        tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device="cuda") * 0.5).bfloat16())
        ids = torch.rand((rows, EXPERTS), generator=gen, device="cuda").argsort(dim=1)[:, :TOPK].int().contiguous()
        route_weights = (torch.rand((rows, TOPK), generator=gen, device="cuda") + 0.1).contiguous()
        shared = torch.randn((rows, HIDDEN), generator=gen, device="cuda").bfloat16()
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        plan.run(tokens, ids, route_weights, weights, out, shared=shared, expert_to_slot=slots)
        if plan.can_run_banded(rows):
            bands = plan._default_bands
            run_band = plan.run_banded(tokens, ids, route_weights, weights, bands=bands, expert_to_slot=slots, shared=shared)
            parts = [torch.empty((rows, HIDDEN // bands), dtype=torch.bfloat16, device="cuda") for _ in range(bands)]
            for band, part in enumerate(parts):
                run_band(band)(0, rows, part)
            assert torch.equal(torch.cat(parts, dim=1).view(torch.int16), out.view(torch.int16))
        torch.cuda.empty_cache()
