# SPDX-License-Identifier: Apache-2.0
"""The even split of the routed experts (``model/expert_split.py``) on one GPU.

1. A plan that leaves the zeros after a rank's part in memory gives the bits of one that
   computes them, from 1 to 1,024 rows, with dead rows, and from scratch memory full of
   NaN: nothing reads what the first kernel did not write.
2. Each of the two decode kernels gives the same bits when those columns hold anything
   else, and the stock kernels do not: the flag reaches both.
3. A row has one result alone, in a decode batch and in a prompt.
4. The down kernels that write to the network compile; one GPU cannot run them.
5. Eight ranks' parts add up to the whole expert, in the stock layout and in the split.
6. A deployment with expert slots keeps the stock layout, known before a layer has slots.
"""

from types import SimpleNamespace

import pytest
import torch
from spark_ds41.model.expert_split import expert_split, fill_tails, layer_split
from spark_ds41.tilelang.linear import cast_mxfp8
from spark_ds41.tilelang.moe import w2_fused_combine_1bit_roce, workspace_bytes
from spark_ds41.tilelang.roce_direct import DirectRoceSpec
from tests.kernels.moe.test_deepseek_v41_tilelang_moe import (
    LIMIT,
    _experts,
    _gen,
    _plan,
    _reference,
    _routes,
)

DEVICE = "cuda"
TOTAL, WORLD, HIDDEN, EXPERTS, TOPK = 2304, 8, 5120, 64, 6
ROWS = [1, 2, 3, 4, 6, 8, 12, 15, 16, 17, 18, 24, 32, 33, 48, 64, 95, 96, 192, 768, 1024]  # fmt: skip


@pytest.fixture(scope="module")
def plans():
    split = expert_split(TOTAL, WORLD, 0)
    w13, w13_sf, _ = _experts(EXPERTS, 2 * split.stored, HIDDEN, 1)
    w2, w2_sf, _ = _experts(EXPERTS, HIDDEN, split.stored, 2)
    torch.cuda.empty_cache()
    # More than 32 scale exceptions in one tile of the half slab, among the real columns.
    w13_sf[2, 256 : split.columns, 0:2] = 112
    fill_tails(split, w13, w13_sf, w2, w2_sf)
    args = (EXPERTS, TOPK, HIDDEN, split.stored)
    # The engine's router emits int32. Without this and the row limit the plans would
    # also compile kernels that no test here runs.
    config = {
        "swiglu_limit": LIMIT,
        "world_size": WORLD,
        "idx_dtypes": (torch.int32,),
        "max_rows": max(ROWS),
    }
    zeros, skips = _plan(*args, **config), _plan(*args, **config, half_slab=True)
    weights = zeros.prepare_weights(w13, w13_sf, w2, w2_sf)
    # The same scales over other codes in the columns after the part.
    w13, w2 = w13.clone(), w2.clone()
    for half in (0, split.stored):
        w13[:, half + split.columns : half + split.stored] = 0x77
    w2[:, :, split.columns // 2 :] = 0x77
    return zeros, skips, weights, zeros.prepare_weights(w13, w13_sf, w2, w2_sf)


def _run(plan, weights, x, ids, route_weights, shared, fill):
    out = torch.empty_like(x)
    workspace = torch.full(
        (workspace_bytes(plan.workspace_specs(x.shape[0], ids.dtype)),),
        fill,
        dtype=torch.uint8,
        device=DEVICE,
    )
    plan.run(cast_mxfp8(x), ids, route_weights, weights, out, workspace, shared)
    return out


def _launches(plan, *run):
    """``_run`` and its gate and down launches, each as its kernel and arguments."""
    names = {
        "decode_w13_1bit": "gate",
        "decode_w13_1bit_m1": "gate",
        "decode_w2_1bit": "down",
    }
    kernels, calls = {name: getattr(plan, name) for name in names}, {}

    def record(name):
        def launch(*args):
            calls[names[name]] = (kernels[name], args)
            return kernels[name](*args)

        return launch

    try:
        for name in names:
            setattr(plan, name, record(name))
        out = _run(plan, *run)
    finally:
        for name, kernel in kernels.items():
            setattr(plan, name, kernel)
    return out, calls


def _same_bytes(a, b):
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _inputs(rows, seed):
    x = (torch.randn((rows, HIDDEN), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    shared = torch.randn((rows, HIDDEN), generator=_gen(5), device=DEVICE).bfloat16()
    return x, shared, *_routes(rows, EXPERTS, TOPK, seed, torch.int32)


@pytest.mark.parametrize("dead", [False, True], ids=["live", "dead-rows"])
@pytest.mark.parametrize("rows", ROWS)
def test_leaving_zeros_in_memory_keeps_the_bits(plans, rows, dead):
    zeros, skips, weights, _ = plans
    assert skips.has_decode_1bit
    x, shared, ids, route_weights = _inputs(rows, 4 + rows)
    if dead:
        ids[rows // 2 :] = -1
    want = _run(zeros, weights, x, ids, route_weights, shared, 0)
    # 0xFF is NaN in E4M3 and the largest scale: a read of what is not written would show.
    got = _run(skips, weights, x, ids, route_weights, shared, 0xFF)
    assert not want.isnan().any()
    assert torch.equal(got, want)


@pytest.mark.parametrize("rows", [1, 3, 6, 16, 48, 96, 768])
def test_both_kernels_leave_the_columns_in_memory(plans, rows):
    """Two rows (the combined kernel) and prompts read them, so they are not here."""
    zeros, skips, weights, noisy = plans
    x, shared, ids, route_weights = _inputs(rows, 4 + rows)
    run = (x, ids, route_weights, shared, 0xFF)
    want, quiet = _launches(zeros, weights, *run)
    read, loud = _launches(zeros, noisy, *run)
    got, left = _launches(skips, noisy, *run)
    # The gate kernel's activations and scales, then the output.
    quiet_h, loud_h, left_h = (calls["gate"][1][-2:] for calls in (quiet, loud, left))
    assert not _same_bytes(loud_h[0], quiet_h[0]), "the stock kernel reads the noise"
    assert not torch.equal(read, want), "the stock kernels read the noise"
    assert all(map(_same_bytes, left_h, quiet_h))
    assert torch.equal(got, want)
    # The down kernel alone: on activations and weights that are both full of noise.
    left["down"][0](*loud["down"][1])
    assert torch.equal(read, want)


def test_a_row_has_one_result_at_every_batch_size(plans, rows=1024):
    """The prompt kernels compute the zeros, the decode kernels leave them in memory."""
    _, skips, weights, _ = plans
    x, shared, ids, route_weights = _inputs(rows, 9)
    whole = _run(skips, weights, x, ids, route_weights, shared, 0xFF)
    for part in (1, 2, 3, 12, 16, 17, 64, 96):
        cut = slice(5, 5 + part)
        alone = _run(
            skips, weights, x[cut], ids[cut], route_weights[cut], shared[cut], 0xFF
        )
        assert torch.equal(alone, whole[cut]), f"{part} rows alone"


@pytest.mark.parametrize("lanes", [2])
@pytest.mark.parametrize("steps", [1, 2])
def test_the_network_kernels_compile(steps, lanes):
    two = {"row_tiles": 40, "part_tiles": 5, "sliced": True} if steps == 2 else {}
    spec = DirectRoceSpec(
        world=WORLD,
        rank=0,
        lanes=lanes,
        neighbor_lanes=lanes,
        slots=2,
        flag_stride=64,
        ring4=False,
        single_lane_max_bytes=1 << 20,
        **two,
    )
    assert w2_fused_combine_1bit_roce(
        HIDDEN, expert_split(TOTAL, WORLD, 0).stored, spec, topk=TOPK, block_M=16,
        block_N=128, num_stages=2, slot_map=False, half_slab=True,
    )  # fmt: skip


@pytest.mark.parametrize("rows", [2, 3, 6, 24])
@pytest.mark.parametrize("layout", ["stock", "split"])
def test_the_ranks_add_up_to_the_whole_expert(layout, rows, hidden=512, experts=16):
    w13, w13_sf, v13 = _experts(experts, 2 * TOTAL, hidden, 1)
    w2, w2_sf, v2 = _experts(experts, hidden, TOTAL, 2)
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    ids, route_weights = _routes(rows, experts, TOPK, 4, torch.int32)
    total = torch.zeros((rows, hidden), device=DEVICE)
    for rank in range(WORLD):
        split = expert_split(TOTAL, WORLD, rank)
        stored = split.stored
        start = split.start if layout == "split" else rank * stored
        width = split.columns if layout == "split" else min(stored, TOTAL - start)
        p13 = torch.zeros(
            (experts, 2 * stored, hidden // 2), dtype=torch.uint8, device=DEVICE
        )
        s13 = torch.full(
            (experts, 2 * stored, hidden // 32), 119, dtype=torch.uint8, device=DEVICE
        )
        p2 = torch.zeros(
            (experts, hidden, stored // 2), dtype=torch.uint8, device=DEVICE
        )
        s2 = torch.full(
            (experts, hidden, stored // 32), 119, dtype=torch.uint8, device=DEVICE
        )
        for half in (0, 1):
            src, dst = half * TOTAL + start, half * stored
            p13[:, dst : dst + width] = w13[:, src : src + width]
            s13[:, dst : dst + width] = w13_sf[:, src : src + width]
        p2[..., : width // 2] = w2[..., start // 2 : (start + width) // 2]
        s2[..., : width // 32] = w2_sf[..., start // 32 : (start + width) // 32]
        if layout == "split":
            fill_tails(split, p13, s13, p2, s2)
        plan = _plan(
            experts,
            TOPK,
            hidden,
            stored,
            swiglu_limit=LIMIT,
            half_slab=layout == "split",
        )
        out = torch.empty_like(x)
        plan.run(
            cast_mxfp8(x),
            ids,
            route_weights,
            plan.prepare_weights(p13, s13, p2, s2),
            out,
        )
        total += out.float()
    ref = _reference(x, ids, route_weights, v13, v2, TOTAL)
    scale = ref.abs().max().item()
    torch.testing.assert_close(total, ref, rtol=3e-2, atol=3e-2 * scale)


@pytest.mark.parametrize(
    "offload, splits",
    [
        (None, True),
        ({"slots": 0}, True),
        ({"slots": 48}, False),
        ({"slots": "auto"}, False),
    ],
    ids=["none", "zero", "some", "auto"],
)
def test_expert_slots_keep_the_stock_layout(offload, splits):
    config = SimpleNamespace(
        additional_config={} if offload is None else {"expert_offload": offload}
    )
    split = layer_split(config, TOTAL, WORLD, 0)
    assert split == (expert_split(TOTAL, WORLD, 0) if splits else None)
    assert expert_split(TOTAL, WORLD, 0) is not None
