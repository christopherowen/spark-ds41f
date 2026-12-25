# SPDX-License-Identifier: Apache-2.0
"""GPU bit-for-bit kernel tests for paired expert read (3f40af113f4).

Compiles ``MoeExpertsV41Plan`` (including ``ws_gate_up_96(..., tile_launches=True)``
and ``tall_down_l2_ticket``) at TP4's production dimensions (384 experts, top-6,
hidden=5120, intermediate=576, world_size=4, max_rows=37056) on an SM121 GPU and
verifies that one paired call equals two half-length calls bit for bit:
- ``36,864`` rows against two ``18,432``-row calls (tp4-ring paired size)
- ``32,768`` rows against two ``16,384``-row calls (tp4-switched paired size)
across ``run_banded`` (with and without ``shared``) and ``_sp_banded_direct``
(``l2_ticket_kernel`` with ``ab_remap=0`` and ``ab_remap=Qa``).
"""

from __future__ import annotations

import pytest
import torch

from spark_ds41.model.kernels import ab_ffn_split
from spark_ds41.tilelang import linear, moe as tl_moe
from spark_ds41.tilelang.linear import MXFP8Rows


@pytest.fixture(scope="module")
def compiled_paired_plan():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("requires SM12x CUDA device")
    device = torch.device("cuda")
    torch.manual_seed(20261225)
    num_experts, topk, hidden, inter, world = 384, 6, 5120, 576, 4
    plan = tl_moe.MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        inter,
        swiglu_limit=7.0,
        out_dtype=torch.float32,
        idx_dtypes=(torch.int32,),
        narrow_codes=True,
        max_rows=37_056,
        world_size=world,
    )
    assert plan._pairs_w1_w3, "plan must enable paired W1/W3 launches"
    for name, kernel in tl_moe._launch(plan.kernels()).items():
        setattr(plan, name, kernel)
    for dispatch in plan._dispatches():
        dispatch.bind()
    assert hasattr(plan, "tall_gate_up_launches"), "tall_gate_up_launches not bound"

    w13 = torch.randint(
        -128, 127, (num_experts, 2 * inter, hidden // 2), dtype=torch.int8, device=device
    )
    w13_sf = torch.randint(
        118, 130, (num_experts, 2 * inter, hidden // 32), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        -128, 127, (num_experts, hidden, inter // 2), dtype=torch.int8, device=device
    )
    w2_sf = torch.randint(
        118, 130, (num_experts, hidden, inter // 32), dtype=torch.uint8, device=device
    )
    weights = plan.prepare_weights(w13, w13_sf, w2, w2_sf)
    return plan, weights, device


def _slice_mxfp8(x_q: MXFP8Rows, s: slice) -> MXFP8Rows:
    return MXFP8Rows(x_q.rows[s], x_q.values[s], x_q.scales[s])


def _eval_banded(plan, x_q, topk_ids, topk_weights, weights, bands: int, shared=None) -> torch.Tensor:
    rows = int(topk_ids.shape[0])
    hidden = plan.hidden
    band_h = hidden // bands
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=x_q.values.device)
    run_band = plan.run_banded(
        x_q, topk_ids, topk_weights, weights, bands=bands, shared=shared
    )
    for b in range(bands):
        cb = run_band(b)
        part = torch.empty((rows, band_h), dtype=torch.bfloat16, device=x_q.values.device)
        cb(0, rows, part)
        out[:, b * band_h : (b + 1) * band_h].copy_(part)
    return out


def _eval_sp_direct(
    plan,
    x_q,
    topk_ids,
    topk_weights,
    weights,
    bands: int,
    *,
    shared=None,
    self_rank: int = 1,
    world_size: int = 4,
    ab_remap: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = int(topk_ids.shape[0])
    assert rows % world_size == 0
    local_rows = rows // world_size
    band_h = plan.hidden // bands
    dev = x_q.values.device
    run_band = plan.run_banded(
        x_q, topk_ids, topk_weights, weights, bands=bands, shared=shared
    )
    direct = getattr(run_band, "_sp_banded_direct", None)
    assert direct is not None, "_sp_banded_direct (l2_ticket_kernel) must be available"

    all_sends = torch.empty(
        (bands, world_size, local_rows, band_h), dtype=torch.bfloat16, device=dev
    )
    all_self = torch.empty((bands, local_rows, band_h), dtype=torch.bfloat16, device=dev)
    for b in range(bands):
        send_buf = torch.full(
            (world_size, local_rows, band_h), -1.0, dtype=torch.bfloat16, device=dev
        )
        recv_self = torch.full(
            (local_rows, band_h), -2.0, dtype=torch.bfloat16, device=dev
        )
        direct(
            b,
            send_buf,
            recv_self,
            self_rank,
            world_size,
            local_rows,
            ab_remap,
        )
        all_sends[b].copy_(send_buf)
        all_self[b].copy_(recv_self)
    return all_sends, all_self


@pytest.mark.parametrize("rows", [36_864, 32_768])
@pytest.mark.parametrize("with_shared", [False, True])
def test_paired_banded_equals_two_half_calls_bit_for_bit(
    compiled_paired_plan, rows: int, with_shared: bool
):
    """One paired ``run_banded`` call on ``rows`` (36,864 = 2x18,432 and
    32,768 = 2x16,384) equals two half-length calls bit for bit."""
    plan, weights, device = compiled_paired_plan
    half = rows // 2
    assert plan.w2_halves(rows) == (slice(0, half), slice(half, rows))
    assert plan.w2_halves(half) == (slice(0, half),)
    bands = plan._default_bands
    assert plan.can_run_banded(rows, bands)

    gen = torch.Generator(device).manual_seed(1000 + rows + int(with_shared))
    x = (
        torch.randn((rows, plan.hidden), generator=gen, device=device, dtype=torch.float32)
        * 0.25
    ).to(torch.bfloat16)
    x_q = linear.cast_mxfp8(x)
    topk_ids = torch.randint(
        0, plan.num_experts, (rows, plan.topk), generator=gen, device=device, dtype=torch.int32
    )
    topk_weights = torch.rand(
        (rows, plan.topk), generator=gen, device=device, dtype=torch.float32
    )
    shared = (
        (
            torch.randn(
                (rows, plan.hidden), generator=gen, device=device, dtype=torch.float32
            )
            * 0.1
        ).to(torch.bfloat16)
        if with_shared
        else None
    )

    paired_out = _eval_banded(
        plan, x_q, topk_ids, topk_weights, weights, bands, shared=shared
    )
    s0, s1 = slice(0, half), slice(half, rows)
    out0 = _eval_banded(
        plan,
        _slice_mxfp8(x_q, s0),
        topk_ids[s0],
        topk_weights[s0],
        weights,
        bands,
        shared=None if shared is None else shared[s0],
    )
    out1 = _eval_banded(
        plan,
        _slice_mxfp8(x_q, s1),
        topk_ids[s1],
        topk_weights[s1],
        weights,
        bands,
        shared=None if shared is None else shared[s1],
    )
    ref_out = torch.cat([out0, out1], dim=0)
    diff = (paired_out.view(torch.int16) != ref_out.view(torch.int16)).sum().item()
    assert diff == 0, f"rows={rows} with_shared={with_shared}: {diff} BF16 words differed"


@pytest.mark.parametrize("rows", [36_864, 32_768])
def test_paired_sp_l2_ticket_equals_two_half_calls_and_ab_remap_bit_for_bit(
    compiled_paired_plan, rows: int
):
    """One paired ``_sp_banded_direct`` (``l2_ticket_kernel``) call equals two
    half-length calls bit for bit, and ``ab_remap=Qa`` on AB-ordered rows equals
    ``ab_remap=0`` on rank-major rows bit for bit."""
    plan, weights, device = compiled_paired_plan
    world = 4
    half = rows // 2
    local = rows // world
    half_local = half // world
    bands = plan._default_bands
    self_rank = 1

    gen = torch.Generator(device).manual_seed(2000 + rows)
    x = (
        torch.randn((rows, plan.hidden), generator=gen, device=device, dtype=torch.float32)
        * 0.25
    ).to(torch.bfloat16)
    x_q = linear.cast_mxfp8(x)
    topk_ids = torch.randint(
        0, plan.num_experts, (rows, plan.topk), generator=gen, device=device, dtype=torch.int32
    )
    topk_weights = torch.rand(
        (rows, plan.topk), generator=gen, device=device, dtype=torch.float32
    )
    shared = (
        torch.randn((rows, plan.hidden), generator=gen, device=device, dtype=torch.float32)
        * 0.1
    ).to(torch.bfloat16)

    # 1. Paired ab_remap=0 vs two half-length calls (world_size=1 flat row check + world_size=4)
    sends_paired, self_paired = _eval_sp_direct(
        plan,
        x_q,
        topk_ids,
        topk_weights,
        weights,
        bands,
        shared=shared,
        self_rank=self_rank,
        world_size=world,
        ab_remap=0,
    )
    # Reassemble flat (rows, hidden) from sends_paired + self_paired
    band_h = plan.hidden // bands
    flat_paired = torch.empty((rows, plan.hidden), dtype=torch.bfloat16, device=device)
    for b in range(bands):
        for r in range(world):
            src = self_paired[b] if r == self_rank else sends_paired[b, r]
            flat_paired[r * local : (r + 1) * local, b * band_h : (b + 1) * band_h].copy_(src)

    # Two half-length _sp_banded_direct calls (world_size=2 on each half or world_size=4 on sub-slices)
    flat_two = torch.empty_like(flat_paired)
    for h_idx, sl in enumerate((slice(0, half), slice(half, rows))):
        s_h, self_h = _eval_sp_direct(
            plan,
            _slice_mxfp8(x_q, sl),
            topk_ids[sl],
            topk_weights[sl],
            weights,
            bands,
            shared=shared[sl],
            self_rank=self_rank,
            world_size=world,
            ab_remap=0,
        )
        for b in range(bands):
            for r in range(world):
                src = self_h[b] if r == self_rank else s_h[b, r]
                base = sl.start + r * half_local
                flat_two[base : base + half_local, b * band_h : (b + 1) * band_h].copy_(src)

    diff_two = (flat_paired.view(torch.int16) != flat_two.view(torch.int16)).sum().item()
    assert diff_two == 0, f"rows={rows} l2_ticket paired vs 2x half: {diff_two} words differed"

    # 2. Check ab_remap = Qa on AB-gathered row permutation against flat_paired
    qa = ab_ffn_split(local)
    qb = local - qa
    perm = []
    for r in range(world):
        perm.extend(range(r * local, r * local + qa))
    for r in range(world):
        perm.extend(range(r * local + qa, (r + 1) * local))
    perm_t = torch.tensor(perm, dtype=torch.long, device=device)
    x_ab_q = MXFP8Rows(x_q.rows[perm_t], x_q.values[perm_t].contiguous(), x_q.scales[perm_t].contiguous())
    sends_ab, self_ab = _eval_sp_direct(
        plan,
        x_ab_q,
        topk_ids[perm_t].contiguous(),
        topk_weights[perm_t].contiguous(),
        weights,
        bands,
        shared=shared[perm_t].contiguous(),
        self_rank=self_rank,
        world_size=world,
        ab_remap=qa,
    )
    for r in range(world):
        if r != self_rank:
            assert torch.equal(
                sends_ab[:, r].view(torch.int16), sends_paired[:, r].view(torch.int16)
            ), f"ab_remap send mismatch on rank {r}"
    assert torch.equal(
        self_ab.view(torch.int16), self_paired.view(torch.int16)
    ), "ab_remap recv_self mismatch"
