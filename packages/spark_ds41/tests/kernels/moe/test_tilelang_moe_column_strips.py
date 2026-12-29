# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Column-stripped MoE down-projection + combine workspace sizing and 0-ULP parity."""

import pytest
import torch

pytest.importorskip("tilelang")

from spark_ds41.tilelang import prepare
from spark_ds41.tilelang.linear import _calls, cast_mxfp8
from spark_ds41.tilelang.moe import (
    DEFAULT_COLUMN_STRIPS,
    TALL_BLOCK_M,
    MoeDispatchV41Plan,
    MoeExpertsV41Plan,
    carve,
    grouped_fp8_fp4_gemm,
    moe_combine_v41,
    workspace_bytes,
)

LIMIT = 10.0
MIB = 1024 * 1024
E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _require_sm120() -> None:
    from vllm.platforms import current_platform

    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    ):
        pytest.skip("TileLang V4.1 kernels target SM120/SM121")


def _experts(num_experts: int, n: int, k: int, seed: int, device: str = "cuda"):
    """Packed E2M1 ``[E, N, K / 2]`` and UE8M0 ``[E, N, K / 32]`` covering both
    narrow (2-bit) and wide (4-bit) scale-code experts."""
    gen = torch.Generator(device=device).manual_seed(seed)
    codes = torch.randint(0, 16, (num_experts, n, k), generator=gen, device=device)
    exps = torch.randint(
        118, 122, (num_experts, n, k // 32), generator=gen, device=device
    )
    # Force expert 1 onto the 4-bit wide code path so both branches execute.
    exps[1, 0, 0] = 118
    exps[1, 0, 1] = 123
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return packed.contiguous(), exps.to(torch.uint8).contiguous()


def _routes(
    rows: int,
    num_experts: int,
    topk: int,
    seed: int,
    dtype: torch.dtype = torch.int32,
    device: str = "cuda",
):
    gen = torch.Generator(device=device).manual_seed(seed)
    scores = torch.rand((rows, num_experts), generator=gen, device=device)
    ids = scores.argsort(dim=1)[:, :topk].to(dtype).contiguous()
    weights = (torch.rand((rows, topk), generator=gen, device=device) + 0.1).float()
    return ids, weights.contiguous()


def _bound_plan(*args, **kwargs) -> MoeExpertsV41Plan:
    plan = MoeExpertsV41Plan(*args, **kwargs)
    plan.declare_kernels()
    return plan


# -- CPU-runnable workspace, monotonicity, and kernel declaration tests ----


@pytest.mark.parametrize(
    "topk, intermediate, max_16k_mib, max_32k_mib",
    [
        (8, 512, 520.0, 900.0),
        (6, 576, 400.0, 700.0),
        (6, 768, 420.0, 720.0),
    ],
)
def test_column_strip_workspace_specs_16k_and_32k_reduction(
    topk: int, intermediate: int, max_16k_mib: float, max_32k_mib: float
):
    """Column stripping shrinks down_output 4x at 16K and 32K without changing
    hq/h_sf sizes, cutting total workspace below 520 MiB (16K) and 900 MiB (32K)."""
    hidden = 5120
    stripped = MoeExpertsV41Plan(
        384, topk, hidden, intermediate, swiglu_limit=LIMIT, late_rows=16
    )
    unstripped = MoeExpertsV41Plan(
        384,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        late_rows=16,
        column_strips=1,
    )
    assert stripped.num_strips == DEFAULT_COLUMN_STRIPS == 4
    assert stripped.strip_cols == 1280
    assert unstripped.num_strips == 1
    assert unstripped.strip_cols == hidden

    for rows, cap_mib in ((16384, max_16k_mib), (32768, max_32k_mib)):
        s_specs = stripped.workspace_specs(rows, torch.int32)
        u_specs = unstripped.workspace_specs(rows, torch.int32)
        s_bytes = workspace_bytes(s_specs)
        u_bytes = workspace_bytes(u_specs)
        s_y_shape, s_y_dtype = s_specs[-1]
        u_y_shape, u_y_dtype = u_specs[-1]

        assert s_y_dtype == u_y_dtype == torch.bfloat16
        assert s_y_shape == (rows * topk, 1280)
        assert u_y_shape == (rows * topk, hidden)
        # hq and h_sf shapes stay identical.
        assert s_specs[-3] == u_specs[-3]
        assert s_specs[-2] == u_specs[-2]
        # Exact 3/4 reduction of down_output bytes.
        saved_bytes = u_bytes - s_bytes
        expected_saved = rows * topk * (hidden - 1280) * 2
        assert abs(saved_bytes - expected_saved) <= 256
        assert s_bytes / MIB <= cap_mib


@pytest.mark.parametrize("topk, intermediate", [(6, 576), (6, 768), (8, 512)])
def test_column_strip_workspace_monotone_and_decode_untouched(
    topk: int, intermediate: int
):
    """Workspace bytes stay monotonically non-decreasing across every tier
    boundary (so reserve_profile_scratch never under-sizes an unstripped call),
    and decode/mid calls stay completely unstripped."""
    plan = MoeExpertsV41Plan(
        384, topk, 5120, intermediate, swiglu_limit=LIMIT, late_rows=16
    )
    unstripped = MoeExpertsV41Plan(
        384,
        topk,
        5120,
        intermediate,
        swiglu_limit=LIMIT,
        late_rows=16,
        column_strips=1,
    )
    from spark_ds41.tilelang.moe import TALL_PREFILL_ROWS

    prefill_start = (plan.prefill_min_routes + topk - 1) // topk
    strip_start = (
        min(prefill_start, TALL_PREFILL_ROWS) if plan.tall_dispatch else prefill_start
    )
    check_rows = sorted(
        {
            1,
            16,
            192,
            strip_start - 1,
            strip_start,
            767,
            768,
            1023,
            1024,
            prefill_start - 1,
            prefill_start,
            2047,
            2048,
            4095,
            4096,
            8191,
            8192,
            16384,
            32768,
        }
    )
    prev_bytes = 0
    for r in check_rows:
        specs = plan.workspace_specs(r, torch.int32)
        nbytes = workspace_bytes(specs)
        assert nbytes >= prev_bytes, (
            f"workspace shrunk from {prev_bytes} to {nbytes} at rows={r}"
        )
        prev_bytes = nbytes
        if r < strip_start:
            assert not plan._uses_column_strips(r)
            assert specs == unstripped.workspace_specs(r, torch.int32)
        else:
            assert plan._uses_column_strips(r)
            assert specs[-1][0][1] == 1280


def test_column_strip_kernel_declarations_and_guards():
    """Prefill/tall down and combine kernels declare stripped shapes; decode,
    mid, decode-only drafter, and slot-cache plans remain unstripped."""
    plan = MoeExpertsV41Plan(384, 6, 5120, 576, swiglu_limit=LIMIT, late_rows=16)
    calls = plan.kernels()
    for key in ("down", "late_down", "mid_down"):
        assert "strip_N" not in calls[key][2]
    if "prefill_down" in calls:
        assert calls["prefill_down"][2]["strip_N"] == 1280
    assert calls["tall_down"][2]["strip_N"] == 1280
    assert calls["tall_down"][2]["route_output"] is True

    for d in (*plan.decode_dispatch.values(), *plan.dispatch.values()):
        assert d.strip_hidden is None
        dk = d.kernels()
        for call in dk["combine_kernels"].values():
            assert "strip_hidden" not in call[2]
    for d in (*plan.prefill_dispatch.values(), *plan.tall_dispatch.values()):
        assert d.strip_hidden == 1280
        dk = d.kernels()
        for call in dk["combine_kernels"].values():
            assert call[2]["strip_hidden"] == 1280

    # Decode-only drafter (max_rows below prefill_min_routes) stays unstripped.
    drafter = MoeExpertsV41Plan(
        128, 3, 5120, 768, swiglu_limit=LIMIT, max_rows=512, late_rows=16
    )
    assert drafter.num_strips == 1
    assert drafter.strip_cols == 5120

    # Slot-cache plans (TP1/TP2 expert offload) strip prefill down+combine into
    # 2 strips (2560 cols) and declare FP32 wave-accumulation kernels.
    slot_plan = MoeExpertsV41Plan(
        384,
        6,
        5120,
        768,
        swiglu_limit=LIMIT,
        num_slots=256,
        narrow_codes=False,
        slot_map=True,
        late_rows=16,
    )
    assert slot_plan.num_strips == 2
    assert slot_plan.strip_cols == 2560
    assert slot_plan.kernels()["prefill_down"][2]["strip_N"] == 2560
    for d in slot_plan.prefill_dispatch.values():
        assert d.strip_hidden == 2560
        dk = d.kernels()
        assert set(dk["accum_kernels"].keys()) == {False, True}
        assert dk["accum_kernels"][False][2]["accumulate"] is False
        assert dk["accum_kernels"][True][2]["accumulate"] is True
        assert dk["accum_kernels"][True][2]["strip_hidden"] == 2560
    for d in (*slot_plan.decode_dispatch.values(), *slot_plan.dispatch.values()):
        assert d.strip_hidden is None
        assert d.kernels()["accum_kernels"] == {}

    # Invalid explicit column_strips raises clearly.
    with pytest.raises(ValueError):
        MoeExpertsV41Plan(384, 6, 384, 576, column_strips=4, late_rows=16)


# -- GPU 0-ULP bit-for-bit equality and PDL compliance tests ---------------


@pytest.mark.parametrize(
    "hidden, intermediate, num_experts, rows",
    [
        (512, 256, 32, 160),
        (512, 576, 32, 160),
        (5120, 576, 8, 96),
    ],
)
@pytest.mark.parametrize(
    "plan_dtype, out_dtype, use_shared",
    [
        (torch.bfloat16, torch.bfloat16, False),
        (torch.bfloat16, torch.bfloat16, True),
        (torch.float32, torch.float32, False),
        (torch.float32, torch.bfloat16, True),
    ],
)
def test_column_strip_prefill_bit_exact(
    hidden: int,
    intermediate: int,
    num_experts: int,
    rows: int,
    plan_dtype: torch.dtype,
    out_dtype: torch.dtype,
    use_shared: bool,
):
    """Column-stripped prefill down+combine produces exact 0-ULP bit-for-bit
    identical output to unstripped across full-K, K-tail, BF16/FP32, and shared fold."""
    _require_sm120()
    topk = 6
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 11)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 12)
    x = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(13), device="cuda")
        * 0.5
    ).bfloat16()
    shared = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(14), device="cuda")
        .bfloat16()
        if use_shared
        else None
    )
    ids, route_weights = _routes(rows, num_experts, topk, 15, torch.int32)
    ids[5] = -1  # exercise masked padding token under stripping
    tokens = cast_mxfp8(x)

    ref_plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=plan_dtype,
        column_strips=1,
    )
    strip_plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=plan_dtype,
    )
    assert strip_plan.num_strips == 4
    assert strip_plan._uses_column_strips(rows)
    assert not ref_plan._uses_column_strips(rows)

    weights = strip_plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    out_ref = torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
    out_strip = torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
    ref_plan.run(tokens, ids, route_weights, weights, out_ref, shared=shared)
    strip_plan.run(tokens, ids, route_weights, weights, out_strip, shared=shared)

    view_dt = torch.int16 if out_dtype == torch.bfloat16 else torch.int32
    assert torch.equal(out_strip.view(view_dt), out_ref.view(view_dt))


@pytest.mark.parametrize("use_defer_out", [False, True])
@pytest.mark.parametrize(
    "plan_dtype, out_dtype, use_shared",
    [
        (torch.bfloat16, torch.bfloat16, False),
        (torch.float32, torch.bfloat16, True),
    ],
)
def test_column_strip_deferred_combine_bit_exact(
    use_defer_out: bool,
    plan_dtype: torch.dtype,
    out_dtype: torch.dtype,
    use_shared: bool,
):
    """Deferred combine (out=None, with or without pre-allocated defer_out as used
    by TileLangExperts.apply in SP prefill) calls a callable shared addend once and
    matches unstripped bits 0-ULP across arbitrary row slices."""
    _require_sm120()
    num_experts, topk, hidden, intermediate, rows = 32, 6, 512, 576, 160
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 21)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 22)
    x = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(23), device="cuda")
        * 0.5
    ).bfloat16()
    shared = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(24), device="cuda")
        .bfloat16()
        if use_shared
        else None
    )
    ids, route_weights = _routes(rows, num_experts, topk, 25, torch.int32)
    tokens = cast_mxfp8(x)

    ref_plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=plan_dtype,
        column_strips=1,
    )
    strip_plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=plan_dtype,
    )
    assert strip_plan._uses_column_strips(rows)
    weights = strip_plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)

    whole = torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
    ref_plan.run(tokens, ids, route_weights, weights, whole, shared=shared)

    calls = []

    def resolve():
        calls.append(1)
        return shared

    defer_out = (
        torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
        if use_defer_out
        else None
    )
    combine = strip_plan.run(
        tokens,
        ids,
        route_weights,
        weights,
        None,
        shared=resolve if use_shared else None,
        defer_out=defer_out,
    )
    assert calls == ([1] if use_shared else [])
    cuts = [0, 37, 99, 159, rows]
    pieces = []
    for start, stop in zip(cuts, cuts[1:]):
        piece = torch.full(
            (stop - start, hidden), float("nan"), dtype=out_dtype, device="cuda"
        )
        combine(start, stop, piece)
        pieces.append(piece)
    assert calls == ([1] if use_shared else [])
    assert torch.equal(torch.cat(pieces).view(torch.int16), whole.view(torch.int16))


@pytest.mark.parametrize("intermediate", [256, 576])
def test_column_strip_tall_route_output_bit_exact(intermediate: int):
    """128-row tall-prefill route_output=True down+combine with strip_N matches
    unstripped route_output=True 0-ULP bit-for-bit across full-K and K-tail."""
    _require_sm120()
    num_experts, topk, hidden, strip_cols, rows = 16, 6, 512, 128, 128
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 31)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 32)
    x = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(33), device="cuda")
        * 0.5
    ).bfloat16()
    shared = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(34), device="cuda")
        .bfloat16()
    )
    ids, route_weights = _routes(rows, num_experts, topk, 35, torch.int32)
    ids[9] = -1
    tokens = cast_mxfp8(x)

    ref_plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=torch.float32,
        column_strips=1,
    )
    weights = ref_plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    out_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    ref_plan.run(tokens, ids, route_weights, weights, out_ref, shared=shared)

    tall_dispatch = MoeDispatchV41Plan(
        num_experts,
        topk,
        TALL_BLOCK_M,
        hidden,
        torch.int32,
        torch.float32,
        min_routes=513,
        route_output=True,
        strip_hidden=strip_cols,
    )
    tall_gate_up = grouped_fp8_fp4_gemm(
        num_experts,
        2 * intermediate,
        hidden,
        topk,
        True,
        TALL_BLOCK_M,
        128,
        num_stages=2,
        threads=256,
        coded_scales=True,
        narrow_codes=True,
        trigger_after_loop=True,
        swizzle_panel=4,
        fuse_swiglu=True,
        swiglu_limit=LIMIT,
    )
    tall_down_strip = grouped_fp8_fp4_gemm(
        num_experts,
        hidden,
        intermediate,
        1,
        False,
        TALL_BLOCK_M,
        128,
        num_stages=2,
        threads=256,
        coded_scales=True,
        narrow_codes=True,
        trigger_after_loop=True,
        swizzle_panel=4,
        route_output=True,
        strip_N=strip_cols,
    )
    prepare.declare(
        lambda: _calls(tall_dispatch.kernels()), bind=tall_dispatch.bind
    )
    d_specs = tall_dispatch.workspace_specs(rows)
    d_bufs = carve(
        torch.empty(workspace_bytes(d_specs), dtype=torch.uint8, device="cuda"),
        d_specs,
    )
    layout = tall_dispatch.dispatch(ids, route_weights, d_bufs)
    layout_rows = tall_dispatch.tiles(rows) * TALL_BLOCK_M
    hq = torch.empty((layout_rows, intermediate), dtype=torch.float8_e4m3fn, device="cuda")
    h_sf = torch.empty(
        (layout_rows, (intermediate // 32 + 3) // 4 * 4), dtype=torch.uint8, device="cuda"
    )
    y_strip = torch.empty((rows * topk, strip_cols), dtype=torch.bfloat16, device="cuda")
    gate_up_w, down_w = weights
    tall_gate_up(
        tokens.values,
        tokens.scales.view(torch.uint32),
        *(w for w in gate_up_w if w is not None),
        layout["order"],
        layout["tile_expert"],
        layout["layout_weights"],
        hq,
        h_sf,
    )
    out_strip = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    for s in range(hidden // strip_cols):
        tall_down_strip(
            hq,
            h_sf.view(torch.uint32),
            *(w for w in down_w if w is not None),
            layout["order"],
            layout["tile_expert"],
            y_strip,
            s * (strip_cols // 128),
        )
        tall_dispatch.combine(
            y_strip,
            layout,
            out_strip,
            shared=shared,
            col_offset=s * strip_cols,
        )
    assert torch.equal(out_strip.view(torch.int16), out_ref.view(torch.int16))


def test_column_strip_pdl_source_compliance():
    """Stripped down GEMM and stripped combine kernels preserve PDL chain rules."""
    _require_sm120()
    from tilelang import language as T
    from tests.kernels.deepseek_v41_pdl_sources import violations

    down_src = grouped_fp8_fp4_gemm(
        384,
        5120,
        576,
        1,
        False,
        64,
        128,
        num_stages=3,
        coded_scales=True,
        narrow_codes=True,
        trigger_after_loop=True,
        swizzle_panel=4,
        strip_N=1280,
    ).get_kernel_source()
    assert violations(down_src, warp_specialized=False) == []

    tall_src = grouped_fp8_fp4_gemm(
        384,
        5120,
        576,
        1,
        False,
        TALL_BLOCK_M,
        128,
        num_stages=2,
        threads=256,
        coded_scales=True,
        narrow_codes=True,
        trigger_after_loop=True,
        swizzle_panel=4,
        route_output=True,
        strip_N=1280,
    ).get_kernel_source()
    assert violations(tall_src, warp_specialized=False) == []

    comb_src = moe_combine_v41(
        5120, 6, shared=True, weighted=False, out_dtype=T.bfloat16, strip_hidden=1280
    ).get_kernel_source()
    assert violations(comb_src, warp_specialized=False) == []

    accum_src = moe_combine_v41(
        5120,
        6,
        shared=False,
        weighted=False,
        out_dtype=T.float32,
        strip_hidden=1280,
        accumulate=True,
    ).get_kernel_source()
    assert violations(accum_src, warp_specialized=False) == []


@pytest.mark.parametrize(
    "intermediate, min_save_8k, min_save_16k, max_8k_mib, max_16k_mib",
    [
        (1536, 580.0, 1080.0, 760.0, 1280.0),
        (768, 650.0, 1200.0, 620.0, 1050.0),
    ],
)
def test_slot_map_stripped_workspace_reduction_and_monotonicity(
    intermediate: int,
    min_save_8k: float,
    min_save_16k: float,
    max_8k_mib: float,
    max_16k_mib: float,
):
    """Slot-map (TP1/TP2) stripped prefill + FP32 wave accumulator shrinks total
    workspace substantially at 8K and 16K while staying monotone."""
    hidden = 5120
    topk = 6
    stripped = MoeExpertsV41Plan(
        384,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        num_slots=256,
        narrow_codes=False,
        slot_map=True,
        late_rows=16,
    )
    unstripped = MoeExpertsV41Plan(
        384,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        num_slots=256,
        narrow_codes=False,
        slot_map=True,
        late_rows=16,
        column_strips=1,
    )

    def _slot_total(plan: MoeExpertsV41Plan, M: int) -> int:
        nbytes = workspace_bytes(plan.workspace_specs(M, torch.int32))
        if M > 24:
            aligned_off = (nbytes + 255) // 256 * 256
            if plan._uses_column_strips(M):
                accum_b = M * hidden * 4
                prev_r = min(M, (plan.prefill_min_routes - 1) // topk)
                unstripped_y = prev_r * topk * hidden * 2
                nbytes = aligned_off + max(accum_b, unstripped_y)
            else:
                nbytes = aligned_off + M * topk * hidden * 2
        return nbytes

    prev = 0
    for r in (1, 16, 24, 25, 192, 1024, 2047, 2048, 4096, 8192, 16384):
        cur = _slot_total(stripped, r)
        assert cur >= prev, f"slot workspace shrunk from {prev} to {cur} at rows={r}"
        prev = cur

    s8, u8 = _slot_total(stripped, 8192), _slot_total(unstripped, 8192)
    s16, u16 = _slot_total(stripped, 16384), _slot_total(unstripped, 16384)
    assert (u8 - s8) / MIB >= min_save_8k
    assert (u16 - s16) / MIB >= min_save_16k
    assert s8 / MIB <= max_8k_mib
    assert s16 / MIB <= max_16k_mib
    # 16K stripped uses less RAM than 8K unstripped!
    assert s16 < u8


@pytest.mark.parametrize("out_dtype, use_shared", [(torch.bfloat16, True), (torch.float32, False)])
def test_slot_map_stripped_wave_accumulate_parity(
    out_dtype: torch.dtype, use_shared: bool
):
    """Multi-wave stripped FP32 accumulation on a slot-mapped plan matches
    single-pass unstripped output accurately across BF16/FP32 and shared folding."""
    _require_sm120()
    num_experts, topk, hidden, intermediate, rows = 32, 6, 512, 256, 200
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 31)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 32)
    x = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(33), device="cuda")
        * 0.5
    ).bfloat16()
    shared = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(34), device="cuda")
        .bfloat16()
        if use_shared
        else None
    )
    ids, route_weights = _routes(rows, num_experts, topk, 35, torch.int32)
    ids[7] = -1  # masked padding row
    tokens = cast_mxfp8(x)
    expert_to_slot = torch.arange(num_experts, dtype=torch.int32, device="cuda")

    plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=out_dtype,
        idx_dtypes=(torch.int32,),
        num_slots=num_experts,
        narrow_codes=False,
        slot_map=True,
        late_rows=16,
    )
    ref_plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=out_dtype,
        idx_dtypes=(torch.int32,),
        num_slots=num_experts,
        narrow_codes=False,
        slot_map=True,
        late_rows=16,
        column_strips=1,
    )
    assert plan._uses_column_strips(rows)

    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    ref_weights = ref_plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)

    # 1) Single-pass stripped must be 0-ULP bit-identical to unstripped.
    out_single = torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
    out_ref = torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
    plan.run(
        tokens,
        ids,
        route_weights,
        weights,
        out_single,
        shared=shared,
        expert_to_slot=expert_to_slot,
    )
    ref_plan.run(
        tokens,
        ids,
        route_weights,
        ref_weights,
        out_ref,
        shared=shared,
        expert_to_slot=expert_to_slot,
    )
    view_dt = torch.int16 if out_dtype == torch.bfloat16 else torch.int32
    assert torch.equal(out_single.view(view_dt), out_ref.view(view_dt))

    # 2) Multi-wave (3 disjoint expert waves) stripped FP32 accumulation.
    ws_bytes = workspace_bytes(plan.workspace_specs(rows, torch.int32))
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
    accum = torch.empty((rows, hidden), dtype=torch.float32, device="cuda")
    waves = (
        (ids >= 0) & (ids < 10),
        (ids >= 10) & (ids < 22),
        (ids >= 22),
    )
    for w_idx, w_mask in enumerate(waves):
        wave_ids = torch.where(w_mask, ids, -1)
        plan.run_stripped_accumulate(
            tokens,
            wave_ids,
            route_weights,
            weights,
            accum,
            accumulate=(w_idx > 0),
            workspace=ws,
            expert_to_slot=expert_to_slot,
        )
    if shared is not None:
        accum.add_(shared)
    out_wave = torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
    out_wave.copy_(accum)
    if out_dtype == torch.bfloat16:
        assert torch.equal(out_wave.view(torch.int16), out_ref.view(torch.int16))
    else:
        torch.testing.assert_close(out_wave, out_ref, rtol=1e-6, atol=1e-6)

    # 3) Multi-wave stripped scatter + exact k=0..topk-1 combine must be strictly
    #    0-ULP bit-identical for BOTH BF16 and FP32 outputs across arbitrary wave splits.
    from spark_ds41.expert_slots.cache import _scatter_valid_routes_bf16

    y_strips = torch.empty(
        (plan.num_strips, rows * topk, plan.strip_cols),
        dtype=torch.bfloat16,
        device="cuda",
    )
    last_dispatch = None
    last_layout = None
    for w_mask in waves:
        wave_ids = torch.where(w_mask, ids, -1)
        last_dispatch, last_layout = plan.run_stripped_scatter(
            tokens,
            wave_ids,
            route_weights,
            weights,
            y_strips,
            _scatter_valid_routes_bf16,
            workspace=ws,
            expert_to_slot=expert_to_slot,
        )
    assert last_dispatch is not None and last_layout is not None
    combine_route_pos = torch.where(
        ids >= 0,
        torch.arange(rows * topk, dtype=torch.int32, device="cuda").view(rows, topk),
        -1,
    )
    combine_layout = {
        "route_pos": combine_route_pos,
        "layout_weights": last_layout["layout_weights"],
    }
    out_scatter = torch.empty((rows, hidden), dtype=out_dtype, device="cuda")
    for strip_idx in range(plan.num_strips):
        last_dispatch.combine(
            y_strips[strip_idx],
            combine_layout,
            out_scatter,
            shared=shared,
            col_offset=strip_idx * plan.strip_cols,
        )
    assert torch.equal(out_scatter.view(view_dt), out_ref.view(view_dt))


def test_run_banded_on_stripped_slot_map_plan_when_bf16_rows_exceeds_layout_rows():
    """Regression test: run_banded must size y_band from hq.shape[0] (layout_rows),
    not y_buf.shape[0] (which can be inflated by prev_unstripped_equiv on 2-stripped
    slot-map plans such as TP2 at 2048 tokens)."""
    _require_sm120()
    # Choose hidden=5120, inter=256, num_experts=32, topk=6, world_size=2, slot_map=True:
    # prefill_min_routes = 24 * 32 = 768 -> rows=130 has layout_rows < prev_unstripped_equiv!
    num_experts, topk, hidden, intermediate, rows = 32, 6, 5120, 256, 130
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 41)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 42)
    x = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(43), device="cuda")
        * 0.5
    ).bfloat16()
    shared = torch.randn(
        (rows, hidden), generator=torch.Generator("cuda").manual_seed(44), device="cuda"
    ).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 45, torch.int32)
    tokens = cast_mxfp8(x)
    expert_to_slot = torch.arange(num_experts, dtype=torch.int32, device="cuda")

    plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=torch.bfloat16,
        idx_dtypes=(torch.int32,),
        num_slots=num_experts,
        narrow_codes=True,
        slot_map=True,
        world_size=2,
        late_rows=16,
    )
    assert plan._uses_column_strips(rows)
    specs = plan.workspace_specs(rows, torch.int32)
    hq_rows = specs[-3][0][0]
    y_buf_rows = specs[-1][0][0]
    assert y_buf_rows > hq_rows, f"expected inflated y_buf_rows ({y_buf_rows}) > hq_rows ({hq_rows})"
    assert plan.can_run_banded(rows)

    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    out_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    plan.run(
        tokens,
        ids,
        route_weights,
        weights,
        out_ref,
        shared=shared,
        expert_to_slot=expert_to_slot,
    )

    bands = plan._default_bands
    band_h = hidden // bands
    run_band = plan.run_banded(
        tokens,
        ids,
        route_weights,
        weights,
        bands=bands,
        expert_to_slot=expert_to_slot,
        shared=shared,
    )
    parts = []
    for b in range(bands):
        comb = run_band(b)
        buf = torch.empty((rows, band_h), dtype=torch.bfloat16, device="cuda")
        comb(0, rows, buf)
        parts.append(buf)
    out_stitched = torch.cat(parts, dim=1)
    assert torch.equal(out_stitched.view(torch.int16), out_ref.view(torch.int16))


def test_multi_wave_run_stripped_scatter_no_overwrite_and_tall_512_agreement():
    """Regression tests for P0 #3:
    1) _uses_column_strips(rows) agrees with tall_dispatch across 512..1535 rows
       and workspace_specs(rows) covers decode_1bit up to DECODE_1BIT_MAX_ROWS.
    2) Multi-wave run_stripped_scatter with masked (-1) waves keeps route slots
       in exact k=0..topk-1 positions (rank_by_expert=False) so Wave 2 never
       overwrites Wave 1's scattered rows and matches single-pass run() 0-ULP."""
    _require_sm120()
    from spark_ds41.tilelang.moe import DECODE_1BIT_MAX_ROWS, TALL_PREFILL_ROWS

    # Part 1: 512..1535 rows agreement & decode_1bit workspace sizing
    plan_384 = MoeExpertsV41Plan(
        384, 6, 5120, 576, swiglu_limit=LIMIT, narrow_codes=True, late_rows=16
    )
    assert plan_384.tall_dispatch
    for r in (TALL_PREFILL_ROWS, 768, 1024, 1535):
        assert plan_384._uses_column_strips(r), f"rows={r} must use column strips"
    for r in (1, 16, 256, 512, DECODE_1BIT_MAX_ROWS):
        d_disp = plan_384.decode_dispatch[torch.int32]
        d_layout_rows = d_disp.tiles(r) * plan_384.decode_block_M
        from spark_ds41.tilelang.gemm import scale_words

        d_specs = (
            *d_disp.workspace_specs(r),
            ((d_layout_rows, plan_384.intermediate), torch.float8_e4m3fn),
            ((d_layout_rows, 4 * scale_words(plan_384.intermediate)), torch.uint8),
            ((r * plan_384.topk, plan_384.hidden), torch.bfloat16),
        )
        assert workspace_bytes(plan_384.workspace_specs(r, torch.int32)) >= workspace_bytes(
            d_specs
        ), f"workspace_specs({r}) smaller than _run_decode_1bit"

    # Part 2: Multi-wave run_stripped_scatter with slot_map=True (TP1/TP2 offload)
    num_experts, topk, hidden, intermediate, rows = 32, 6, 5120, 256, 160
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 71)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 72)
    x = (
        torch.randn((rows, hidden), generator=torch.Generator("cuda").manual_seed(73), device="cuda")
        * 0.5
    ).bfloat16()
    shared = torch.randn(
        (rows, hidden), generator=torch.Generator("cuda").manual_seed(74), device="cuda"
    ).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 75, torch.int32)
    tokens = cast_mxfp8(x)
    expert_to_slot = torch.arange(num_experts, dtype=torch.int32, device="cuda")

    plan = _bound_plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=torch.bfloat16,
        idx_dtypes=(torch.int32,),
        num_slots=num_experts,
        narrow_codes=True,
        slot_map=True,
        late_rows=16,
    )
    assert plan._uses_column_strips(rows)
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    out_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    plan.run(
        tokens,
        ids,
        route_weights,
        weights,
        out_ref,
        shared=shared,
        expert_to_slot=expert_to_slot,
    )

    # Split experts into two disjoint waves with -1 masks (as cache.py does on TP1/TP2).
    mid = num_experts // 2
    wave1_ids = torch.where(ids < mid, ids, torch.full_like(ids, -1))
    wave2_ids = torch.where(ids >= mid, ids, torch.full_like(ids, -1))
    y_strips = [
        torch.full(
            (rows * topk, plan.strip_cols),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        for _ in range(plan.num_strips)
    ]

    def _scatter(y, route_pos, dst, _cols):
        flat_rp = route_pos.reshape(-1)
        valid = torch.nonzero(flat_rp >= 0, as_tuple=False).reshape(-1)
        if valid.numel():
            dst.index_copy_(0, valid, y.index_select(0, flat_rp.index_select(0, valid).long()))

    disp1, _ = plan.run_stripped_scatter(
        tokens,
        wave1_ids,
        route_weights,
        weights,
        y_strips,
        _scatter,
        expert_to_slot=expert_to_slot,
    )
    disp2, _ = plan.run_stripped_scatter(
        tokens,
        wave2_ids,
        route_weights,
        weights,
        y_strips,
        _scatter,
        expert_to_slot=expert_to_slot,
    )
    assert disp1 is disp2
    out_waves = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    identity_rp = torch.arange(rows * topk, dtype=torch.int32, device="cuda").view(
        rows, topk
    )
    combine_layout = {"route_pos": identity_rp, "layout_weights": route_weights.reshape(-1)}
    for strip_idx in range(plan.num_strips):
        disp2.combine(
            y_strips[strip_idx],
            combine_layout,
            out_waves,
            shared=shared,
            col_offset=strip_idx * plan.strip_cols,
        )
    assert torch.equal(out_waves.view(torch.int16), out_ref.view(torch.int16))


@pytest.mark.parametrize(
    "intermediate, world_size, slots, heights",
    [
        (2304, 1, 5472, {95: 16, 96: 32, 191: 32, 192: 64, 1279: 64, 1280: 96, 2048: 96}),
        (1152, 2, 10240, {204: 16, 205: 32, 567: 32, 568: 64, 1279: 64, 1280: 96, 2048: 96}),
        (768, 3, None, {85: 16, 86: 32, 511: 32, 512: 96, 1536: 96, 2048: 96}),
        (576, 4, None, {85: 16, 86: 32, 511: 32, 512: 96, 1536: 96, 2048: 96}),
    ],
    ids=["one-spark", "two-sparks", "three-sparks", "four-sparks"],
)
def test_long_prompts_take_the_tall_tiles_on_every_shape(
    intermediate: int, world_size: int, slots: int | None, heights: dict[int, int]
):
    """The 96-row kernels exist only where they start after the 32-row ones, which start
    later where the experts live in slots."""
    held = {} if slots is None else {"num_slots": slots, "slot_map": True}
    plan = MoeExpertsV41Plan(
        384, 6, 5120, intermediate, swiglu_limit=LIMIT, idx_dtypes=(torch.int64,),
        world_size=world_size, **held,
    )
    heights = heights | {8192: 96, 16384: 96, 32768: 96}
    assert {rows: plan.tile_height(rows) for rows in heights} == heights
    assert {"tall_gate_up", "tall_down"} <= plan.kernels().keys()
    sizes = [
        workspace_bytes(plan.workspace_specs(rows, torch.int64))
        for rows in (48, 95, 96, 191, 192, 255, 256, 511, 512, 567, 568, 768, 1023, 1024, 1279, 1280, 1535, 1536, 2047, 2048, 3000, 4096, 8192, 16384, 32768)
    ]
    assert sizes == sorted(sizes)


def test_tall_tiles_give_the_same_bits_from_slots(monkeypatch):
    """A prompt step from slots at 96 rows a tile against the 64 rows of before, on the path of
    a layer that reads experts, in two waves, and on that of a layer that has them all."""
    _require_sm120()
    from spark_ds41.tilelang import moe

    num_experts, topk, hidden, intermediate, rows = 64, 6, 5120, 2304, 3072
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 81)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 82)
    gen = torch.Generator("cuda").manual_seed(83)
    x = (torch.randn((rows, hidden), generator=gen, device="cuda") * 0.5).bfloat16()
    shared = torch.randn((rows, hidden), generator=gen, device="cuda").bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 84, torch.int64)
    tokens = cast_mxfp8(x)
    waves = [torch.where((ids < 24) == first, ids, -1) for first in (True, False)]

    def outputs(start: int, height: int):
        monkeypatch.setattr(moe, "TALL_SLOT_PREFILL_ROWS", start)
        plan = _bound_plan(
            num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT,
            out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,), num_slots=num_experts,
            slot_map=True, world_size=1,
        )
        assert plan.tile_height(rows) == height
        weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
        slot_of = torch.arange(num_experts, dtype=torch.int32, device="cuda")
        strips = torch.zeros(
            (plan.num_strips, rows * topk, plan.strip_cols), dtype=torch.bfloat16, device="cuda"
        )
        from spark_ds41.expert_slots.cache import _scatter_valid_routes_bf16

        for wave in waves:
            plan.run_stripped_scatter(
                tokens, wave, route_weights, weights, strips, _scatter_valid_routes_bf16,
                expert_to_slot=slot_of,
            )
        whole = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
        assert plan.can_run_l2_ticket_direct(rows)
        plan.run_l2_ticket_direct(
            tokens, ids, route_weights, weights, whole, shared=shared, expert_to_slot=slot_of
        )
        return strips, whole

    # A start of one row lies before that of the 32-row tiles, and there are no tall ones.
    for got, want in zip(outputs(2048, 96), outputs(1, 64)):
        assert want.any()
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize(
    "intermediate, world_size, rows, height",
    [(768, 3, 205, 32), (768, 3, 511, 64), (768, 3, 512, 96), (576, 4, 255, 32), (576, 4, 409, 64), (576, 4, 511, 64), (576, 4, 768, 96)],
)
def test_split_steps_give_the_same_bits_in_bands(
    intermediate: int, world_size: int, rows: int, height: int
):
    """A step whose output is split over three or four Sparks, from the first such row count:
    the kernel that projects down and sums at once, band by band, against whole rows. With the
    64 experts here the 64-row tiles start at 256 rows; with all 384 they start above the split."""
    _require_sm120()
    num_experts, topk, hidden = 64, 6, 5120
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 91)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 92)
    gen = torch.Generator("cuda").manual_seed(93)
    x = (torch.randn((rows, hidden), generator=gen, device="cuda") * 0.5).bfloat16()
    shared = torch.randn((rows, hidden), generator=gen, device="cuda").bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 94, torch.int64)
    tokens = cast_mxfp8(x)
    plan = _bound_plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT,
        out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,), world_size=world_size,
    )
    assert plan.tile_height(rows) == height
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)

    want = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    combine = plan.run(
        tokens, ids, route_weights, weights, None, None, shared,
        defer_out=torch.empty_like(want),
    )
    combine(0, rows, want)

    bands, local = plan._default_bands, -(-rows // world_size)
    run_band = plan.run_banded(tokens, ids, route_weights, weights, bands=bands, shared=shared)
    blocks = torch.empty(
        (bands, world_size, local, hidden // bands), dtype=torch.bfloat16, device="cuda"
    )
    for band in range(bands):
        run_band._sp_banded_direct(
            band, blocks[band], blocks[band, 0], 0, world_size, local, 0
        )
    got = blocks.permute(1, 2, 0, 3).reshape(-1, hidden)[:rows]
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def _four_spark_step(rows: int):
    """A plan of one of four Sparks with 64 experts, and one step's inputs for it: two
    rows are routed nowhere and one keeps half of its experts."""
    num_experts, topk, hidden, intermediate = 64, 6, 5120, 576
    w13_packed, w13_sf = _experts(num_experts, 2 * intermediate, hidden, 101)
    w2_packed, w2_sf = _experts(num_experts, hidden, intermediate, 102)
    gen = torch.Generator("cuda").manual_seed(103)
    x = (torch.randn((rows, hidden), generator=gen, device="cuda") * 0.5).bfloat16()
    shared = torch.randn((rows, hidden), generator=gen, device="cuda").bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 104, torch.int64)
    ids[7] = ids[rows - 1] = -1
    ids[9, 3:] = -1
    route_weights[ids < 0] = 0
    plan = _bound_plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT,
        out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,), world_size=4,
    )
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    return plan, (cast_mxfp8(x), ids, route_weights, weights), shared


def _count_strips(plan, monkeypatch) -> list[int]:
    calls = []
    stripped = plan._run_stripped

    def run(*args, **kwargs):
        calls.append(kwargs.get("prompt_tall", False))
        return stripped(*args, **kwargs)

    monkeypatch.setattr(plan, "_run_stripped", run)
    return calls


@pytest.mark.parametrize("with_shared", [True, False])
@pytest.mark.parametrize("rows, tall", [(257, False), (258, True), (384, True), (409, True), (410, False)])
def test_prompt_alone_gives_the_same_bits_in_strips(rows, tall, with_shared, monkeypatch):
    """Four Sparks: a prompt alone takes 96-row tiles in strips at 258 to 409 rows, a step
    with an answering request keeps the kernels it had, and both give the same bits."""
    _require_sm120()
    plan, step, shared = _four_spark_step(rows)
    shared = shared if with_shared else None
    strips = _count_strips(plan, monkeypatch)
    scratch = torch.empty(
        workspace_bytes(plan.workspace_specs(rows)) + 4096, dtype=torch.uint8, device="cuda"
    )
    got = {}
    for prompt_only in (False, True):
        scratch.fill_(0xA5)
        out = torch.empty((rows, plan.hidden), dtype=torch.bfloat16, device="cuda")
        plan.run(*step, out, scratch[:-4096], shared, prompt_only=prompt_only)
        assert (scratch[-4096:] == 0xA5).all()
        got[prompt_only] = out.view(torch.int16)
        assert strips == ([True] if prompt_only and tall else [])
    assert got[False].any()
    assert torch.equal(got[True], got[False])


def test_only_four_sparks_take_strips_for_a_prompt_alone():
    def rows(**kwargs):
        plan = MoeExpertsV41Plan(384, 6, 5120, swiglu_limit=LIMIT, late_rows=16, **kwargs)
        return plan, plan.prompt_tall_rows

    plan, taken = rows(intermediate=576, world_size=4)
    assert (taken.start, taken.stop) == (258, 410)
    assert not rows(intermediate=768, world_size=3)[1]
    assert not rows(intermediate=1152, world_size=2)[1]
    sizes = [workspace_bytes(plan.workspace_specs(n)) for n in (257, 258, 384, 409, 512, 768, 2048)]
    assert sizes == sorted(sizes)
    for n in (258, 409):
        assert workspace_bytes(plan._prompt_tall_specs(n, torch.int64)) <= workspace_bytes(
            plan.workspace_specs(n)
        )


@pytest.mark.parametrize(
    "rows, rank, two_steps, with_shared",
    [(258, 0, True, True), (409, 0, True, True), (409, 3, True, True), (300, 3, True, False), (258, 1, False, True)],
)
def test_prompt_strips_fill_the_send_slot(rows, rank, two_steps, with_shared, monkeypatch):
    """The strips write what the served kernels write into the network's send slot and
    leave the same counters and control words, over two operations. A send in two steps
    rings for each rank's block as its strip ends, this rank's own last; one in a single
    step rings after the last strip."""
    _require_sm120()
    pytest.importorskip("sparknet.oneshot._device")
    from types import SimpleNamespace

    from spark_ds41.tilelang.roce_direct import two_step_handle

    plan, step, shared = _four_spark_step(rows)
    shared = shared if with_shared else None
    strips = _count_strips(plan, monkeypatch)
    world, slots, slot_bytes = 4, 2, 4 << 20
    ctrl_off = slots * slot_bytes
    region = torch.empty(ctrl_off + 4096, dtype=torch.uint8, device="cuda")
    control = region[ctrl_off:].view(torch.int32)
    counters = torch.empty(32, dtype=torch.int32, device="cuda")
    handle = SimpleNamespace(
        counters=counters, region_base=region.data_ptr(), send_off=0, recv_off=0, flag_off=0,
        ctrl_off=ctrl_off, slot_bytes=slot_bytes, stage_idx=1, tail_idx=2, rung_idx=3,
        arrival_idx=4, poller_idx=5, slice_idx=10, rank=rank, world=world, ring4=True,
        lanes=2, neighbor_lanes=2, slots=slots, flag_stride=128, single_lane_max_bytes=0,
        peers_per_port=1,
    )
    if two_steps:
        handle = two_step_handle(handle, plan.hidden)
        assert handle.sliced

    rung = []
    combine = plan.tall_dispatch[torch.int64].combine

    def watched(*args, **kwargs):
        combine(*args, **kwargs)
        words = control.tolist()
        rung.append((words[0], [p for p in range(world) if words[16 + p] == words[0] != 0]))

    monkeypatch.setattr(plan.tall_dispatch[torch.int64], "combine", watched)
    out = torch.empty((rows, plan.hidden), dtype=torch.bfloat16, device="cuda")
    got = {}
    for prompt_only in (False, True):
        region.fill_(0)
        counters.fill_(0)
        states = []
        for done in (0, 1):
            counters[0] = done
            plan.run(*step, out, None, shared, direct_roce=handle, prompt_only=prompt_only)
            states.append((region.clone(), counters.clone()))
        got[prompt_only] = states
    assert strips == [True, True]
    for (want_region, want_counters), (got_region, got_counters) in zip(got[False], got[True]):
        assert want_region[:ctrl_off].any()
        assert torch.equal(got_region, want_region)
        assert torch.equal(got_counters, want_counters)

    assert len(rung) == 2 * plan.num_strips
    if two_steps:
        peers = [(rank + 1 + i) % world for i in range(world - 1)]
        first = [sorted(blocks) for _, blocks in rung[:4]]
        assert first == [sorted(peers[: i + 1]) for i in range(3)] + [sorted(peers)]
    else:
        assert [word != 0 for word, _ in rung[:4]] == [False, False, False, True]
