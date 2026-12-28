# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 TileLang routed experts against an FP32 torch reference."""

import math

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from spark_ds41.tilelang import quant_common  # noqa: E402
from tests.kernels.deepseek_v41_contracts import (  # noqa: E402
    NAN,
    assert_other_rows_equal,
    assert_rows_nan,
)
from spark_ds41.tilelang import prepare  # noqa: E402
from spark_ds41.tilelang.gemm import (  # noqa: E402
    expand_scale_codes,
    pack_scale_codes,
    pack_scale_words,
)
from spark_ds41.tilelang.linear import (  # noqa: E402
    _calls,
    cast_mxfp8,
)
from spark_ds41.tilelang.moe import (  # noqa: E402
    MoeDispatchV41Plan,
    MoeExpertsV41Plan,
    carve,
    grouped_fp8_fp4_gemm,
    layout_tiles,
    moe_swiglu_cast,
    tile_codes,
    tile_expert_weights,
    workspace_bytes,
)
from spark_ds41.tilelang.scale_codes import (  # noqa: E402
    narrow_code_offsets,
    overlay_byte_codes,
    pack_expert_scale_codes,
    tile_byte_codes,
)

DEVICE = "cuda"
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
LIMIT = 10.0


def _plan(*args, **kwargs):
    """A plan with its kernels declared: outside a runner, prepared and bound now."""
    plan = MoeExpertsV41Plan(*args, **kwargs)
    plan.declare_kernels()
    return plan


def _gen(seed):
    return torch.Generator(device=DEVICE).manual_seed(seed)


def _experts(num_experts, n, k, seed):
    """Packed E2M1 ``[E, N, K / 2]``, UE8M0 ``[E, N, K / 32]`` and their FP32 values."""
    gen = _gen(seed)
    codes = torch.randint(0, 16, (num_experts, n, k), generator=gen, device=DEVICE)
    exps = torch.randint(
        118, 122, (num_experts, n, k // 32), generator=gen, device=DEVICE
    )
    # 118..121 spans at most 4 values, so every expert would be 2-bit and the
    # GEMM's 4-bit branch would not run. Expert 1's first row is pinned at both
    # ends so its span is 6 values whatever the other draws are.
    exps[1, 0, 0] = 118
    exps[1, 0, 1] = 118 + 5
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    lut = torch.tensor(E2M1, device=DEVICE)
    values = lut[codes] * torch.exp2(exps.float() - 127).repeat_interleave(32, -1)
    return packed.contiguous(), exps.to(torch.uint8).contiguous(), values


def _routes(rows, num_experts, topk, seed, dtype):
    gen = _gen(seed)
    ids = torch.stack(
        [
            torch.randperm(num_experts, generator=gen, device=DEVICE)[:topk]
            for _ in range(rows)
        ]
    ).to(dtype)
    weights = torch.rand((rows, topk), generator=gen, device=DEVICE) + 0.1
    return ids.contiguous(), weights.float().contiguous()


def _mxfp8_values(x):
    """The MXFP8 per-token cast (a UE8M0 scale per 32 values), dequantized."""
    xq, sf = quant_common.per_token_cast(
        x, "e4m3", 32, round_sf=True, use_packed_ue8m0=True
    )
    # Rows of packed exponents are padded to whole words.
    exps = sf.contiguous().view(torch.uint8)[:, : x.shape[1] // 32]
    return xq.float() * torch.exp2(exps.float() - 127).repeat_interleave(32, -1)


def _reference(x, ids, weights, w13, w2, intermediate):
    """FP32 experts over the kernels' MXFP8 tokens; the down input stays unquantized."""
    xd = _mxfp8_values(x)
    out = torch.zeros(x.shape, dtype=torch.float32, device=DEVICE)
    for slot in range(ids.shape[1]):
        e = ids[:, slot].long()
        h = torch.einsum("tk,tnk->tn", xd, w13[e]).bfloat16().float()
        gate = h[:, :intermediate].clamp(max=LIMIT)
        up = h[:, intermediate:].clamp(-LIMIT, LIMIT)
        act = torch.nn.functional.silu(gate) * up * weights[:, slot : slot + 1]
        out += torch.einsum("tn,tkn->tk", act, w2[e])
    return out


# Down projection K blocks of 128, 192 (TP4's 576-wide rows) and 64.
@pytest.mark.parametrize("hidden, intermediate", [(512, 256), (384, 576), (384, 320)])
@pytest.mark.parametrize("rows", [1, 12, 300])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_moe_experts(rows, idx_dtype, hidden, intermediate, num_experts=32, topk=6):
    w13_packed, w13_sf, w13 = _experts(num_experts, 2 * intermediate, hidden, 1)
    w2_packed, w2_sf, w2 = _experts(num_experts, hidden, intermediate, 2)
    plan = _plan(num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT)
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 4, idx_dtype)
    out = torch.empty_like(x)
    workspace = torch.empty(
        workspace_bytes(plan.workspace_specs(rows, idx_dtype)),
        dtype=torch.uint8,
        device=DEVICE,
    )
    plan.run(cast_mxfp8(x), ids, route_weights, weights, out, workspace)
    ref = _reference(x, ids, route_weights, w13, w2, intermediate)
    scale = ref.abs().max().item()
    torch.testing.assert_close(out.float(), ref, rtol=3e-2, atol=3e-2 * scale)

    # A token's output does not depend on the rest of the batch.
    for r in {0, rows - 1}:
        solo = torch.empty_like(x[r : r + 1])
        plan.run(
            cast_mxfp8(x[r : r + 1]),
            ids[r : r + 1],
            route_weights[r : r + 1],
            weights,
            solo,
        )
        assert torch.equal(solo[0], out[r]), f"row {r} changed with batch composition"


@pytest.mark.parametrize("rows", [1, 12, 300])
def test_moe_experts_fp32_output(
    rows, hidden=384, intermediate=576, num_experts=32, topk=6
):
    """An FP32 combine keeps the slot-order FP32 sum the BF16 combine rounds: the
    same sum, unrounded, and as independent of the batch."""
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 1)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 2)
    plans = {
        dtype: _plan(
            num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT, out_dtype=dtype
        )
        for dtype in (torch.bfloat16, torch.float32)
    }
    weights = plans[torch.bfloat16].prepare_weights(
        w13_packed, w13_sf, w2_packed, w2_sf
    )
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 4, torch.int32)
    outs = {}
    for dtype, plan in plans.items():
        assert plan.out_dtype == dtype
        outs[dtype] = torch.empty((rows, hidden), dtype=dtype, device=DEVICE)
        plan.run(cast_mxfp8(x), ids, route_weights, weights, outs[dtype])
    assert torch.equal(outs[torch.float32].bfloat16(), outs[torch.bfloat16])
    assert not torch.equal(outs[torch.float32], outs[torch.bfloat16].float())
    for r in {0, rows - 1}:
        solo = torch.empty((1, hidden), dtype=torch.float32, device=DEVICE)
        plans[torch.float32].run(
            cast_mxfp8(x[r : r + 1]),
            ids[r : r + 1],
            route_weights[r : r + 1],
            weights,
            solo,
        )
        assert torch.equal(solo[0], outs[torch.float32][r])


@pytest.mark.parametrize("rows", [1, 12, 300])
def test_moe_experts_fold_shared(
    rows, hidden=384, intermediate=576, num_experts=32, topk=6
):
    """The FP32 plan's combine with the shared expert's output folded in (BF16 out)
    gives the runner's bits: the FP32 partial plus the shared output in FP32, rounded
    once, as the all-reduce path and the reduce-scatter buffer compute it. A row's
    result does not depend on which of them a step takes."""
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 1)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 2)
    plan = _plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT,
        out_dtype=torch.float32,
    )  # fmt: skip
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    shared = (torch.randn((rows, hidden), generator=_gen(5), device=DEVICE)).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 4, torch.int32)
    tokens = cast_mxfp8(x)
    wide = torch.empty((rows, hidden), dtype=torch.float32, device=DEVICE)
    plan.run(tokens, ids, route_weights, weights, wide)
    folded = torch.empty((rows, hidden), dtype=torch.bfloat16, device=DEVICE)
    plan.run(tokens, ids, route_weights, weights, folded, shared=shared)
    assert torch.equal(folded, (shared + wide).to(torch.bfloat16))  # all-reduce path
    buffer = torch.empty_like(folded)
    torch.add(shared, wide, out=buffer)  # reduce-scatter buffer
    assert torch.equal(folded, buffer)
    with pytest.raises(AssertionError):
        plan.run(tokens, ids, route_weights, weights, folded)  # BF16 needs the shared


@pytest.mark.parametrize("rows", [1, 12, 96])
def test_moe_experts_fold_deferred_shared(
    rows, hidden=384, intermediate=576, num_experts=32, topk=6
):
    """A callable shared addend, as the runner passes for a shared expert on the aux
    stream: the plan calls it once, just before its combine, and the folded output
    has the bits of the shared rows passed directly."""
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 1)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 2)
    plan = _plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT,
        out_dtype=torch.float32,
    )  # fmt: skip
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    source = torch.randn((rows, hidden), generator=_gen(5), device=DEVICE)
    ids, route_weights = _routes(rows, num_experts, topk, 4, torch.int32)
    tokens = cast_mxfp8(x)
    direct = torch.empty((rows, hidden), dtype=torch.bfloat16, device=DEVICE)
    plan.run(tokens, ids, route_weights, weights, direct, shared=source.bfloat16())

    side, ready = torch.cuda.Stream(), torch.cuda.Event()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        shared = source.bfloat16()
        ready.record(side)
    calls = []

    def resolve():
        calls.append(1)
        ready.wait(torch.cuda.current_stream())
        return shared

    deferred = torch.empty_like(direct)
    plan.run(tokens, ids, route_weights, weights, deferred, shared=resolve)
    assert calls == [1]
    assert torch.equal(deferred, direct)


@pytest.mark.parametrize("rows", [1, 12, 300])
@pytest.mark.parametrize(
    "plan_dtype, out_dtype, fold",
    [
        (torch.bfloat16, torch.bfloat16, False),
        (torch.float32, torch.float32, False),
        (torch.float32, torch.bfloat16, True),  # the shared expert folded in
    ],
)
def test_moe_experts_deferred_combine_has_the_combine_bits(
    rows, plan_dtype, out_dtype, fold, hidden=384, intermediate=576, num_experts=32
):
    """Without an output the plan launches everything but the combine and returns
    it: the rows combined piece by piece, each piece a launch into its own buffer
    (the SP exchange's slots), carry the bits of the one combine into the whole
    output. A callable shared addend is called once, by ``run``."""
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 1)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 2)
    topk = 6
    plan = _plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT,
        out_dtype=plan_dtype,
    )  # fmt: skip
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    shared = torch.randn((rows, hidden), generator=_gen(5), device=DEVICE).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 4, torch.int32)
    whole = torch.empty((rows, hidden), dtype=out_dtype, device=DEVICE)
    tokens = cast_mxfp8(x)
    plan.run(
        tokens, ids, route_weights, weights, whole, shared=shared if fold else None
    )
    calls = []

    def resolve():
        calls.append(1)
        return shared

    combine = plan.run(
        tokens, ids, route_weights, weights, None, shared=resolve if fold else None
    )
    assert calls == ([1] if fold else [])
    cuts = sorted({0, rows // 3, rows // 2 + 1, rows - 1, rows})
    pieces = []
    for start, stop in zip(cuts, cuts[1:]):
        piece = torch.full(
            (stop - start, hidden), float("nan"), dtype=out_dtype, device=DEVICE
        )
        combine(start, stop, piece)
        pieces.append(piece)
    assert torch.equal(torch.cat(pieces), whole)
    assert calls == ([1] if fold else [])


def _case(rows, hidden=384, intermediate=576, num_experts=32, topk=6):
    w13_packed, w13_sf, w13 = _experts(num_experts, 2 * intermediate, hidden, 1)
    w2_packed, w2_sf, w2 = _experts(num_experts, hidden, intermediate, 2)
    plan = _plan(num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT)
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 4, torch.int32)

    def run(tokens):
        out = torch.empty_like(tokens)
        plan.run(cast_mxfp8(tokens), ids, route_weights, weights, out)
        return out

    return run, x, ids, route_weights, w13, w2, intermediate


@pytest.mark.parametrize("rows", [12, 300])
def test_moe_experts_nan_token_stays_in_its_row(rows):
    """A NaN in one token's input changes no other token's bits, though the expert
    tiles mix tokens."""
    run, x, *_ = _case(rows)
    clean = run(x)
    x[5, 17] = NAN
    assert_other_rows_equal(run(x), clean, [5])


def test_moe_experts_nan_token_is_nan(rows=12):
    """A NaN in a token's input reaches every output of that token, as in DeepSeek's
    ``Expert.forward``."""
    run, x, *_ = _case(rows)
    x[5, 17] = NAN
    assert_rows_nan(run(x), [5])


def _arithmetic(x, ids, weights, w13, w2, intermediate, defect=None):
    """The plan's arithmetic in torch, optionally with one injected defect.

    MXFP8 tokens; the gate/up output rounded to BF16; the clamped SwiGLU times the
    route weight in FP32, rounded to BF16 as in DeepSeek's ``Expert.forward`` and
    cast to MXFP8; the down output rounded to BF16; the routes summed in slot order
    in FP32 and rounded once.
    """
    xd = _mxfp8_values(x)
    if defect == "skipped K tile":  # gate/up never loads its first 128 columns
        xd[:, :128] = 0
    lowest = weights.argmin(1)
    out = torch.zeros(x.shape, dtype=torch.float32, device=DEVICE)
    for slot in range(ids.shape[1]):
        e = ids[:, slot].long()
        if defect == "wrong expert" and slot == 0:
            e = (e + 1) % w13.shape[0]
        h = torch.einsum("tk,tnk->tn", xd, w13[e]).bfloat16().float()
        gate = h[:, :intermediate].clamp(max=LIMIT)
        up = h[:, intermediate:].clamp(-LIMIT, LIMIT)
        w = weights[:, slot : slot + 1]
        if defect == "unweighted":
            w = torch.ones_like(w)
        act = _mxfp8_values((gate / (1 + torch.exp(-gate)) * up * w).bfloat16())
        y = torch.einsum("tn,tkn->tk", act, w2[e]).bfloat16().float()
        if defect == "dropped route":  # each token's lowest-weight route
            y = torch.where((lowest == slot)[:, None], 0.0, y)
        out = out + y
        if defect == "BF16 combine":
            out = out.bfloat16().float()
    return out.bfloat16()


DEFECTS = (
    "dropped route",
    "wrong expert",
    "unweighted",
    "skipped K tile",
    "BF16 combine",
)


def _error(a, b):
    """Mean absolute difference relative to the mean magnitude, in FP64."""
    a, b = a.double(), b.double()
    return ((a - b).abs().mean() / b.abs().mean()).item()


@pytest.mark.parametrize("rows", [12, 300])
def test_moe_reference_separates_defects(rows):
    """Calibration of the MoE check (arXiv 2608.12700, section 3.3): a reference must
    put the kernel well inside every defect it is meant to catch. The kernel must
    be at least four times closer to the reference that follows its arithmetic than
    each injected defect. ``test_moe_experts``'s FP32 reference leaves the down
    input unquantized, so the kernel already differs from it by MXFP8 rounding,
    more than a BF16 combine adds; the error table shows both."""
    run, x, ids, route_weights, w13, w2, intermediate = _case(rows)
    out = run(x)
    exact = _arithmetic(x, ids, route_weights, w13, w2, intermediate)
    loose = _reference(x, ids, route_weights, w13, w2, intermediate)
    kernel = _error(out, exact)
    defects = {
        d: _error(_arithmetic(x, ids, route_weights, w13, w2, intermediate, d), exact)
        for d in DEFECTS
    }
    table = "; ".join(
        [f"kernel {kernel:.2e} (unquantized-down reference {_error(out, loose):.2e})"]
        + [f"{d} {e:.2e}" for d, e in defects.items()]
    )
    print(f"rows={rows}: {table}")
    for d, e in defects.items():
        assert 4 * kernel < e, f"{d} is within 4x of the kernel: {table}"


def _reference_swiglu(intermediate, num_experts, block_M):
    """DeepSeek's ``Expert.forward`` clamped SwiGLU, weighted in FP32 and rounded to
    BF16 before ``per_token_cast`` (byte-identical to ``act_quant``), over the live
    tiles ``:num_tiles * block_M``."""
    del num_experts

    def run(h, out, out_sf, num_tiles, weights, _scale=1.0, _limit=None):
        n = int(num_tiles.item()) * block_M
        if n <= 0:
            return
        hf = h[:n].float()
        gate = hf[:, :intermediate].clamp(max=LIMIT)
        up = hf[:, intermediate:].clamp(-LIMIT, LIMIT)
        act = (gate / (1.0 + torch.exp(-gate)) * up * weights[:n, None]).bfloat16()
        xq, sf = quant_common.per_token_cast(
            act, "e4m3", 32, round_sf=True, use_packed_ue8m0=True
        )
        out[:n].copy_(xq)
        cols = intermediate // 32
        out_sf[:n, :cols].copy_(sf.contiguous().view(torch.uint8)[:, :cols])

    return run


def _swiglu_case(rows, intermediate, num_experts, topk, block_M=32):
    """A real dispatch layout of ``rows`` tokens and a gate/up output over it whose
    values reach the clamp, the certificate's fallback (gates below -16) and the
    smallest scales."""
    dispatch = MoeDispatchV41Plan(
        num_experts, topk, block_M, 512, torch.int32, torch.bfloat16
    )
    prepare.declare(lambda: _calls(dispatch.kernels()), bind=dispatch.bind)
    ids, weights = _routes(rows, num_experts, topk, 11, torch.int32)
    specs = dispatch.workspace_specs(rows)
    layout = dispatch.dispatch(
        ids,
        weights,
        carve(
            torch.empty(workspace_bytes(specs), dtype=torch.uint8, device=DEVICE), specs
        ),
    )
    layout_rows = layout["order"].shape[0]
    gen = _gen(12)
    h = torch.randn((layout_rows, 2 * intermediate), generator=gen, device=DEVICE) * 6
    h[::7, : intermediate // 4] = -20.0  # gates below the fast exp's domain
    h[3::11, 64:96] *= 1e-30  # blocks at the smallest scales
    return layout, h.bfloat16().contiguous()


def _live_layout_mask(layout, block_M: int) -> torch.Tensor:
    """Boolean mask of live layout rows without reading unused tail tiles."""
    order = layout["order"]
    used = int(layout["num_tiles"].item()) * block_M
    mask = torch.zeros(order.shape[0], dtype=torch.bool, device=order.device)
    mask[:used] = order[:used] >= 0
    return mask


def _swiglu_outputs(layout_rows, intermediate):
    out = torch.zeros(
        (layout_rows, intermediate), dtype=torch.float8_e4m3fn, device=DEVICE
    )
    sf = torch.zeros(
        (layout_rows, (intermediate // 32 + 3) // 4 * 4),
        dtype=torch.uint8,
        device=DEVICE,
    )
    return out, sf


@pytest.mark.parametrize("intermediate", [576, 768, 256])
@pytest.mark.parametrize("rows", [1, 6, 16, 96, 700])
def test_moe_swiglu_cast_equals_the_reference(
    rows, intermediate, num_experts=384, topk=6
):
    """Every live row's E4M3 bytes and UE8M0 scales equal the reference's (TP4's 576 and
    TP3's 768 columns a rank, decode and prefill sizes), and a NaN gate value reaches
    its row's output in both."""
    layout, h = _swiglu_case(rows, intermediate, num_experts, topk)
    live = _live_layout_mask(layout, 32)
    ours, theirs = (
        moe_swiglu_cast(intermediate, 32, LIMIT),
        _reference_swiglu(intermediate, num_experts, 32),
    )
    for case in ("finite", "nan"):
        if case == "nan":
            first = int(torch.nonzero(live)[0])
            h[first, 5] = NAN
        a, a_sf = _swiglu_outputs(h.shape[0], intermediate)
        b, b_sf = _swiglu_outputs(h.shape[0], intermediate)
        ours(
            h, a, a_sf, layout["order"], layout["layout_weights"], layout["tile_expert"]
        )
        theirs(h, b, b_sf, layout["num_tiles"], layout["layout_weights"], 1.0, None)
        cols = intermediate // 32
        assert torch.equal(a[live].view(torch.uint8), b[live].view(torch.uint8)), case
        assert torch.equal(a_sf[live, :cols], b_sf[live, :cols]), case
        if case == "nan":
            assert a[first].float().isnan().any()


def test_tile_height_follows_routes_per_expert():
    """A call steps from 16-row decode tiles to 32-row fused mid tiles at 86
    rows, and to 96-row compact-output tall tiles at TALL_PREFILL_ROWS (512)
    rows; decode steps and bounded drafters keep 16-row decode tiles, and the
    512+ compact workspace stays large enough for 511-row calls."""
    assert layout_tiles(0, 6, 16, 384) == 0
    assert layout_tiles(1, 6, 16, 384) == 6
    assert layout_tiles(96, 6, 16, 384) == 384 + (96 * 6 - 384) // 16

    plan = MoeExpertsV41Plan(384, 6, 5120, 768, swiglu_limit=LIMIT)
    assert plan.tile_height(16) == plan.tile_height(85) == 16
    assert plan.tile_height(86) == plan.tile_height(511) == 32
    assert (
        plan.tile_height(512)
        == plan.tile_height(2000)
        == plan.tile_height(8191)
        == plan.tile_height(8192)
        == plan.tile_height(24576)
        == 96
    )

    drafter = MoeExpertsV41Plan(128, 3, 5120, 768, swiglu_limit=LIMIT)
    assert drafter.tile_height(96) == drafter.tile_height(170) == 16
    assert drafter.tile_height(171) == drafter.tile_height(511) == 32
    assert drafter.tile_height(512) == drafter.tile_height(8192) == 96

    slot_plan = MoeExpertsV41Plan(
        384, 6, 5120, 768, num_slots=256, narrow_codes=False, slot_map=True
    )
    assert slot_plan.tile_height(2047) == 32
    assert slot_plan.tile_height(2048) == 64
    assert not slot_plan.tall_dispatch

    # One and two Sparks: 32-row tiles from 256 and 512 rows, 64-row ones from 1,024, and
    # the one-bit kernels only below them.
    for inter, mid in ((2304, 256), (1152, 512)):
        served = MoeExpertsV41Plan(384, 6, 5120, inter, swiglu_limit=LIMIT, num_slots=384, narrow_codes=True, slot_map=True)
        assert served.tile_height(6) == served.tile_height(mid - 1) == 16
        assert served.tile_height(mid) == served.tile_height(1023) == 32
        assert served.tile_height(1024) == served.tile_height(32768) == 64
        assert served.decode_1bit_max_rows == mid - 1
        assert not served.tall_dispatch

    calls = plan.kernels()
    assert "swiglu" in calls
    assert calls["swiglu"][2].get("slab_interleaved") is True
    assert calls["gate_up"][2].get("fuse_swiglu") is not True
    assert calls["late_gate_up"][2]["fuse_swiglu"] is True
    assert "mid_swiglu" not in calls
    assert calls["mid_gate_up"][0].__name__ == "moe_ws_gate_up_fused_96"
    assert calls["mid_gate_up"][2]["block_M"] == 32
    assert calls["mid_gate_up"][2]["block_N"] == 384
    assert "prefill_swiglu" not in calls
    assert "prefill_gate_up" not in calls
    assert "prefill_down" not in calls
    assert calls["tall_gate_up"][0].__name__ == "moe_ws_gate_up_fused_96"
    assert calls["tall_gate_up"][2]["block_M"] == 96
    assert calls["tall_gate_up"][2]["block_N"] == 384
    assert calls["tall_gate_up"][2]["num_stages"] == 2
    assert calls["tall_down"][2]["route_output"] is True
    assert calls["tall_down"][2]["threads"] == 256
    assert calls["tall_down"][2]["num_stages"] == 2

    prev_tall_rows = layout_tiles(511, 6, 32, 384) * 32
    prev_mid_equiv = math.ceil(prev_tall_rows * 5120 / plan.strip_cols)
    for rows, height in (
        (12, 16),
        (16, 16),
        (85, 16),
        (86, 32),
        (511, 32),
        (512, 96),
        (1535, 96),
        (1536, 96),
        (2000, 96),
        (4095, 96),
        (4096, 96),
        (8191, 96),
        (8192, 96),
        (16384, 96),
    ):
        specs = plan.workspace_specs(rows, torch.int32)
        layout_rows = specs[-3][0][0]  # the MXFP8 down-input buffer (hq)
        routes = rows * 6
        active = min(routes, 384)
        tiles = active + (routes - active) // height
        assert layout_rows == tiles * height, (rows, layout_rows)
        if rows >= 512:
            want_bf16_rows = max(routes, prev_tall_rows, prev_mid_equiv)
            want_bf16_cols = plan.strip_cols
        else:
            want_bf16_rows = layout_rows
            want_bf16_cols = 5120
        assert specs[-1][0][1] == want_bf16_cols
        assert specs[-1][1] == torch.bfloat16
        assert specs[-1][0][0] >= want_bf16_rows
        assert (((layout_rows, 2 * 768), torch.bfloat16) not in specs)
    assert workspace_bytes(
        plan.workspace_specs(512, torch.int32)
    ) >= workspace_bytes(plan.workspace_specs(511, torch.int32))
    assert plan.workspace_specs(16384, torch.int32)[-1] == (
        (16384 * 6, plan.strip_cols),
        torch.bfloat16,
    )


@pytest.mark.parametrize("hidden, intermediate", [(512, 256), (384, 576), (384, 768)])
@pytest.mark.parametrize("rows", [12, 85, 86, 127, 128, 1000])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_prefill_tiles_give_the_decode_tiles_bits(
    rows, idx_dtype, hidden, intermediate, num_experts=32, topk=6
):
    """A call's output has the same bits at the 16-row decode, 32-row mid and 64-row
    prefill tile heights: every row's sum over K runs in the same order whatever the
    tile height (at 32 experts, top-6: 86 rows is the first 32-row call and 128 rows
    is the first 64-row call)."""
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 5)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 6)
    x = (torch.randn((rows, hidden), generator=_gen(7), device=DEVICE) * 0.5).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 8, idx_dtype)
    tokens = cast_mxfp8(x)
    outs = {}
    for height in (16, 32, 64):
        plan = _plan(
            num_experts,
            topk,
            hidden,
            intermediate,
            swiglu_limit=LIMIT,
            decode_block_M=height,
            block_M=height,
            prefill_block_M=height,
        )
        weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
        outs[height] = torch.empty_like(x)
        plan.run(tokens, ids, route_weights, weights, outs[height])
    tiered = _plan(num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT)
    want_height = 96 if rows >= 512 else (64 if rows >= 128 else (32 if rows >= 86 else 16))
    assert tiered.tile_height(rows) == want_height
    tiered_out = torch.empty_like(x)
    tiered.run(
        tokens,
        ids,
        route_weights,
        tiered.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf),
        tiered_out,
    )
    assert torch.equal(outs[16].view(torch.int16), outs[32].view(torch.int16))
    assert torch.equal(outs[64].view(torch.int16), outs[32].view(torch.int16))
    assert torch.equal(tiered_out.view(torch.int16), outs[32].view(torch.int16))


@pytest.mark.parametrize(
    "hidden, intermediate, num_experts",
    [(512, 256, 32), (384, 576, 32), (384, 768, 32), (5120, 576, 8), (5120, 768, 8)],
)
@pytest.mark.parametrize("rows", [171, 500])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_prefill_swizzle_panel_matches_unswizzled_bits(
    rows, idx_dtype, hidden, intermediate, num_experts, topk=6
):
    """Swizzling the prefill grouped-GEMM CTA grid across ``prefill_swizzle_panel=3``
    consecutive M-tiles changes only CTA scheduling order and keeps every output
    element bit-identical to ``prefill_swizzle_panel=0``."""
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 15)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 16)
    x = (
        torch.randn((rows, hidden), generator=_gen(17), device=DEVICE) * 0.5
    ).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 18, idx_dtype)
    tokens = cast_mxfp8(x)
    outs = {}
    for swizzle_panel in (0, 2, 3):
        plan = _plan(
            num_experts,
            topk,
            hidden,
            intermediate,
            swiglu_limit=LIMIT,
            prefill_swizzle_panel=swizzle_panel,
        )
        assert plan.tile_height(rows) == 64
        weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
        outs[swizzle_panel] = torch.empty_like(x)
        plan.run(tokens, ids, route_weights, weights, outs[swizzle_panel])
    assert torch.equal(outs[2].view(torch.int16), outs[0].view(torch.int16))
    assert torch.equal(outs[3].view(torch.int16), outs[0].view(torch.int16))


@pytest.mark.parametrize("block_M, rows", [(16, 96), (64, 2048), (64, 4096)])
@pytest.mark.parametrize("intermediate", [576, 768])
def test_moe_swiglu_cast_prefill_tiles_equal_the_reference(
    block_M, rows, intermediate, num_experts=384, topk=6
):
    """At the 16-row decode and 64-row prefill tile heights the fused SwiGLU's bytes
    and scales still equal the reference's over the same layout."""
    layout, h = _swiglu_case(rows, intermediate, num_experts, topk, block_M=block_M)
    live = _live_layout_mask(layout, block_M)
    ours = moe_swiglu_cast(intermediate, block_M, LIMIT)
    theirs = _reference_swiglu(intermediate, num_experts, block_M)
    a, a_sf = _swiglu_outputs(h.shape[0], intermediate)
    b, b_sf = _swiglu_outputs(h.shape[0], intermediate)
    ours(
        h, a, a_sf, layout["order"], layout["layout_weights"], layout["tile_expert"]
    )
    theirs(h, b, b_sf, layout["num_tiles"], layout["layout_weights"], 1.0, None)
    cols = intermediate // 32
    assert torch.equal(a[live].view(torch.uint8), b[live].view(torch.uint8))
    assert torch.equal(a_sf[live, :cols], b_sf[live, :cols])


@pytest.mark.parametrize("k", [5120, 576, 768, 256])
def test_scale_codes_are_the_words_exactly(k):
    """A row base and 4-bit deltas give back every scale word byte for byte (padding
    bytes aside), at the experts' K widths; a row spanning 17 exponents is refused."""
    gen = _gen(21)
    base = torch.randint(100, 130, (8, 64, 1), generator=gen, device=DEVICE)
    deltas = torch.randint(0, 16, (8, 64, k // 32), generator=gen, device=DEVICE)
    exps = (base + deltas).to(torch.uint8)
    codes, row_base = pack_scale_codes(exps)
    words = pack_scale_words(exps)
    got = expand_scale_codes(codes, row_base)
    n = k // 32
    assert torch.equal(
        got.view(torch.uint8).view(8, 64, -1)[..., :n],
        words.view(torch.uint8).view(8, 64, -1)[..., :n],
    )
    exps[0, 0, 0] = exps[0, 0, 1] + 16
    with pytest.raises(ValueError):
        pack_scale_codes(exps)


@pytest.mark.parametrize("n, k, gather", [(512, 512, True), (384, 576, False)])
@pytest.mark.parametrize("rows", [1, 12, 300])
def test_coded_scales_give_the_uncoded_gemm_bits(rows, n, k, gather):
    """The grouped GEMM with coded weight scales writes the uncoded GEMM's bits."""
    experts, topk, block_N = 32, 6, 128
    gen = _gen(22)
    packed = torch.randint(
        0, 256, (experts, n, k // 2), generator=gen, device=DEVICE, dtype=torch.uint8
    )
    base = torch.randint(110, 126, (experts, n, 1), generator=gen, device=DEVICE)
    exps = (
        base + torch.randint(0, 8, (experts, n, k // 32), generator=gen, device=DEVICE)
    ).to(torch.uint8)
    tiles, tails = tile_expert_weights(packed.view(torch.int8), block_N)
    codes, row_base = pack_scale_codes(exps)
    dispatch = MoeDispatchV41Plan(experts, topk, 32, k, torch.int32, torch.bfloat16)
    prepare.declare(lambda: _calls(dispatch.kernels()), bind=dispatch.bind)
    ids, weights = _routes(rows, experts, topk, 23, torch.int32)
    specs = dispatch.workspace_specs(rows)
    layout = dispatch.dispatch(
        ids,
        weights,
        carve(
            torch.empty(workspace_bytes(specs), dtype=torch.uint8, device=DEVICE), specs
        ),
    )
    order, tile_expert = layout["order"], layout["tile_expert"]
    a_rows = rows if gather else order.shape[0]
    x = (torch.randn((a_rows, k), generator=gen, device=DEVICE) * 0.5).bfloat16()
    xq, sf = quant_common.per_token_cast(
        x, "e4m3", 32, round_sf=True, use_packed_ue8m0=True
    )
    x_words = sf.contiguous().view(torch.uint32)
    extra = (tails,) if tails is not None else ()
    plain = grouped_fp8_fp4_gemm(experts, n, k, topk, gather, 32, block_N)
    coded = grouped_fp8_fp4_gemm(
        experts, n, k, topk, gather, 32, block_N, coded_scales=True
    )
    out1 = torch.zeros((order.shape[0], n), dtype=torch.bfloat16, device=DEVICE)
    out2 = torch.zeros_like(out1)
    words = pack_scale_words(exps)
    plain(xq, x_words, tiles, *extra, words, order, tile_expert, out1)
    coded(
        xq, x_words, tiles, *extra, tile_codes(codes, block_N), row_base, order,
        tile_expert, out2,
    )  # fmt: skip
    live = _live_layout_mask(layout, 32)
    assert torch.equal(out1[live].view(torch.int16), out2[live].view(torch.int16))


@pytest.mark.parametrize("n, k, gather", [(512, 512, True), (384, 576, False)])
@pytest.mark.parametrize("rows", [1, 12])
def test_narrow_and_wide_codes_give_the_uncoded_gemm_bits(rows, n, k, gather):
    """The mixed 2-bit launch writes the uncoded GEMM's bits.

    Expert 1 is wide, so the kernel takes its 4-bit expand. Every other expert
    is narrow and takes the 2-bit expand. K=576 keeps the 64-wide tail. The
    routed set includes both, and the live rows match the uncoded GEMM.
    """
    experts, topk, block_N = 32, 6, 128
    gen = _gen(41)
    packed_w = torch.randint(
        0, 256, (experts, n, k // 2), generator=gen, device=DEVICE, dtype=torch.uint8
    )
    base = torch.randint(110, 120, (experts, n, 1), generator=gen, device=DEVICE)
    exps = (
        base + torch.randint(0, 4, (experts, n, k // 32), generator=gen, device=DEVICE)
    ).to(torch.uint8)
    exps[1, 0, 0] = 110
    exps[1, 0, 1] = 116
    coded = pack_expert_scale_codes(exps)
    assert coded.narrow[1].item() == 0
    assert int(coded.narrow.sum()) == experts - 1
    tiles, tails = tile_expert_weights(packed_w.view(torch.int8), block_N)
    dispatch = MoeDispatchV41Plan(experts, topk, 32, k, torch.int32, torch.bfloat16)
    prepare.declare(lambda: _calls(dispatch.kernels()), bind=dispatch.bind)
    ids, route_weights = _routes(rows, experts, topk, 42, torch.int32)
    # Keep one wide expert and one narrow expert in the first token's route.
    # Overwriting a fixed slot can replace the only copy of the other expert.
    present = {int(expert) for expert in ids[0].tolist()}
    slot = 0
    for expert in (0, 1):
        if expert in present:
            continue
        while int(ids[0, slot]) in (0, 1):
            slot += 1
        ids[0, slot] = expert
        slot += 1
    routed = [int(expert) for expert in ids[0].tolist()]
    assert routed.count(0) == 1 and routed.count(1) == 1
    assert len(routed) == len(set(routed))
    specs = dispatch.workspace_specs(rows)
    layout = dispatch.dispatch(
        ids,
        route_weights,
        carve(
            torch.empty(workspace_bytes(specs), dtype=torch.uint8, device=DEVICE), specs
        ),
    )
    order, tile_expert = layout["order"], layout["tile_expert"]
    used = {int(expert) for expert in tile_expert.tolist() if int(expert) >= 0}
    assert {0, 1} <= used
    a_rows = rows if gather else order.shape[0]
    x = (torch.randn((a_rows, k), generator=gen, device=DEVICE) * 0.5).bfloat16()
    xq, sf = quant_common.per_token_cast(
        x, "e4m3", 32, round_sf=True, use_packed_ue8m0=True
    )
    x_words = sf.contiguous().view(torch.uint32)
    extra = (tails,) if tails is not None else ()
    plain = grouped_fp8_fp4_gemm(experts, n, k, topk, gather, 32, block_N)
    mixed = grouped_fp8_fp4_gemm(
        experts,
        n,
        k,
        topk,
        gather,
        32,
        block_N,
        coded_scales=True,
        narrow_codes=True,
    )
    out_plain = torch.zeros((order.shape[0], n), dtype=torch.bfloat16, device=DEVICE)
    out_mixed = torch.zeros_like(out_plain)
    plain(xq, x_words, tiles, *extra, pack_scale_words(exps), order, tile_expert, out_plain)
    from spark_ds41.tilelang.scale_codes import encode_scale_codes_1bit

    sfb1, exc_ptr, exc_data, base_1bit = encode_scale_codes_1bit(exps, block_N)
    if exc_data.numel() == 0:
        exc_data = torch.zeros((1,), dtype=torch.uint32, device=DEVICE)
    mixed(
        xq,
        x_words,
        tiles,
        *extra,
        sfb1,
        exc_ptr,
        exc_data,
        base_1bit,
        order,
        tile_expert,
        out_mixed,
    )
    live = _live_layout_mask(layout, 32)
    assert torch.equal(
        out_plain[live].view(torch.int16), out_mixed[live].view(torch.int16)
    )


@pytest.mark.parametrize("intermediate", [576, 768])
@pytest.mark.parametrize("stage", ["gate_up", "down"])
def test_grouped_gemm_emits_requested_prefill_swizzle(intermediate, stage):
    """Prefill/tall default to panel 4 (or WS N-block panel 12/8 for fused
    gate_up), mid caps at panel 2, decode stays unswizzled, and explicit panels
    (including 0) are honored where applicable."""
    sources = {}
    ws_n_blocks = (2 * intermediate) // 384
    for panel in (None, 0, 2, 3, 4):
        options = {} if panel is None else {"prefill_swizzle_panel": panel}
        plan = MoeExpertsV41Plan(384, 6, 5120, intermediate, **options)
        calls = plan.kernels()
        for key in ("gate_up", "down", "late_gate_up", "late_down"):
            _, _, d_kwargs = calls[key]
            assert d_kwargs.get("swizzle_panel", 0) == 0
        want_mid = 0 if panel == 0 else 2
        for key in ("mid_gate_up", "mid_down"):
            _, _, m_kwargs = calls[key]
            assert m_kwargs.get("swizzle_panel", 0) == want_mid
        prefixes = (
            ("prefill_", "tall_") if plan._prefill_tier_reachable() else ("tall_",)
        )
        for prefix in prefixes:
            factory, args, kwargs = calls[f"{prefix}{stage}"]
            source = factory(*args, **kwargs).get_kernel_source()
            if stage == "gate_up" and prefix == "tall_":
                want = 3 if ws_n_blocks == 3 else 8
            elif stage == "gate_up" and prefix == "prefill_" and ws_n_blocks == 3:
                want = 8
            else:
                want = 4 if panel is None else panel
            for p_cand in (2, 3, 4, 6, 8, 12, 24):
                assert (f"rasterization2DRow<{p_cand}>" in source) == (want == p_cand)
            if prefix == prefixes[0]:
                sources[panel] = source
    assert sources[None] == sources[4]
    if not (stage == "gate_up" and (prefixes[0] == "tall_" or ws_n_blocks == 3)):
        assert sources[0] != sources[4]


def test_grouped_fp8_fp4_gemm_defers_barrier_init_and_down_stages():
    """Empty CTAs return before barrier initialization; decode down GEMMs use
    two stages on K-tail or two-block shapes (2 CTAs/SM) and three stages when
    K spans at least three full TMA blocks without a tail."""
    plan = MoeExpertsV41Plan(384, 6, 5120, 576, swiglu_limit=LIMIT)
    calls = plan.kernels()
    assert calls["gate_up"][2]["num_stages"] == 3
    assert calls["late_gate_up"][2]["num_stages"] == 3
    assert calls["tall_gate_up"][2]["num_stages"] == 2
    assert calls["down"][2]["num_stages"] == 2
    assert calls["late_down"][2]["num_stages"] == 2
    assert calls["tall_down"][2]["num_stages"] == 2

    full_plan = MoeExpertsV41Plan(384, 6, 5120, 768, swiglu_limit=LIMIT)
    full_calls = full_plan.kernels()
    assert full_calls["down"][2]["num_stages"] == 3
    assert full_calls["late_down"][2]["num_stages"] == 3

    short_plan = MoeExpertsV41Plan(384, 6, 5120, 256, swiglu_limit=LIMIT)
    short_calls = short_plan.kernels()
    assert short_calls["down"][2]["num_stages"] == 2
    assert short_calls["late_down"][2]["num_stages"] == 2

    kernel = grouped_fp8_fp4_gemm(
        32, 384, 576, 6, False, 32, 128, num_stages=2, coded_scales=True, narrow_codes=True
    )
    src = kernel.get_kernel_source()
    early_return = src.rindex("if (expert < 0)")
    rows_write = src.index("((int*)rows_shared)[")
    barrier_init = src.index("loaded[0].init(")
    fence_init = src.index("tl::fence_barrier_init()")
    a_row_read = src.index("= ((int*)rows_shared)[")
    assert "__syncthreads()" not in src[:early_return]
    assert early_return < rows_write < barrier_init < fence_init < a_row_read
    # Writing rows_shared and initializing loaded share a single __syncthreads().
    assert src[rows_write:a_row_read].count("__syncthreads()") == 1


def test_routed_moe_pdl_preloads_before_wait():
    """Routed MoE decode kernels overlap independent work before their PDL wait:
    moe_dispatch clears warp_count in shared memory before waiting on TopkIdx;
    early-trigger decode down GEMMs preload TileExpert, Order,
    SFBase, and Narrow before waiting on moe_swiglu_cast; and moe_combine
    preloads RoutePos and Weights before waiting on the down GEMM, and reads
    Shared, which the shared expert writes on the aux stream, only after the
    wait and ahead of the routes' rows."""
    from spark_ds41.tilelang.moe import (
        moe_combine_v41,
        moe_dispatch_v41,
    )
    from tilelang import language as T

    for part in ("fused", "count"):
        d_src = moe_dispatch_v41(384, 6, 16, part, T.int32).get_kernel_source()
        clear_pos = d_src.index("((i * 512) + ((int)threadIdx.x))] = 0;")
        wait_pos = d_src.index("cudaGridDependencySynchronize()")
        topk_pos = d_src.index("TopkIdx[")
        assert clear_pos < wait_pos < topk_pos
        if part == "fused":
            assert "__shfl_up_sync" in d_src
            assert "__shfl_sync" in d_src
            assert d_src.count("__syncthreads()") == 7

    for late in (False, True):
        down_src = grouped_fp8_fp4_gemm(
            384,
            5120,
            576,
            6,
            False,
            16,
            128,
            num_stages=2,
            coded_scales=True,
            narrow_codes=True,
            trigger_after_loop=late,
        ).get_kernel_source()
        wait_pos = down_src.index("cudaGridDependencySynchronize()")
        assert down_src.index("TileExpert[") < wait_pos
        assert down_src.index("Order[") < wait_pos
        assert down_src.index("SFBase[") < wait_pos
        assert down_src.index("Narrow[") < wait_pos
        assert "__syncwarp()" in down_src
        assert "cp_async_gs(" not in down_src
        assert "cp_async_wait<" in down_src
        assert "mbarrier_cp_async_arrive" not in down_src

    swiglu_src = moe_swiglu_cast(768, 16, LIMIT).get_kernel_source()
    wait_pos = swiglu_src.index("cudaGridDependencySynchronize()")
    assert swiglu_src.index("TileExpert[") < wait_pos
    assert swiglu_src.index("Order[") < wait_pos
    assert swiglu_src.index("Weights[") < wait_pos
    assert "if ((0 <= expert) && (0 <= orders[0]))" in swiglu_src[wait_pos:]
    assert wait_pos < swiglu_src.index("*(uint4*)(H + ")

    comb_src = moe_combine_v41(
        5120, 6, shared=True, weighted=True, out_dtype=T.bfloat16
    ).get_kernel_source()
    wait_pos = comb_src.index("cudaGridDependencySynchronize()")
    assert comb_src.index("RoutePos[") < wait_pos
    assert comb_src.index("Weights[") < wait_pos
    shared_pos = comb_src.index("*(uint4*)(Shared + ")
    assert wait_pos < shared_pos < comb_src.index("*(uint4*)(Y + ")


def test_grouped_fp8_fp4_gemm_unswizzled_tma_evict_first():
    """Unswizzled grouped GEMMs stream expert weight slabs with EVICT_FIRST L2
    cache hints by default, while swizzled prefill panels retain normal L2
    eviction across consecutive M-tiles."""
    unswizzled = grouped_fp8_fp4_gemm(
        16, 256, 576, 4, True, 16, 128, coded_scales=True, narrow_codes=True
    )
    swizzled = grouped_fp8_fp4_gemm(
        16,
        256,
        576,
        4,
        True,
        64,
        128,
        coded_scales=True,
        narrow_codes=True,
        swizzle_panel=2,
    )
    explicit_normal = grouped_fp8_fp4_gemm(
        16,
        256,
        576,
        4,
        True,
        16,
        128,
        coded_scales=True,
        narrow_codes=True,
        eviction_policy="evict_normal",
    )

    unswizzled_src = unswizzled.get_kernel_source()
    swizzled_src = swizzled.get_kernel_source()
    normal_src = explicit_normal.get_kernel_source()

    assert "tl::tma_load<tl::CacheHintSm90::EVICT_FIRST>(B_desc," in unswizzled_src
    assert "tl::tma_load(B_desc," not in unswizzled_src
    assert "tl::tma_load(B_desc," in swizzled_src
    assert "EVICT_FIRST" not in swizzled_src
    assert "tl::tma_load(B_desc," in normal_src
    assert "EVICT_FIRST" not in normal_src


def test_late_trigger_rows_scales_with_geometry_and_sms():
    """Late PDL trigger and fused decode SwiGLU threshold derives from worst-case
    gate/up CTA waves over device SMs across TP shapes, top-k, and SM counts, and
    preserves exact 0-ULP output bits across the unfused-early / fused-late boundary."""
    from spark_ds41.tilelang.moe import LATE_TRIGGER_WAVES, late_trigger_rows

    assert LATE_TRIGGER_WAVES == 28
    # 20-SM GB10 SM121 target MoE (topk=6, block_N=128)
    assert late_trigger_rows(6, 768, 128, num_sms=20) == 8   # TP3 (72 CTAs/row)
    assert late_trigger_rows(6, 576, 128, num_sms=20) == 11  # TP4 (54 CTAs/row)
    assert late_trigger_rows(6, 512, 128, num_sms=20) == 12  # TP5 (48 CTAs/row)
    assert late_trigger_rows(6, 384, 128, num_sms=20) == 16  # TP6/TP7 (36 CTAs/row)
    assert late_trigger_rows(6, 320, 128, num_sms=20) == 19  # TP8 (30 CTAs/row)
    # 20-SM GB10 DSpark drafter MoE (topk=3, block_N=128)
    assert late_trigger_rows(3, 768, 128, num_sms=20) == 16  # TP3 drafter (36 CTAs/row)
    assert late_trigger_rows(3, 576, 128, num_sms=20) == 21  # TP4 drafter (27 CTAs/row)
    # Larger SM count scales proportionally
    assert late_trigger_rows(6, 768, 128, num_sms=48) == 19

    # Bit-exact parity across the crossover on a compact plan
    num_experts, topk, hidden, intermediate = 32, 6, 384, 576
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 91)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 92)
    rows = 12
    x = (torch.randn((rows, hidden), generator=_gen(93), device=DEVICE) * 0.5).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 94, torch.int32)
    tokens = cast_mxfp8(x)

    plan_early = _plan(num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT, late_rows=32)
    plan_late = _plan(num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT, late_rows=8)
    assert not plan_early._is_fused_rows(rows)
    assert plan_late._is_fused_rows(rows)

    out_early = torch.empty_like(x)
    out_late = torch.empty_like(x)
    plan_early.run(
        tokens, ids, route_weights, plan_early.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf), out_early
    )
    plan_late.run(
        tokens, ids, route_weights, plan_late.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf), out_late
    )
    assert torch.equal(out_early.view(torch.int16), out_late.view(torch.int16))


@pytest.mark.parametrize("intermediate", [256, 576])
def test_warp0_sfb_barriers_redux_and_compact_tall_route_output_bits(intermediate):
    """Coded scale expansion synchronizes within Warp 0 via __syncwarp() with a
    single CTA barrier per K-step, fused SwiGLU reduces UE8M0 exponents with
    __reduce_max_sync, and 128-row compact route_output=True matches padded
    64-row output bits across both full-K (256) and K-tail (576) down shapes."""
    k5120_src = grouped_fp8_fp4_gemm(
        16,
        256,
        5120,
        6,
        True,
        32,
        128,
        num_stages=2,
        coded_scales=True,
        narrow_codes=True,
    ).get_kernel_source()
    # 1 barrier-init sync + 1 prologue sync + 1 loop-body CTA barrier (plus 1 Warp-0 __syncwarp()).
    # Inspect the __global__ kernel body (excluding imported header helper functions).
    k5120_body = k5120_src.split("__global__", 1)[1]
    assert k5120_body.count("__syncthreads()") == 3
    assert k5120_body.count("__syncwarp()") == 1

    fused_src = grouped_fp8_fp4_gemm(
        16,
        2 * intermediate,
        384,
        6,
        True,
        128,
        128,
        num_stages=2,
        threads=256,
        coded_scales=True,
        narrow_codes=True,
        trigger_after_loop=True,
        fuse_swiglu=True,
        swiglu_limit=LIMIT,
    ).get_kernel_source()
    assert "__reduce_max_sync(" in fused_src
    assert "__shfl_xor_sync" not in fused_src

    num_experts, topk, hidden, rows = 16, 6, 384, 120
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 101)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 102)
    x = (
        torch.randn((rows, hidden), generator=_gen(103), device=DEVICE) * 0.5
    ).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 104, torch.int32)
    ids[7] = -1  # verify masked padding tokens under route_output=True
    tokens = cast_mxfp8(x)

    ref_plan = _plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        decode_block_M=64,
        block_M=64,
        prefill_block_M=64,
    )
    weights = ref_plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    out_ref = torch.empty_like(x)
    ref_plan.run(tokens, ids, route_weights, weights, out_ref)

    compact_dispatch = MoeDispatchV41Plan(
        num_experts,
        topk,
        128,
        hidden,
        torch.int32,
        torch.bfloat16,
        min_routes=513,
        route_output=True,
    )
    tall_gate_up = grouped_fp8_fp4_gemm(
        num_experts,
        2 * intermediate,
        hidden,
        topk,
        True,
        128,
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
    tall_down = grouped_fp8_fp4_gemm(
        num_experts,
        hidden,
        intermediate,
        1,
        False,
        128,
        128,
        num_stages=2,
        threads=256,
        coded_scales=True,
        narrow_codes=True,
        trigger_after_loop=True,
        swizzle_panel=4,
        route_output=True,
    )
    prepare.declare(
        lambda: _calls(compact_dispatch.kernels()), bind=compact_dispatch.bind
    )
    d_specs = compact_dispatch.workspace_specs(rows)
    d_bufs = carve(
        torch.empty(workspace_bytes(d_specs), dtype=torch.uint8, device=DEVICE),
        d_specs,
    )
    layout = compact_dispatch.dispatch(ids, route_weights, d_bufs)
    layout_rows = compact_dispatch.tiles(rows) * 128
    hq, h_sf = _swiglu_outputs(layout_rows, intermediate)
    y_compact = torch.empty(
        (rows * topk, hidden), dtype=torch.bfloat16, device=DEVICE
    )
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
    tall_down(
        hq,
        h_sf.view(torch.uint32),
        *(w for w in down_w if w is not None),
        layout["order"],
        layout["tile_expert"],
        y_compact,
    )
    out_compact = torch.empty_like(x)
    compact_dispatch.combine(y_compact, layout, out_compact)
    assert torch.equal(out_compact.view(torch.int16), out_ref.view(torch.int16))


@pytest.mark.parametrize(
    "hidden, intermediate",
    [
        (5120, 576),  # TP4 (tail=64)
        (5120, 768),  # TP3 (tail=0)
        (5120, 320),  # TP8 (tail=64)
        (5120, 128),  # TP8 small (k_full=1, tail=0 -> 2K-1bit for all decode M)
    ],
)
def test_decode_1bit_parity_deadrows_and_cudagraph_replay(hidden: int, intermediate: int):
    """1-bit decode MoE (mega for M<=3 when k_full>=2, 2K-1bit otherwise) matches
    the FP32 fallback bit-for-bit across all cluster shapes, mixed live + DeadRows
    (including partial -1 and all-dead batches), and 50 CUDA-graph replays with
    self-resetting DoneCnt/Ctrl/ExpDone/ReadyQ."""
    num_experts, topk = 32, 6
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 211)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 212)
    # Exercise >32 exceptions in a K-tile
    w13_sf[2, :40, 0] = 112
    w2_sf[2, :40, 0] = 112
    plan = _plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=torch.float32,
    )
    assert plan.has_decode_1bit
    assert plan.has_mega_decode_1bit == (intermediate // 128 >= 2)
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)

    for rows in (1, 2, 3, 4, 6, 12, 16, 32, 64):
        x = (
            torch.randn((rows, hidden), generator=_gen(220 + rows), device=DEVICE) * 0.5
        ).bfloat16()
        shared = (
            torch.randn((rows, hidden), generator=_gen(290 + rows), device=DEVICE) * 0.5
        ).bfloat16()
        shared[0, 0] = -0.0
        ids, route_weights = _routes(rows, num_experts, topk, 360 + rows, torch.int32)
        tokens = cast_mxfp8(x)

        cases = [ids]
        if rows >= 2:
            mixed = ids.clone()
            mixed[0, :] = -1
            if rows >= 3:
                mixed[-1, 2:5] = -1
            cases.append(mixed)
        if rows in (1, 4):
            cases.append(torch.full_like(ids, -1))

        for cur_ids in cases:
            ref_fp32 = torch.empty((rows, hidden), dtype=torch.float32, device=DEVICE)
            plan.run(tokens, cur_ids, route_weights, weights, ref_fp32)
            ref_bf16 = (ref_fp32 + shared.float()).bfloat16()

            out_sh = torch.full(
                (rows, hidden), float("nan"), dtype=torch.bfloat16, device=DEVICE
            )
            plan.run(tokens, cur_ids, route_weights, weights, out_sh, shared=shared)
            assert torch.equal(out_sh.view(torch.int16), ref_bf16.view(torch.int16))
            assert int(plan._decode_done_cnt.sum().item()) == 0
            assert int(plan._decode_ctrl.sum().item()) == 0
            if plan._decode_exp_done is not None:
                assert int(plan._decode_exp_done.sum().item()) == 0
                assert int(plan._decode_ready_q.sum().item()) == 0

    # 50-iteration CUDA-graph replay (mega M=1, mega M=3 mixed dead, 2K-1bit M=12 mixed dead)
    for rows in (1, 3, 12):
        x = (
            torch.randn((rows, hidden), generator=_gen(420 + rows), device=DEVICE) * 0.5
        ).bfloat16()
        shared = (
            torch.randn((rows, hidden), generator=_gen(450 + rows), device=DEVICE) * 0.5
        ).bfloat16()
        ids, route_weights = _routes(rows, num_experts, topk, 480 + rows, torch.int32)
        if rows >= 3:
            ids[1, :] = -1
            ids[2, 1:4] = -1
        tokens = cast_mxfp8(x)
        ws = torch.empty(
            workspace_bytes(plan.workspace_specs(rows, ids.dtype)),
            dtype=torch.uint8,
            device=DEVICE,
        )
        ref_fp32 = torch.empty((rows, hidden), dtype=torch.float32, device=DEVICE)
        plan.run(tokens, ids, route_weights, weights, ref_fp32, ws)
        ref_bf16 = (ref_fp32 + shared.float()).bfloat16()

        out_cg = torch.empty((rows, hidden), dtype=torch.bfloat16, device=DEVICE)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan.run(tokens, ids, route_weights, weights, out_cg, ws, shared=shared)
        for _ in range(50):
            out_cg.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_cg.view(torch.int16), ref_bf16.view(torch.int16))
        assert int(plan._decode_done_cnt.sum().item()) == 0
        assert int(plan._decode_ctrl.sum().item()) == 0
        if plan._decode_exp_done is not None:
            assert int(plan._decode_exp_done.sum().item()) == 0
            assert int(plan._decode_ready_q.sum().item()) == 0


@pytest.mark.parametrize("rows", [411, 768])
@pytest.mark.parametrize("intermediate, sparks", [(1152, 2), (768, 3), (576, 4)])
def test_a_split_step_gets_the_one_bit_kernels(monkeypatch, intermediate, sparks, rows):
    """A step split over the Sparks takes the one-bit kernels up to their row limit, with
    the bits of the combine that the exchange launches itself, with the shared expert's rows
    and without. Where a Spark holds its own shared rows only, the other kernels run, and
    add them to those rows alone."""
    from spark_ds41.model.moe import provide_local_sp_shared

    num_experts, topk, hidden = 32, 6, 5120
    w13_packed, w13_sf, _ = _experts(num_experts, 2 * intermediate, hidden, 211)
    w2_packed, w2_sf, _ = _experts(num_experts, hidden, intermediate, 212)
    slots = {}
    if sparks == 2:  # experts in slots, as two Sparks serve them
        slots["expert_to_slot"] = torch.arange(num_experts, dtype=torch.int32, device=DEVICE)
    plan = _plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=LIMIT,
        out_dtype=torch.float32, slot_map=bool(slots), world_size=sparks,
    )  # fmt: skip
    weights = plan.prepare_weights(w13_packed, w13_sf, w2_packed, w2_sf)
    x = (torch.randn((rows, hidden), generator=_gen(3), device=DEVICE) * 0.5).bfloat16()
    shared = torch.randn((rows, hidden), generator=_gen(5), device=DEVICE).bfloat16()
    ids, route_weights = _routes(rows, num_experts, topk, 4, torch.int32)
    ids[7], ids[rows - 1, 2:5] = -1, -1
    tokens = cast_mxfp8(x)
    calls = []
    one_bit = plan._run_decode_1bit
    monkeypatch.setattr(
        plan, "_run_decode_1bit", lambda *a, **k: calls.append(1) or one_bit(*a, **k)
    )
    cuts = [rows * r // sparks for r in range(sparks + 1)]

    def pieces(combine):
        out = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=DEVICE)
        for start, stop in zip(cuts, cuts[1:]):
            combine(start, stop, out[start:stop])
        return out.view(torch.int16)

    def run(addend, **options):
        return plan.run(
            tokens, ids, route_weights, weights, None, shared=addend, **slots, **options
        )

    whole = lambda: torch.full(
        (rows, hidden), float("nan"), dtype=torch.bfloat16, device=DEVICE
    )
    full, bare = pieces(run(shared)), pieces(run(None, skip_shared=True))
    assert calls == []
    assert torch.equal(pieces(run(shared, defer_out=whole())), full)
    assert torch.equal(pieces(run(lambda: shared, defer_out=whole())), full)
    assert torch.equal(pieces(run(None, skip_shared=True, defer_out=whole())), bare)
    assert len(calls) == 3
    assert int(plan._decode_done_cnt.sum().item()) == 0
    for start, stop in zip(cuts, cuts[1:]):
        local = shared[start:stop].clone()
        want = bare.clone()
        want[start:stop] = full[start:stop]
        for options in ({}, {"defer_out": whole()}):
            with provide_local_sp_shared(None, local, start, stop):
                assert torch.equal(pieces(run(local, **options)), want), (start, options.keys())
    assert len(calls) == 3


@pytest.mark.parametrize("intermediate, world_size", [(2304, 1), (1152, 2)])
def test_slot_map_1bit_decode_and_l2_ticket_tp1_tp2_bit_exact(
    intermediate: int, world_size: int
):
    """Architecture-A slot_map=True 1-bit + resident CSR parity at TP1 (I=2304,
    n_bands=1) and TP2 (I=1152, odd k_full=9, n_bands=5): decode Mega-1bit/2K-1bit
    (including dead rows, unmapped -1 slots, and CUDA graph replay), tall
    route_output=True prefill, and L2-ticket direct/banded all match at 0-ULP."""
    hidden = 5120
    num_experts = 24
    num_slots = 16
    topk = 6

    gen = _gen(500 + intermediate)
    w13 = torch.randint(
        0, 256, (num_experts, 2 * intermediate, hidden // 2), dtype=torch.uint8, generator=gen, device=DEVICE
    )
    b13 = torch.randint(120, 134, (num_experts, 2 * intermediate, 1), dtype=torch.int32, generator=gen, device=DEVICE)
    d13 = torch.randint(0, 2, (num_experts, 2 * intermediate, hidden // 32), dtype=torch.int32, generator=gen, device=DEVICE)
    e13 = torch.rand((num_experts, 2 * intermediate, hidden // 32), generator=gen, device=DEVICE) < 0.04
    v13 = torch.randint(115, 140, (num_experts, 2 * intermediate, hidden // 32), dtype=torch.int32, generator=gen, device=DEVICE)
    s13 = torch.where(e13, v13, b13 + d13).to(torch.uint8)

    w2 = torch.randint(
        0, 256, (num_experts, hidden, intermediate // 2), dtype=torch.uint8, generator=gen, device=DEVICE
    )
    b2 = torch.randint(120, 134, (num_experts, hidden, 1), dtype=torch.int32, generator=gen, device=DEVICE)
    d2 = torch.randint(0, 2, (num_experts, hidden, intermediate // 32), dtype=torch.int32, generator=gen, device=DEVICE)
    e2 = torch.rand((num_experts, hidden, intermediate // 32), generator=gen, device=DEVICE) < 0.04
    v2 = torch.randint(115, 140, (num_experts, hidden, intermediate // 32), dtype=torch.int32, generator=gen, device=DEVICE)
    s2 = torch.where(e2, v2, b2 + d2).to(torch.uint8)

    plan_ref = _plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=torch.bfloat16,
        slot_map=False,
        narrow_codes=True,
        world_size=world_size,
    )
    plan_sm = _plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=LIMIT,
        out_dtype=torch.bfloat16,
        slot_map=True,
        narrow_codes=True,
        world_size=world_size,
    )
    assert plan_sm.narrow_codes and plan_sm.has_decode_1bit
    w_ref = plan_ref.prepare_weights(w13, s13, w2, s2)

    perm = torch.randperm(num_experts, generator=gen, device=DEVICE).tolist()
    slot_to_exp = perm[:num_slots]
    unmapped_exp = perm[num_slots]
    e2s = torch.full((num_experts,), -1, dtype=torch.int32, device=DEVICE)
    for slot_i, exp_i in enumerate(slot_to_exp):
        e2s[exp_i] = slot_i
    idx = torch.tensor(slot_to_exp, dtype=torch.long, device=DEVICE)

    def _slice(p):
        b, bt, sfb1, exc_ptr, exc_data, sfbase = p
        b_s = b.view(num_experts, -1, *b.shape[1:]).index_select(0, idx).reshape(-1, *b.shape[1:]).contiguous()
        bt_s = None if bt is None else bt.view(num_experts, -1, *bt.shape[1:]).index_select(0, idx).reshape(-1, *bt.shape[1:]).contiguous()
        sfb1_s = sfb1.view(num_experts, -1, *sfb1.shape[1:]).index_select(0, idx).reshape(-1, *sfb1.shape[1:]).contiguous()
        sfbase_s = sfbase.index_select(0, idx).contiguous()
        return (b_s, bt_s, sfb1_s, exc_ptr, exc_data, sfbase_s)

    w_sm = (_slice(w_ref[0]), _slice(w_ref[1]))
    mapped = torch.tensor(slot_to_exp, dtype=torch.int32, device=DEVICE)

    # Decode M=1, 3 (Mega-1bit) and M=6 (2K-1bit) with dead rows + unmapped slot + CUDA graph.
    for rows in (1, 3, 6):
        x_q = cast_mxfp8(
            (torch.randn((rows, hidden), generator=gen, device=DEVICE) * 0.5).bfloat16()
        )
        sh = (torch.randn((rows, hidden), generator=gen, device=DEVICE) * 0.1).bfloat16()
        ids = mapped[
            torch.rand((rows, num_slots), generator=gen, device=DEVICE)
            .topk(topk, dim=-1)
            .indices
        ].to(torch.int32)
        ids[0, 1] = unmapped_exp
        if rows >= 3:
            ids[-1, :] = -1
        ids_ref = ids.clone()
        ids_ref[ids_ref == unmapped_exp] = -1
        tw = torch.softmax(torch.randn((rows, topk), generator=gen, device=DEVICE), dim=-1)

        out_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device=DEVICE)
        plan_ref.run(x_q, ids_ref, tw, w_ref, out_ref, shared=sh)
        out_sm = torch.empty((rows, hidden), dtype=torch.bfloat16, device=DEVICE)
        plan_sm.run(x_q, ids, tw, w_sm, out_sm, shared=sh, expert_to_slot=e2s)
        torch.cuda.synchronize()
        assert torch.equal(out_ref.view(torch.int16), out_sm.view(torch.int16))

        if rows in (1, 6):
            out_cg = torch.empty((rows, hidden), dtype=torch.bfloat16, device=DEVICE)
            plan_sm.run(x_q, ids, tw, w_sm, out_cg, shared=sh, expert_to_slot=e2s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                plan_sm.run(x_q, ids, tw, w_sm, out_cg, shared=sh, expert_to_slot=e2s)
            for _ in range(10):
                out_cg.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_ref.view(torch.int16), out_cg.view(torch.int16))

    # Prefill M=8192: tall route_output=True AND L2-ticket direct (TP1 nb=1) / banded (TP2 nb=5).
    rows_p = 8192
    x_q = cast_mxfp8(
        (torch.randn((rows_p, hidden), generator=gen, device=DEVICE) * 0.5).bfloat16()
    )
    sh = (torch.randn((rows_p, hidden), generator=gen, device=DEVICE) * 0.1).bfloat16()
    ids = mapped[
        torch.rand((rows_p, num_slots), generator=gen, device=DEVICE)
        .topk(topk, dim=-1)
        .indices
    ].to(torch.int32)
    tw = torch.softmax(torch.randn((rows_p, topk), generator=gen, device=DEVICE), dim=-1)
    s_ids, s_ord = ids.sort(dim=-1)
    s_tw = tw.gather(1, s_ord)

    out_ref = torch.empty((rows_p, hidden), dtype=torch.bfloat16, device=DEVICE)
    plan_ref.run(x_q, ids, tw, w_ref, out_ref, shared=sh)
    out_sm_tall = torch.empty((rows_p, hidden), dtype=torch.bfloat16, device=DEVICE)
    plan_sm.run(x_q, ids, tw, w_sm, out_sm_tall, shared=sh, expert_to_slot=e2s)
    torch.cuda.synchronize()
    assert torch.equal(out_ref.view(torch.int16), out_sm_tall.view(torch.int16))

    out_ref_asc = torch.empty((rows_p, hidden), dtype=torch.bfloat16, device=DEVICE)
    plan_ref.run(x_q, s_ids, s_tw, w_ref, out_ref_asc, shared=sh)
    if world_size == 1:
        assert plan_sm.can_run_l2_ticket_direct(rows_p)
        out_l2t = torch.empty((rows_p, hidden), dtype=torch.bfloat16, device=DEVICE)
        plan_sm.run_l2_ticket_direct(
            x_q, ids, tw, w_sm, out_l2t, shared=sh, expert_to_slot=e2s
        )
        torch.cuda.synchronize()
        assert torch.equal(out_ref_asc.view(torch.int16), out_l2t.view(torch.int16))
    else:
        rb = plan_sm.run_banded(
            x_q, ids, tw, w_sm, shared=sh, expert_to_slot=e2s
        )
        assert hasattr(rb, "_sp_banded_direct")
        bands = plan_sm._default_bands
        band_h = hidden // bands
        local_rows = rows_p // world_size
        send_buf = torch.empty(
            (world_size, local_rows, band_h), dtype=torch.bfloat16, device=DEVICE
        )
        recv_self = torch.empty((local_rows, band_h), dtype=torch.bfloat16, device=DEVICE)
        assembled = torch.empty((rows_p, hidden), dtype=torch.bfloat16, device=DEVICE)
        for b in range(bands):
            rb._sp_banded_direct(b, send_buf, recv_self, 0, world_size, local_rows, 0)
            assembled[:local_rows, b * band_h : (b + 1) * band_h] = recv_self
            for r in range(1, world_size):
                assembled[
                    r * local_rows : (r + 1) * local_rows,
                    b * band_h : (b + 1) * band_h,
                ] = send_buf[r]
        torch.cuda.synchronize()
        assert torch.equal(out_ref_asc.view(torch.int16), assembled.view(torch.int16))
