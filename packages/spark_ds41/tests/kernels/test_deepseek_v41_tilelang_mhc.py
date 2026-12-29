# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 lagged mHC in TileLang against the FP32 reference, with results
independent of the batch; the standalone post and the stream collapse bit for bit
against the reference arithmetic, written out in torch."""

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from tests.kernels.deepseek_v41_contracts import (  # noqa: E402
    INF,
    NAN,
    assert_other_rows_equal,
    assert_rows_nan,
    assert_same_nonfinite,
    fma32,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry  # noqa: E402
from spark_ds41.tilelang import mhc as mhc_module  # noqa: E402
from spark_ds41.tilelang import prepare, quant_common  # noqa: E402
from spark_ds41.tilelang.collectives import (  # noqa: E402
    RankOrderParts,
)
from spark_ds41.tilelang.gemm import scale_words  # noqa: E402
from spark_ds41.tilelang.linear import mxfp8_rows  # noqa: E402
from spark_ds41.tilelang.mhc import (  # noqa: E402
    BLOCK_H,
    BLOCK_M,
    MIXES,
    TileLangMHC,
    collapse_streams,
    finalize,
    post_collapse_norm_streams,
    post_collapse_streams,
    post_streams,
    project_streams,
)

DEVICE = "cuda"
HIDDEN = 5120
CONFIG = SimpleNamespace(
    hidden_size=HIDDEN,
    hc_mult=4,
    rms_norm_eps=1e-20,
    hc_eps=1e-6,
    hc_sinkhorn_iters=20,
)


def _reference(residual, fn, scale, base, incoming, weight, eps=1e-20, hc_eps=1e-6):
    """V4.1's lagged mHC pre in FP32: (post, comb, y, new pre-mix)."""
    flat = residual.flatten(1).float()
    mixes = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + hc_eps
    post = 2 * torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8])
    comb = mixes[:, 8:].view(-1, 4, 4) * scale[2] + base[8:].view(4, 4)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(19):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    collapsed = (incoming.unsqueeze(-1) * residual.float()).sum(1).bfloat16().float()
    y = collapsed * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + eps)
    return post, comb, (y * weight.float()).bfloat16(), pre


def _post_reference(x, residual, post, comb):
    return (
        post.unsqueeze(-1) * x.unsqueeze(1).float()
        + (comb.unsqueeze(-1) * residual.unsqueeze(2).float()).sum(dim=1)
    ).to(x.dtype)


def _inputs(tokens, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=g, device=DEVICE) * scale

    residual = randn(tokens, 4, HIDDEN).bfloat16()
    fn = randn(MIXES, 4 * HIDDEN, scale=0.02)
    scale = randn(3, scale=0.1) + 1.0
    base = randn(MIXES, scale=0.1)
    weight = (randn(HIDDEN, scale=0.1) + 1.0).bfloat16()
    incoming = torch.softmax(randn(tokens, 4), dim=-1) + 1e-6
    return residual, fn, scale, base, weight, incoming


@pytest.fixture(scope="module")
def mhc():
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device(DEVICE))
    return TileLangMHC(CONFIG)


def _close_bf16(actual, expected, ulps=1):
    """Within ``ulps`` BF16 ulps; near zero, where the stream sums cancel, the
    rounding of fused multiply-adds may differ from torch's by a few 1e-8."""
    torch.testing.assert_close(
        actual.float(), expected.float(), atol=1e-5, rtol=ulps * 2**-7
    )


def _per_token_cast(y):
    """The MXFP8 per-token cast of BF16 rows, as the projections cast their input
    before the entry wrote it: E4M3 bytes and packed UE8M0 bytes, whole words a row."""
    rows, hidden = y.shape
    values = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=DEVICE)
    scales = torch.empty(
        (rows, 4 * scale_words(hidden)), dtype=torch.uint8, device=DEVICE
    )
    quant_common.per_token_cast(
        y, "e4m3", 32, round_sf=True, use_packed_ue8m0=True, out=(values, scales)
    )
    return values, scales


def _assert_bytes_equal(actual, expected, what=""):
    actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
    assert actual.shape == expected.shape
    differ = actual != expected
    if differ.any():
        where = differ.nonzero()[:4].tolist()
        raise AssertionError(
            f"{what}{int(differ.sum())} of {differ.numel()} bytes differ; first at "
            f"{where}"
        )


def _assert_cast(cast, y, what=""):
    """An entry's ``MXFP8Rows`` hold ``per_token_cast``'s bytes of the ``y`` it wrote,
    in buffers of whole decode tiles."""
    tokens = y.shape[0]
    assert cast.rows is y
    assert cast.values.shape == (mxfp8_rows(tokens), y.shape[1])
    assert cast.scales.shape == (mxfp8_rows(tokens), 4 * scale_words(y.shape[1]))
    values, scales = _per_token_cast(y)
    _assert_bytes_equal(cast.values[:tokens], values, f"{what}E4M3: ")
    _assert_bytes_equal(cast.scales[:tokens], scales, f"{what}scales: ")


def _check(actual, expected, tokens):
    post, comb, y, pre = expected
    residual_out, a_post, a_comb, a_y, a_pre, a_cast = actual
    assert residual_out.shape == (tokens, 4, HIDDEN)
    # The projection runs on TF32 tensor cores, as in DeepGEMM.
    torch.testing.assert_close(a_post, post, atol=2e-3, rtol=0)
    torch.testing.assert_close(a_comb, comb, atol=2e-3, rtol=0)
    torch.testing.assert_close(a_pre, pre, atol=2e-3, rtol=0)
    # y takes no projection. The collapse is rounded to BF16 before the norm,
    # so an ulp of difference there can become two in y.
    _close_bf16(a_y, y, ulps=2)
    _assert_cast(a_cast, a_y)


@pytest.mark.parametrize("tokens", [1, 7, 16, 33, 64, 200])
def test_pre_matches_reference(mhc, tokens):
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=tokens)
    actual = mhc.pre(residual, fn, scale, base, weight, incoming)
    _check(actual, _reference(residual, fn, scale, base, incoming, weight), tokens)
    assert actual[0] is residual


@pytest.mark.parametrize(
    "tokens,blocks",
    [(128, [6]), (200, [6]), (207, [6]), (208, [0]), (300, [0]), (640, [0, 6]), (612, [0, 0])],
)
def test_short_pieces_of_a_prompt_bound_their_blocks(mhc, monkeypatch, tokens, blocks):
    """Pieces of 128 to 207 rows run a second build of the finalize kernel that leaves room
    for more blocks on an SM. It writes the bytes of the first one, and no other piece takes it."""
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=2600 + tokens)
    launched, finalize = [], mhc_module._finalize_prefill
    monkeypatch.setattr(
        mhc_module, "_finalize_prefill", lambda *a: launched.append(a[-1]) or finalize(*a)
    )

    def outputs():
        *written, cast = mhc.pre(residual.clone(), fn, scale, base, weight, incoming)
        return [t.clone() for t in (*written, cast.values, cast.scales)]

    bounded = outputs()
    assert launched == blocks
    monkeypatch.setattr(mhc_module, "_FINALIZE_FEW_ROWS", range(0))
    plain = outputs()
    assert launched == blocks + [0] * len(blocks)
    for got, want in zip(bounded, plain):
        _assert_bytes_equal(got[:tokens], want[:tokens])


@pytest.mark.parametrize("tokens", [1, 9, 64])
def test_post_pre_matches_reference(mhc, tokens):
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=100 + tokens)
    g = torch.Generator(device=DEVICE).manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, generator=g, device=DEVICE).bfloat16()
    post = torch.rand(tokens, 4, generator=g, device=DEVICE) * 2
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=g, device=DEVICE), -1)
    actual = mhc.post_pre(x, residual, post, comb, fn, scale, base, weight, incoming)
    updated = _post_reference(x, residual, post, comb)
    _close_bf16(actual[0], updated)
    _check(actual, _reference(actual[0], fn, scale, base, incoming, weight), tokens)


@pytest.mark.parametrize("world", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("tokens", [1, 9, 64, 300])
def test_post_pre_adds_rank_order_parts(mhc, world, tokens):
    """Unreduced partials give exactly the result of their rank-order sum."""
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=200 + tokens)
    g = torch.Generator(device=DEVICE).manual_seed(world * 1000 + tokens)
    parts = torch.randn(world, tokens, HIDDEN, generator=g, device=DEVICE)
    parts = parts.bfloat16()
    parts[0, 0, :8] = -0.0  # a signed zero, added to nothing, survives
    post = torch.rand(tokens, 4, generator=g, device=DEVICE) * 2
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=g, device=DEVICE), -1)
    summed = RankOrderParts(parts).sum()
    expected = mhc.post_pre(
        summed, residual, post, comb, fn, scale, base, weight, incoming
    )
    actual = mhc.post_pre(
        RankOrderParts(parts), residual, post, comb, fn, scale, base, weight, incoming
    )
    for a, b in zip(actual[:5], expected[:5]):
        assert torch.equal(a, b)
    _assert_bytes_equal(actual[5].values[:tokens], expected[5].values[:tokens])
    _assert_bytes_equal(actual[5].scales[:tokens], expected[5].scales[:tokens])
    assert torch.equal(
        mhc.post(RankOrderParts(parts), residual, post, comb),
        mhc.post(summed, residual, post, comb),
    )
    assert torch.equal(
        mhc.post_collapse(RankOrderParts(parts), residual, post, comb, incoming),
        mhc.post_collapse(summed, residual, post, comb, incoming),
    )
    assert torch.equal(
        mhc.post_collapse(RankOrderParts(parts), residual, post, comb),
        mhc.post_collapse(summed, residual, post, comb),
    )
    assert torch.equal(
        mhc.post_collapse_norm(
            RankOrderParts(parts), residual, post, comb, incoming, weight
        ),
        mhc.post_collapse_norm(summed, residual, post, comb, incoming, weight),
    )


def test_first_layer_broadcast_matches_expanded(mhc):
    tokens = 13
    residual, fn, scale, base, weight, _ = _inputs(tokens, seed=5)
    embedding = residual[:, 0].contiguous()
    broadcast = fn.view(MIXES, 4, HIDDEN).sum(1)
    out = mhc.pre(embedding, broadcast, scale, base, weight, None)
    expanded = embedding[:, None].expand(-1, 4, -1).contiguous()
    first = torch.zeros(tokens, 4, device=DEVICE)
    first[:, 0] = 1
    assert torch.equal(out[0], expanded)
    _check(out, _reference(expanded, fn, scale, base, first, weight), tokens)


def test_rows_independent_of_batch(mhc):
    residual, fn, scale, base, weight, incoming = _inputs(130, seed=9)
    full = mhc.pre(residual, fn, scale, base, weight, incoming)

    def same(part, rows):
        for a, b in zip(part[1:5], full[1:5]):
            assert torch.equal(a, b[rows]), rows
        cast, whole = part[5], full[5]
        n = cast.rows.shape[0]
        _assert_bytes_equal(cast.values[:n], whole.values[rows], f"{rows}: ")
        _assert_bytes_equal(cast.scales[:n], whole.scales[rows], f"{rows}: ")

    for rows in (1, 2, 7, 16, 17, 33, 64):
        same(
            mhc.pre(residual[:rows], fn, scale, base, weight, incoming[:rows]),
            slice(0, rows),
        )
    same(
        mhc.pre(residual[70:71], fn, scale, base, weight, incoming[70:71]),
        slice(70, 71),
    )


def test_pre_nan_token(mhc):
    """A NaN in one token's residual makes all of that token's mixes and its y NaN,
    as the FP32 reference's softmax, Sinkhorn and norm do, and moves no other
    token."""
    tokens, t = 33, 7
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=11)
    clean = [
        a.clone() for a in mhc.pre(residual, fn, scale, base, weight, incoming)[:5]
    ]
    residual = residual.clone()
    residual[t, 2, 100] = NAN
    actual = mhc.pre(residual, fn, scale, base, weight, incoming)
    for name, got, before in zip(("post", "comb", "y", "pre"), actual[1:], clean[1:]):
        assert_rows_nan(got, [t], f"{name}: ")
        assert_other_rows_equal(got, before, [t], f"{name}: ")


# The entries' MXFP8 cast of y, for the sublayer's block-32 projections:
# per_token_cast's bytes (E4M3 and packed UE8M0), which the projections no longer write.


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("tokens", [1, 6, 64, 65, 96, 129, 300, 2048])
def test_entry_cast_is_per_token_cast(mhc, tokens, first):
    """At decode and prefill sizes (decode sizes in whole tiles), from both finalize
    widths (the first layer's broadcast, four streams), and in every scale regime the
    norm weight gives y: zeroed blocks (the 1e-4 amax floor), blocks far below it,
    blocks above 448 (positive exponents) and block maxima a power of two apart."""
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=1300 + tokens)
    weight[:64] = 0.0
    weight[64:128] = 1e-30
    weight[128:192] *= 4096.0
    weight[192:256] = 2.0 ** torch.arange(-16, 48, device=DEVICE, dtype=torch.float32)
    if first:
        embedding = residual[:, 0].contiguous()
        broadcast = fn.view(MIXES, 4, HIDDEN).sum(1)
        out = mhc.pre(embedding, broadcast, scale, base, weight, None)
    else:
        out = mhc.pre(residual, fn, scale, base, weight, incoming)
    _assert_cast(out[5], out[3])


def test_entry_cast_of_a_nan_token(mhc):
    """A NaN token's y row casts as per_token_cast casts it; no other row moves."""
    tokens, t = 33, 7
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=17)
    clean = mhc.pre(residual, fn, scale, base, weight, incoming)
    residual = residual.clone()
    residual[t, 2, 100] = NAN
    actual = mhc.pre(residual, fn, scale, base, weight, incoming)
    assert_rows_nan(actual[3], [t])
    _assert_cast(actual[5], actual[3])
    others = [r for r in range(tokens) if r != t]
    for name in ("values", "scales"):
        _assert_bytes_equal(
            getattr(actual[5], name).view(torch.uint8)[others],
            getattr(clean[5], name).view(torch.uint8)[others],
            f"{name}: ",
        )


@pytest.mark.parametrize("tokens", [1, 70, 300])
def test_cast_rows_is_per_token_cast(mhc, tokens):
    """Rows regrouped after their entry (a CED boundary's compact rows, prefill SP's
    gathered rows) are cast by per_token_cast into the same padded buffers."""
    _, state, _, _ = _post_inputs(tokens, seed=1400 + tokens)
    rows = state[:, 1].contiguous()
    _assert_cast(mhc.cast_rows(rows), rows)


@pytest.mark.parametrize("block_M", [16, 32])
def test_project_streams_partials(block_M):
    tokens, k, splits = 37, 4 * HIDDEN, HIDDEN // BLOCK_H
    residual, fn, _, _, _, incoming = _inputs(tokens, seed=3)
    flat = residual.view(tokens, k)
    P = torch.empty(splits, tokens, 1, MIXES, device=DEVICE)
    S = torch.empty(splits, tokens, 1, device=DEVICE)
    C = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    Q = torch.empty(splits, tokens, device=DEVICE)
    y = torch.empty_like(C)
    comb = torch.empty(tokens, 4, 4, device=DEVICE)
    project_streams(HIDDEN, "pre", block_M=block_M)(
        y.unsqueeze(0), flat, incoming, comb, incoming, fn, flat, P, S, C, Q
    )
    # FP32 precision on TF32 tensor cores: fn split into three exact TF32 parts.
    # FP32 accumulation over 20480 products stays near 3e-5; fn cut to TF32's 11
    # bits errs by about 5e-3 here, some twenty times this bound.
    reference = flat.double() @ fn.double().T
    error = (P.sum(0)[:, 0].double() - reference).abs().max().item()
    assert error <= 3e-5 * reference.abs().max().item(), error
    squares = flat.float().square().sum(-1)
    torch.testing.assert_close(S.sum(0)[:, 0], squares, atol=0, rtol=1e-5)
    collapsed = (incoming.unsqueeze(-1) * residual.float()).sum(1).bfloat16()
    _close_bf16(C, collapsed)
    torch.testing.assert_close(Q.sum(0), C.float().square().sum(-1), atol=0, rtol=1e-5)


def test_post_and_collapse(mhc):
    tokens = 21
    residual, *_ = _inputs(tokens, seed=4)
    g = torch.Generator(device=DEVICE).manual_seed(4)
    x = torch.randn(tokens, HIDDEN, generator=g, device=DEVICE).bfloat16()
    post = torch.rand(tokens, 4, generator=g, device=DEVICE) * 2
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=g, device=DEVICE), -1)
    updated = mhc.post(x, residual, post, comb)
    _close_bf16(updated, _post_reference(x, residual, post, comb))
    mix = torch.rand(tokens, 4, generator=g, device=DEVICE)
    weighted = (residual.float() * mix[:, :, None]).sum(1).bfloat16()
    _close_bf16(mhc.collapse(residual, mix), weighted)
    mean = residual.float().mean(1).bfloat16()
    _close_bf16(mhc.collapse(residual), mean)


# The standalone post and the stream collapse, held to the reference arithmetic's
# bits (BF16 bit patterns, so signed zeros count).

SERVING_TOKENS = [1, 6, 96, 384, 2048, 16384]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def _assert_bits_equal(actual, expected, what=""):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    differ = _bits(actual) != _bits(expected)
    if differ.any():
        where = differ.nonzero()[:4].tolist()
        raise AssertionError(
            f"{what}{int(differ.sum())} of {differ.numel()} values differ in their "
            f"bits; first at {where}"
        )


_REFERENCE_TOKENS = 1024  # tokens a reference step holds in FP64


def _reference_post(x, residual, post, comb):
    """The reference post per element, in torch: ``p = comb[0, n] * residual[0]``
    rounded to FP32, ``p = fma(post[n], x, p)``, then ``p = fma(comb[m, n],
    residual[m], p)`` for m = 1..3, and one rounding to BF16."""
    out = torch.empty_like(residual)
    for start in range(0, x.shape[0], _REFERENCE_TOKENS):
        t = slice(start, start + _REFERENCE_TOKENS)
        xs, streams = x[t].float(), residual[t].float()
        for n in range(4):
            acc = comb[t, 0, n, None] * streams[:, 0]
            acc = fma32(post[t, n, None], xs, acc)
            for m in range(1, 4):
                acc = fma32(comb[t, m, n, None], streams[:, m], acc)
            out[t, n] = acc.bfloat16()
    return out


def _reference_collapse(state, mix):
    """The reference collapse per element, in torch: ``s = +0``, then ``s =
    fma(mix[m], state[m], s)`` for m = 0..3, and one rounding to BF16."""
    out = torch.empty(
        (state.shape[0], state.shape[-1]), dtype=state.dtype, device=state.device
    )
    for start in range(0, state.shape[0], _REFERENCE_TOKENS):
        t = slice(start, start + _REFERENCE_TOKENS)
        streams = state[t].float()
        acc = torch.zeros_like(streams[:, 0])
        for m in range(4):
            acc = fma32(mix[t, m, None], streams[:, m], acc)
        out[t] = acc.bfloat16()
    return out


def _assert_bits_equal_but_nan(actual, expected, what=""):
    """Equal bits wherever the reference is not NaN (a NaN's payload is the
    device's); the NaN positions are compared by ``assert_same_nonfinite``."""
    nan = expected.isnan()
    _assert_bits_equal(
        actual.masked_fill(nan, 0.0), expected.masked_fill(nan, 0.0), what
    )


def _post_inputs(tokens, seed):
    """A post's operands at serving magnitudes: the sublayer's BF16 output and
    streams, the post-mix in (0, 2), combination rows summing to one; the first
    eight columns are negative zeros (the reference keeps the sign)."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, generator=g, device=DEVICE, dtype=torch.bfloat16)
    residual = torch.randn(
        tokens, 4, HIDDEN, generator=g, device=DEVICE, dtype=torch.bfloat16
    )
    post = 2 * torch.sigmoid(torch.randn(tokens, 4, generator=g, device=DEVICE))
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=g, device=DEVICE), -1)
    x[:, :8] = -0.0
    residual[:, :, :8] = -0.0
    return x, residual, post, comb


def _pre_mix(tokens, seed):
    """An incoming pre-mix: sigmoid values plus ``hc_eps``."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    return torch.sigmoid(torch.randn(tokens, 4, generator=g, device=DEVICE)) + 1e-6


@pytest.mark.parametrize("tokens", SERVING_TOKENS)
def test_post_bits_match_the_reference(mhc, tokens):
    x, residual, post, comb = _post_inputs(tokens, seed=500 + tokens)
    _assert_bits_equal(
        mhc.post(x, residual, post, comb), _reference_post(x, residual, post, comb)
    )


@pytest.mark.parametrize("tokens", SERVING_TOKENS)
def test_collapse_bits_match_the_reference(mhc, tokens):
    """The weighted collapse and the mean; columns whose streams are all negative
    zeros collapse to positive zero, as the reference's do."""
    _, state, _, _ = _post_inputs(tokens, seed=600 + tokens)
    mix = _pre_mix(tokens, seed=700 + tokens)
    _assert_bits_equal(mhc.collapse(state, mix), _reference_collapse(state, mix), "mix: ")
    quarter = torch.full((tokens, 4), 0.25, device=DEVICE)
    _assert_bits_equal(mhc.collapse(state), _reference_collapse(state, quarter), "mean: ")
    assert (_bits(mhc.collapse(state, mix)[:, :8]) == 0).all()


@pytest.mark.parametrize("tokens", [1, 6, 96, 2048])
@pytest.mark.parametrize("column", [0, 7, 1029, HIDDEN - 1])
def test_collapse_writes_the_sink_column(mhc, tokens, column):
    """The last collapse's sink-column variant: the same collapse, bit for bit, and
    each stream's ``column`` as FP32 (the detector's buffer, written whole)."""
    _, state, _, _ = _post_inputs(tokens, seed=800 + tokens)
    state[0, 2, column] = float("nan")
    state[-1, 1, column] = -0.0
    mix = _pre_mix(tokens, seed=900 + tokens)
    columns = torch.full((tokens, 4), -7.0, device=DEVICE)
    out = mhc.collapse(state, mix, columns=columns, column=column)
    _assert_bits_equal(out, mhc.collapse(state, mix), "collapse: ")
    _assert_bits_equal(columns, state[:, :, column].float(), "columns: ")


@pytest.mark.parametrize("world", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("tokens", [1, 6, 96, 2048])
def test_post_of_rank_order_parts_matches_the_reference(mhc, world, tokens):
    """The ranks' unreduced partials are summed in rank order first (RankOrderParts),
    then folded: the reference post of that sum, bit for bit."""
    _, residual, post, comb = _post_inputs(tokens, seed=800 + tokens)
    g = torch.Generator(device=DEVICE).manual_seed(world * 1000 + tokens)
    parts = torch.randn(
        world, tokens, HIDDEN, generator=g, device=DEVICE, dtype=torch.bfloat16
    )
    parts[0, 0, :8] = -0.0  # a signed zero, added to nothing, survives
    summed = RankOrderParts(parts).sum()
    _assert_bits_equal(
        mhc.post(RankOrderParts(parts), residual, post, comb),
        _reference_post(summed, residual, post, comb),
    )


def _bf16(values, shape):
    return torch.tensor(values, device=DEVICE).bfloat16().expand(shape).clone()


def test_post_order_of_operations(mhc):
    """Inputs on which another order of the terms, another fused product or another
    starting value gives other bits. The reference arithmetic per element (nvcc's
    contraction of ``post * x + comb[0] * residual[0] + ...``):
    ``p = comb[0, n] * residual[0]`` rounded to FP32, ``p = fma(post[n], x, p)``,
    then ``p = fma(comb[m, n], residual[m], p)`` for m = 1..3, then one rounding to
    BF16. The kernel gives those bits."""
    big, eps, u = 2.0**127, 2.0**-23, 2.0**-7
    x = torch.zeros(3, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    residual = torch.zeros(3, 4, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    post = torch.zeros(3, 4, device=DEVICE)
    comb = torch.zeros(3, 4, 4, device=DEVICE)
    # Token 0, output 0: big + big overflows before -big is added; stream 1 before
    # x would leave big.
    x[0], residual[0, 0], residual[0, 1] = big, big, -big
    post[0, 0], comb[0, 0, 0], comb[0, 1, 0] = 1.0, 1.0, 1.0
    # Token 1, x = -(1 + u) and stream 0 = 1 + u. Output 0: the first stream's
    # product (1 + eps)(1 + u) rounded to 1 + u + eps, then x added, gives eps; with
    # that product fused, eps (1 + u). Output 1: x's product (1 + eps) x fused
    # with the first stream's 1 + u gives -eps (1 + u); rounded first, -eps.
    x[1], residual[1, 0] = -(1 + u), 1 + u
    post[1, 0], comb[1, 0, 0] = 1.0, 1 + eps
    post[1, 1], comb[1, 0, 1] = 1 + eps, 1.0
    # Token 2: negative zeros from the first product on stay negative.
    x[2], residual[2] = -0.0, -0.0
    post[2], comb[2] = 1.0, 1.0
    expected = torch.zeros(3, 4, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    expected[0, 0] = INF
    expected[1, 0] = eps
    expected[1, 1] = -eps * (1 + u)
    expected[2] = -0.0
    ours = mhc.post(x, residual, post, comb)
    _assert_bits_equal(ours, _reference_post(x, residual, post, comb), "reference: ")
    _assert_bits_equal(ours, expected, "expected: ")


def test_collapse_order_of_operations(mhc):
    """The reference collapse per element: ``s = +0``, then ``s = fma(mix[m],
    state[m], s)`` for m = 0..3, then one rounding to BF16."""
    big, eps = 2.0**127, 2.0**-23
    state = torch.zeros(3, 4, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    mix = torch.zeros(3, 4, device=DEVICE)
    # Token 0: big + big overflows before -big is added.
    state[0, 0], state[0, 1], state[0, 2] = big, big, -big
    mix[0, :3] = 1.0
    # Token 1: the second stream's product fused with the first.
    state[1, 0], state[1, 1] = -(1 + 2.0**-7), 1 + 2.0**-7
    mix[1, 0], mix[1, 1] = 1.0, 1 + eps
    # Token 2: four negative-zero products added to the positive zero start.
    state[2] = -0.0
    mix[2] = 0.25
    expected = torch.zeros(3, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    expected[0] = INF
    expected[1] = eps * (1 + 2.0**-7)
    ours = mhc.collapse(state, mix)
    _assert_bits_equal(ours, _reference_collapse(state, mix), "reference: ")
    _assert_bits_equal(ours, expected, "expected: ")


def test_post_matches_the_fused_entry(mhc):
    """The standalone post and a sublayer entry's fused post write the same
    streams, bit for bit."""
    for tokens in (1, 96, 300):
        residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=900 + tokens)
        x, _, post, comb = _post_inputs(tokens, seed=950 + tokens)
        fused = mhc.post_pre(x, residual, post, comb, fn, scale, base, weight, incoming)
        _assert_bits_equal(mhc.post(x, residual, post, comb), fused[0], f"{tokens}: ")


def test_post_and_collapse_rows_independent_of_batch(mhc):
    x, residual, post, comb = _post_inputs(384, seed=31)
    mix = _pre_mix(384, seed=32)
    full_post = mhc.post(x, residual, post, comb)
    full_collapse = mhc.collapse(residual, mix)
    for rows in (slice(0, 1), slice(0, 6), slice(0, 96), slice(0, 97), slice(200, 201)):
        _assert_bits_equal(
            mhc.post(x[rows], residual[rows], post[rows], comb[rows]),
            full_post[rows],
            f"post {rows}: ",
        )
        _assert_bits_equal(
            mhc.collapse(residual[rows], mix[rows]),
            full_collapse[rows],
            f"collapse {rows}: ",
        )


def test_post_and_collapse_repeatable(mhc):
    x, residual, post, comb = _post_inputs(2048, seed=41)
    mix = _pre_mix(2048, seed=42)
    first_post = mhc.post(x, residual, post, comb)
    first_collapse = mhc.collapse(residual, mix)
    for _ in range(3):
        _assert_bits_equal(mhc.post(x, residual, post, comb), first_post)
        _assert_bits_equal(mhc.collapse(residual, mix), first_collapse)


def test_post_nonfinite_like_the_reference(mhc):
    """NaNs and infinities in any operand reach exactly the reference's outputs, with
    its bits; no other token moves."""
    tokens = 33
    x, residual, post, comb = _post_inputs(tokens, seed=51)
    clean = mhc.post(x, residual, post, comb)
    x[2, 100] = NAN
    residual[5, 1, 7] = INF
    residual[9, 0, 300], residual[9, 3, 300] = INF, -INF  # inf - inf
    post[12, 2] = NAN
    comb[17, 3, 1] = -INF
    residual[20, 2, 4000], comb[20, 2] = INF, 0.0  # inf * 0
    x[25, 4500] = -INF
    poisoned = [2, 5, 9, 12, 17, 20, 25]
    ours = mhc.post(x, residual, post, comb)
    theirs = _reference_post(x, residual, post, comb)
    assert_same_nonfinite(ours, theirs)
    _assert_bits_equal_but_nan(ours, theirs)
    assert_other_rows_equal(ours, clean, poisoned)


def test_collapse_nonfinite_like_the_reference(mhc):
    tokens = 33
    _, state, _, _ = _post_inputs(tokens, seed=61)
    mix = _pre_mix(tokens, seed=62)
    clean = mhc.collapse(state, mix)
    state[3, 0, 11] = NAN
    state[8, 2, 2048] = INF
    state[14, 1, 77], state[14, 3, 77] = INF, -INF  # inf - inf
    mix[19, 1] = NAN
    state[23, 2, 5000], mix[23, 2] = -INF, 0.0  # inf * 0
    mix[29, 0] = INF
    poisoned = [3, 8, 14, 19, 23, 29]
    ours = mhc.collapse(state, mix)
    theirs = _reference_collapse(state, mix)
    assert_same_nonfinite(ours, theirs)
    _assert_bits_equal_but_nan(ours, theirs)
    assert_other_rows_equal(ours, clean, poisoned)
    assert_rows_nan(ours, [19])


def test_no_tokens_launch_nothing(mhc):
    x, residual, post, comb = _post_inputs(0, seed=0)
    assert mhc.post(x, residual, post, comb).shape == (0, 4, HIDDEN)
    assert mhc.collapse(residual).shape == (0, HIDDEN)
    assert mhc.post_collapse(x, residual, post, comb).shape == (0, HIDDEN)


@pytest.mark.parametrize("tokens", SERVING_TOKENS)
def test_post_collapse_bits_match_post_then_collapse(mhc, tokens):
    """Fused ``post_collapse`` matches ``collapse(post(...))`` and the reference
    collapse of the reference post bit for bit, both for weighted
    ``pre`` and for the default mean mix."""
    x, residual, post, comb = _post_inputs(tokens, seed=1100 + tokens)
    mix = _pre_mix(tokens, seed=1200 + tokens)
    reference_streams = _reference_post(x, residual, post, comb)
    expected_mix = _reference_collapse(reference_streams, mix)
    quarter = torch.full((tokens, 4), 0.25, device=DEVICE)
    expected_mean = _reference_collapse(reference_streams, quarter)
    _assert_bits_equal(
        mhc.post_collapse(x, residual, post, comb, mix), expected_mix, "mix: "
    )
    out_buf = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    returned = mhc.post_collapse(x, residual, post, comb, out=out_buf)
    assert returned is out_buf
    _assert_bits_equal(out_buf, expected_mean, "mean: ")


def test_declared_calls_are_the_forwards(mhc, monkeypatch):
    """The post, the collapse and the fused post_collapse / post_collapse_norm are
    declared exactly as the forward launches them, and nothing is left to warm."""
    monkeypatch.setattr(mhc_module.sp_prefill, "unreduced_enabled", lambda: True)
    monkeypatch.setattr(mhc_module, "get_tensor_model_parallel_world_size", lambda: 2)
    registry = JitWarmupRegistry(vllm_config=None)
    with registry.activate():
        mhc.declare_kernels()
    declared = prepare.declared_calls(registry)
    assert prepare.warm_declared(registry) == 0
    factories = (
        post_streams,
        collapse_streams,
        post_collapse_streams,
        post_collapse_norm_streams,
    )
    ours = [call for call in declared if call[0] in factories]
    assert ours == [
        (post_streams, (HIDDEN,), {}),
        (post_streams, (HIDDEN,), {"world": 2}),
        (collapse_streams, (HIDDEN,), {}),
        (post_collapse_streams, (HIDDEN,), {}),
        (post_collapse_streams, (HIDDEN,), {"world": 2}),
        (post_collapse_norm_streams, (HIDDEN, CONFIG.rms_norm_eps), {}),
        (post_collapse_norm_streams, (HIDDEN, CONFIG.rms_norm_eps), {"world": 2}),
    ]

    def by_factory(call):
        # TileLang's JIT objects have no __name__; order by the factory itself.
        found = (i for i, factory in enumerate(factories) if factory is call[0])
        return (next(found, len(factories)), call[2].get("world", 1))

    # The forward's calls, recorded as its cached lookups make them.
    launched = []
    for name in (
        "post_streams",
        "collapse_streams",
        "post_collapse_streams",
        "post_collapse_norm_streams",
    ):
        factory = getattr(mhc_module, name)

        def record(*args, _factory=factory, **kwargs):
            launched.append((_factory, args, kwargs))
            return _factory(*args, **kwargs)

        monkeypatch.setattr(mhc_module, name, record)
    for name in ("_post", "_collapse", "_post_collapse", "_post_collapse_norm"):
        lookup = getattr(mhc_module, name)
        monkeypatch.setattr(mhc_module, name, functools.cache(lookup.__wrapped__))
    x, residual, post, comb = _post_inputs(6, seed=71)
    weight = torch.ones(HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    mhc.post(x, residual, post, comb)
    mhc.post(RankOrderParts(torch.stack((x, x))), residual, post, comb)
    mhc.collapse(residual, _pre_mix(6, seed=72))
    mhc.collapse(residual)
    mhc.post_collapse(x, residual, post, comb)
    mhc.post_collapse(
        RankOrderParts(torch.stack((x, x))), residual, post, comb, _pre_mix(6, seed=72)
    )
    mhc.post_collapse_norm(x, residual, post, comb, _pre_mix(6, seed=72), weight)
    mhc.post_collapse_norm(
        RankOrderParts(torch.stack((x, x))),
        residual,
        post,
        comb,
        _pre_mix(6, seed=72),
        weight,
    )
    assert sorted(launched, key=by_factory) == ours


@pytest.mark.parametrize("tokens", [1, 2, 6, 16])
def test_entry_launches_project_and_finalize(mhc, monkeypatch, tokens):
    """mhc.pre unconditionally dispatches to two-launch _project + _finalize across all M >= 1."""
    proj_called = []
    fin_called = []
    orig_proj = mhc_module._project
    orig_fin = mhc_module._finalize

    def spy_proj(*args, **kwargs):
        proj_called.append((args, kwargs))
        return orig_proj(*args, **kwargs)

    def spy_fin(*args, **kwargs):
        fin_called.append((args, kwargs))
        return orig_fin(*args, **kwargs)

    monkeypatch.setattr(mhc_module, "_project", spy_proj)
    monkeypatch.setattr(mhc_module, "_finalize", spy_fin)
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=2300 + tokens)
    mhc.pre(residual, fn, scale, base, weight, incoming)
    assert len(proj_called) == 1
    assert len(fin_called) == 1
    assert not hasattr(mhc_module, "FINALIZE_FUSE_MAX_ROWS")
    assert not hasattr(mhc_module, "project_and_finalize_streams")


def _assert_same_entry(actual, expected, tokens, write_bf16=True):
    """Two entries wrote the same bits: streams, mixes, input and its cast."""
    for name, a, b in zip(("streams", "post", "comb", "y", "pre"), actual, expected):
        if name != "y" or write_bf16:
            _assert_bytes_equal(a, b, f"{name}: ")
    _assert_bytes_equal(actual[5].values[:tokens], expected[5].values[:tokens], "E4M3: ")
    _assert_bytes_equal(
        actual[5].scales[:tokens], expected[5].scales[:tokens], "scales: "
    )


def _decode_entry_inputs(tokens, seed):
    """``_inputs`` and a previous sublayer's partials from four ranks."""
    entry = _inputs(tokens, seed=seed)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 1)
    parts = torch.randn(4, tokens, HIDDEN, generator=g, device=DEVICE).bfloat16()
    post = torch.rand(tokens, 4, generator=g, device=DEVICE) * 2
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=g, device=DEVICE), -1)
    return entry, parts, post, comb


@pytest.mark.parametrize("write_bf16", [True, False])
@pytest.mark.parametrize("mode", ["pre", "post_pre"])
@pytest.mark.parametrize("tokens", [1, 2, 4, 6, 8, 16, 17])
def test_decode_entry_matches_two_launches(mhc, tokens, mode, write_bf16):
    """A decode step's entry, which leaves the projection onto the mixes to the side
    stream, writes the bits of ``project_streams`` + ``finalize``."""
    entry, parts, post, comb = _decode_entry_inputs(tokens, seed=2350 + tokens)
    previous = {}
    if mode == "post_pre":
        previous = dict(
            previous_output=RankOrderParts(parts).sum(),
            previous_post=post,
            previous_comb=comb,
        )
    expected = mhc.pre(*entry, **previous)
    with mhc_module.async_sinkhorn():
        actual = mhc.pre(*entry, write_bf16=write_bf16, **previous)
    _assert_same_entry(actual, expected, tokens, write_bf16)


def test_decode_entry_matches_the_prefill_kernels(mhc):
    """The chunked prefill kernels have a projection of their own: the first 16 of 128
    rows get the bits of the same 16 rows in a decode entry."""
    entry, parts, post, comb = _decode_entry_inputs(128, seed=2370)
    x = RankOrderParts(parts).sum()

    def run(tokens):
        streams, *weights, pre = entry
        return mhc.pre(
            streams[:tokens],
            *weights,
            pre[:tokens],
            previous_output=x[:tokens],
            previous_post=post[:tokens],
            previous_comb=comb[:tokens],
        )

    expected = run(128)
    with mhc_module.async_sinkhorn():
        actual = run(16)
    _assert_same_entry(actual, [t[:16] for t in expected[:5]] + [expected[5]], 16)


def test_decode_entries_chain(mhc):
    """Consecutive entries read the mixes the side stream wrote and give back the
    streams it read. One captured graph, replayed on inputs A, B and A again, writes
    each input's own bits: nothing it reads is left over from the replay before. It
    holds a few sets of streams, not one an entry."""
    tokens, layers = 16, 24

    def inputs(seed):
        entry, parts, _, _ = _decode_entry_inputs(tokens, seed)
        return (*entry, RankOrderParts(parts).sum())

    def run(streams, fn, scale, base, weight, pre, x):
        streams, post, comb, y, pre, cast = mhc.pre(
            streams, fn, scale, base, weight, pre
        )
        for _ in range(layers):
            streams, post, comb, y, pre, cast = mhc.pre(
                streams,
                fn,
                scale,
                base,
                weight,
                pre,
                previous_output=x,
                previous_post=post,
                previous_comb=comb,
            )
        return streams, post, comb, y, pre, cast

    sets = inputs(2380), inputs(2382)
    expected = [run(*given) for given in sets]
    assert not torch.equal(expected[0][4], expected[1][4])
    with mhc_module.async_sinkhorn():
        warm = run(*sets[0])
    _assert_same_entry(warm, expected[0], tokens)
    given = [tensor.clone() for tensor in sets[0]]
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), mhc_module.async_sinkhorn():
        actual = run(*given)
    held = torch.cuda.memory_reserved() - before
    assert held < layers // 2 * tokens * 4 * HIDDEN * 2
    for which in (0, 1, 0):
        for tensor, value in zip(given, sets[which]):
            tensor.copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        _assert_same_entry(actual, expected[which], tokens)


def test_decode_entry_projects_on_the_side_stream(mhc, monkeypatch):
    """The main stream launches the fused kernel alone. The side stream waits for it,
    projects, runs Sinkhorn and only then reports; the join waits for that report."""
    log = []
    device = mhc_module._normalize_device(torch.device(DEVICE))

    class Event(torch.cuda.Event):
        def record(self, stream=None):
            log.append((f"{self.name} recorded", stream.cuda_stream))
            super().record(stream)

        def wait(self, stream=None):
            log.append((f"{self.name} awaited", stream.cuda_stream))
            super().wait(stream)

    for name in ("FORK", "DONE"):
        event = Event()
        event.name = name
        monkeypatch.setitem(
            getattr(mhc_module, f"_SINKHORN_{name}_EVENTS"), device, event
        )
    for name in ("_project", "_project_fused_norm", "_finalize_sinkhorn"):

        def find(hidden, *args, _name=name, _lookup=getattr(mhc_module, name)):
            def launch(*operands):
                log.append((_name, torch.cuda.current_stream(DEVICE).cuda_stream))
                return _lookup(hidden, *args)(*operands)

            return launch

        monkeypatch.setattr(mhc_module, name, find)
    entry, _, _, _ = _decode_entry_inputs(4, seed=2390)
    main = torch.cuda.current_stream(DEVICE).cuda_stream
    side = mhc_module._sinkhorn_stream(device).cuda_stream
    assert side != main
    with mhc_module.async_sinkhorn():
        mhc.pre(*entry)
    assert log == [
        ("_project_fused_norm", main),
        ("FORK recorded", main),
        ("FORK awaited", side),
        ("_project", side),
        ("_finalize_sinkhorn", side),
        ("DONE recorded", side),
        ("DONE awaited", main),
    ]


def test_decode_entry_holds_what_the_side_stream_reads(mhc):
    """A caller may drop the streams and the mix parameters at once: a captured graph
    does not hand their memory out before the join."""
    entry, parts, post, comb = _decode_entry_inputs(4, seed=2395)
    previous = dict(previous_post=post, previous_comb=comb)
    previous["previous_output"] = RankOrderParts(parts).sum()
    with mhc_module.async_sinkhorn():
        mhc.pre(*entry, **previous)  # sizes every buffer before the capture
    with torch.cuda.graph(torch.cuda.CUDAGraph()), mhc_module.async_sinkhorn():
        lent = [tensor.clone() for tensor in entry[1:4]]
        lent.append(mhc.pre(entry[0], *lent, *entry[4:], **previous)[0])
        kinds = [(t.shape, t.dtype, t.data_ptr()) for t in lent]
        del lent
        fresh = [torch.empty(s, dtype=d, device=DEVICE) for s, d, _ in kinds * 4]
        taken = {tensor.data_ptr() for tensor in fresh}
    assert not taken & {address for _, _, address in kinds}
    assert not mhc_module._SINKHORN_READS


def test_decode_entry_joins_after_a_failed_launch(mhc, monkeypatch):
    """The projection runs already when the Sinkhorn launch fails: it is joined."""

    def fail(*operands):
        raise RuntimeError("no Sinkhorn")

    monkeypatch.setattr(mhc_module, "_finalize_sinkhorn", lambda *args: fail)
    device = mhc_module._normalize_device(torch.device(DEVICE))
    entry, _, _, _ = _decode_entry_inputs(4, seed=2397)
    with mhc_module.async_sinkhorn():
        with pytest.raises(RuntimeError, match="no Sinkhorn"):
            mhc.pre(*entry)
        assert mhc_module._SINKHORN_PENDING[device]
        assert mhc_module._SINKHORN_READS[device][1] is entry[1]
    assert not mhc_module._SINKHORN_PENDING[device] and not mhc_module._SINKHORN_READS


def test_decode_entry_separates_mixes_stream_from_aux_stream(mhc):
    """1..16-row entries use a dedicated least-priority stream rather than
    sharing vLLM's high-priority aux_stream, while >16-row Sinkhorn-only entries
    retain aux_stream / high priority and interleave cleanly."""
    from vllm.utils.torch_utils import aux_stream

    device = mhc_module._normalize_device(torch.device(DEVICE))
    mhc_module._SINKHORN_STREAMS.pop(device, None)
    mhc_module._SINKHORN_HIGH_STREAMS.pop(device, None)
    mix_stream = mhc_module._sinkhorn_stream(device, with_mixes=True)
    high_stream = mhc_module._sinkhorn_stream(device, with_mixes=False)
    shared = aux_stream()
    assert mix_stream.cuda_stream != high_stream.cuda_stream
    if shared is not None and mhc_module._normalize_device(shared.device) == device:
        assert high_stream.cuda_stream == shared.cuda_stream
        assert mix_stream.cuda_stream != shared.cuda_stream

    small, parts_s, post_s, comb_s = _decode_entry_inputs(4, seed=2411)
    large, parts_l, post_l, comb_l = _decode_entry_inputs(24, seed=2415)
    prev_s = dict(
        previous_output=RankOrderParts(parts_s).sum(),
        previous_post=post_s,
        previous_comb=comb_s,
    )
    prev_l = dict(
        previous_output=RankOrderParts(parts_l).sum(),
        previous_post=post_l,
        previous_comb=comb_l,
    )
    exp_s = mhc.pre(*small, **prev_s)
    exp_l = mhc.pre(*large, **prev_l)
    with mhc_module.async_sinkhorn():
        act_s = mhc.pre(*small, **prev_s)
        act_l = mhc.pre(*large, **prev_l)
        act_s2 = mhc.pre(*small, **prev_s)
    _assert_same_entry(act_s, exp_s, 4)
    _assert_same_entry(act_l, exp_l, 24)
    _assert_same_entry(act_s2, exp_s, 4)


@pytest.mark.parametrize("write_bf16", [True, False])
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("tokens", [1, 2, 4, 6, 8, 16])
def test_decode_entry_reduces_staged_rows(mhc, tokens, rank, write_bf16):
    """The entry fused with the all-reduce, as a switched fabric uses it from one row
    on: the bits of the rank-order entry, and the slot released. The peers' rows and
    flags are written by hand before the entry starts. The last two of five operations
    are replays of one captured graph."""
    world, slots = 4, 2
    slot_bytes = tokens * HIDDEN * 2
    entry, parts, post, comb = _decode_entry_inputs(tokens, seed=2400)
    flag_off = (1 + world) * slots * slot_bytes
    region = torch.zeros(flag_off + 8192, dtype=torch.uint8, device=DEVICE)
    staged = region[:flag_off].view(torch.bfloat16).view(-1, slots, tokens, HIDDEN)
    flags = region[flag_off : flag_off + 4096].view(torch.int32)
    counters = torch.zeros(16, dtype=torch.int32, device=DEVICE)
    handle = SimpleNamespace(
        counters=counters,
        region_base=region.data_ptr(),
        send_off=0,
        recv_off=slots * slot_bytes,
        flag_off=flag_off,
        ctrl_off=flag_off + 4096,
        slot_bytes=slot_bytes,
        stage_idx=1,
        tail_idx=2,
        rung_idx=3,
        arrival_idx=4,
        poller_idx=5,
        rank=rank,
        world=world,
        single_lane_max_bytes=0,
        ring4=False,
        lanes=2,
        neighbor_lanes=2,
        slots=slots,
        flag_stride=64,
    )
    previous = dict(previous_post=post, previous_comb=comb)

    def run():
        pending = mhc_module.DirectRocePending(
            handle=handle, rows=tokens, hidden=HIDDEN, device=region.device
        )
        with mhc_module.async_sinkhorn():
            return mhc.pre(
                *entry, previous_output=pending, write_bf16=write_bf16, **previous
            )

    graph = torch.cuda.CUDAGraph()
    for operation in (1, 2, 3, 4, 5):
        rows = parts.roll(operation, dims=2)
        slot = operation % slots
        staged.fill_(float("nan"))
        staged[0, slot] = rows[rank]
        for peer in range(world):
            if peer != rank:
                staged[1 + peer, slot] = rows[peer]
        flags.fill_(operation)
        counters[handle.rung_idx] = operation
        expected = mhc.pre(*entry, previous_output=RankOrderParts(rows), **previous)
        if operation < 4:
            actual = run()
        elif operation == 4:
            with torch.cuda.graph(graph):
                actual = run()
        if operation >= 4:
            graph.replay()
            torch.cuda.synchronize()
        _assert_same_entry(actual, expected, tokens, write_bf16)
        assert counters[0].item() == operation


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("tokens", [1, 6, 16, 33, 96])
def test_post_pre_with_aux_matches_post_collapse(mhc, world, tokens):
    """Fused aux_out in post_pre matches standalone mhc.post_collapse bit for bit."""
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=2400 + tokens)
    g = torch.Generator(device=DEVICE).manual_seed(world * 100 + tokens)
    if world == 1:
        x_in = torch.randn(tokens, HIDDEN, generator=g, device=DEVICE).bfloat16()
        x_in[:, :8] = -0.0
    else:
        parts = torch.randn(
            world, tokens, HIDDEN, generator=g, device=DEVICE
        ).bfloat16()
        parts[0, 0, :8] = -0.0
        x_in = RankOrderParts(parts)
    post = torch.rand(tokens, 4, generator=g, device=DEVICE) * 2
    comb = torch.softmax(torch.randn(tokens, 4, 4, generator=g, device=DEVICE), -1)

    expected_aux = mhc.post_collapse(x_in, residual, post, comb)
    expected_entry = mhc.post_pre(
        x_in, residual, post, comb, fn, scale, base, weight, incoming
    )
    aux_out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=DEVICE)
    actual_entry = mhc.post_pre(
        x_in,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        incoming,
        aux_out=aux_out,
    )
    _assert_bits_equal(aux_out, expected_aux, "aux: ")
    for a, b in zip(actual_entry[:5], expected_entry[:5]):
        assert torch.equal(a, b)
    _assert_bytes_equal(
        actual_entry[5].values[:tokens], expected_entry[5].values[:tokens]
    )
    _assert_bytes_equal(
        actual_entry[5].scales[:tokens], expected_entry[5].scales[:tokens]
    )


@pytest.mark.parametrize("column", [-1, 0, 7, 1029, HIDDEN - 1])
@pytest.mark.parametrize("tokens", [1, 6, 96, 2048])
def test_post_collapse_norm_matches_separate_kernels(mhc, tokens, column):
    """Fused post_collapse_norm matches norm_forward(post_collapse(...)) and
    collapse(..., column=column) bit for bit."""
    from spark_ds41.tilelang import pdl

    x, residual, post, comb = _post_inputs(tokens, seed=2500 + tokens)
    if column >= 0:
        residual[0, 2, column] = float("nan")
        residual[-1, 1, column] = -0.0
    mix = _pre_mix(tokens, seed=2600 + tokens)
    g = torch.Generator(device=DEVICE).manual_seed(2700 + tokens)
    weight = (torch.randn(HIDDEN, generator=g, device=DEVICE) * 0.1 + 1.0).bfloat16()

    streams = mhc.post(x, residual, post, comb)
    expected_cols = None
    if column >= 0:
        expected_cols = torch.full((tokens, 4), -7.0, device=DEVICE)
        collapsed = mhc.collapse(
            streams, mix, columns=expected_cols, column=column
        )
    else:
        collapsed = mhc.post_collapse(x, residual, post, comb, mix)
    expected_out = torch.empty_like(collapsed)
    pdl.norm_forward(collapsed, weight, CONFIG.rms_norm_eps, out=expected_out)

    cols_out = (
        torch.full((tokens, 4), -9.0, device=DEVICE) if column >= 0 else None
    )
    out_buf = torch.empty_like(expected_out)
    got = mhc.post_collapse_norm(
        x,
        residual,
        post,
        comb,
        mix,
        weight,
        CONFIG.rms_norm_eps,
        columns=cols_out,
        column=column,
        out=out_buf,
    )
    assert got is out_buf
    assert_same_nonfinite(got, expected_out)
    _assert_bits_equal(got, expected_out, "norm: ")
    if column >= 0:
        assert_same_nonfinite(cols_out, expected_cols)
        _assert_bits_equal(cols_out, expected_cols, "columns: ")


def test_rank_order_parts_device_and_compacted_final_collapse_sink_columns(
    mhc, monkeypatch
):
    """When ``not rows_here`` (SP or compacted CED rows) and ``_sink_columns`` is
    active on a multi-rank step whose last layer returns ``RankOrderParts``,
    ``DeepseekV4Model.forward`` allocates local ``columns`` on ``residual.device`` /
    ``RankOrderParts.device`` and scatters them into ``_sink_columns``."""
    from types import SimpleNamespace
    from spark_ds41.model import model as native

    residual, fn, scale, base, weight, incoming = _inputs(6, seed=2501)
    parts = RankOrderParts(
        torch.randn(2, 6, HIDDEN, device=DEVICE, dtype=torch.bfloat16)
    )
    assert parts.device == residual.device
    assert parts.dtype == torch.bfloat16


@pytest.mark.parametrize("world", [3, 4])
@pytest.mark.parametrize("tokens", [207, 6144, 16384])
def test_ced_boundary_local_rows_match_full_rank_order_entry(mhc, world, tokens):
    """CED must keep native mHC bits across the full-to-local row dispatch."""
    from spark_ds41.model.sp_prefill import SPRows

    layout = SPRows(tokens, world, 0)
    padded = layout.padded_rows
    residual, fn, scale, base, weight, incoming = _inputs(padded, seed=3641)
    gen = torch.Generator(device=DEVICE).manual_seed(3642)
    parts = torch.randn(world, padded, HIDDEN, device=DEVICE, generator=gen).bfloat16()
    post = torch.rand(padded, 4, device=DEVICE, generator=gen)
    comb = torch.softmax(torch.randn(padded, 4, 4, device=DEVICE, generator=gen), -1)
    for nonfinite in (False, True):
        if nonfinite:
            residual[0, 0, 0] = float("nan")
            parts[0, 1, 1] = float("inf")
            parts[1, 2, 2] = -float("inf")
        full = mhc.pre(
            residual[:tokens],
            fn,
            scale,
            base,
            weight,
            incoming[:tokens],
            previous_output=RankOrderParts(parts[:, :tokens].contiguous()),
            previous_post=post[:tokens],
            previous_comb=comb[:tokens],
        )
        for rank in range(world):
            sp = SPRows(tokens, world, rank)
            rows = slice(sp.start, sp.start + sp.local_rows)
            local = mhc.pre(
                residual[rows],
                fn,
                scale,
                base,
                weight,
                incoming[rows],
                previous_output=RankOrderParts(parts[:, rows].contiguous()),
                previous_post=post[rows],
                previous_comb=comb[rows],
            )
            valid = min(sp.local_rows, tokens - sp.start)
            expected = slice(sp.start, sp.start + valid)
            for actual, reference in zip(local[:5], full[:5], strict=True):
                _assert_bytes_equal(actual[:valid], reference[expected])
            # The boundary discards the eager cast and casts only selected replay
            # rows; its row-local cast must obey the same native contract too.
            for field in ("values", "scales"):
                _assert_bytes_equal(
                    getattr(local[5], field)[:valid], getattr(full[5], field)[expected]
                )


_ROWS = mhc_module._L2_CHUNK_ROWS


class _CacheCalls:
    """Stands in for the CUDA runtime in mhc.py. It keeps which lines of the scratch
    slab are marked as persisting: those that a kernel touched under such a window and
    none has touched since under a normal one."""

    def __init__(self, fail_at=None):
        self.window, self.marked, self.launches = None, set(), []
        self.resets, self.fail_at = 0, fail_at

    def cudaStreamSetAttribute(self, stream, attribute, value):
        window = value._obj.accessPolicyWindow
        self.window = window.hitProp if window.num_bytes else None
        return 0

    def cudaCtxResetPersistingL2Cache(self):
        self.resets += 1
        self.marked.clear()
        return 0

    def launch(self, name, P):
        if self.fail_at == len(self.launches):
            raise RuntimeError("launch failed")
        self.launches.append((name, P.shape[0]))
        lines = set(range(P.shape[0]))
        if self.window == mhc_module._L2_PERSISTING:
            self.marked |= lines
        elif self.window == mhc_module._L2_NORMAL:
            self.marked -= lines


def _record_cache_calls(monkeypatch, fail_at=None):
    calls = _CacheCalls(fail_at)
    monkeypatch.setattr(mhc_module, "_get_cudart", lambda: calls)
    monkeypatch.setattr(mhc_module, "_ensure_l2_persist_limit", lambda dev: True)
    monkeypatch.setitem(mhc_module._L2_PERSIST_SCOPE_DEPTH, 0, 1)
    monkeypatch.setattr(
        mhc_module,
        "_project_chunk",
        lambda *_: lambda *args: calls.launch("project", args[7]),
    )
    monkeypatch.setattr(
        mhc_module,
        "_finalize_prefill",
        lambda *_: lambda *args: calls.launch("finalize", args[0]),
    )
    return calls


@pytest.mark.parametrize(
    "tokens",
    [_ROWS, _ROWS + 1, 2 * _ROWS - 1, 2 * _ROWS, 5 * _ROWS, 5 * _ROWS + 100],
)
def test_prefill_entry_leaves_no_line_marked(mhc, monkeypatch, tokens):
    """The kernels themselves take the marks off the L2 cache, whatever the rows leave
    for the last chunk, and all chunks before the last whole one keep theirs."""
    inputs = _inputs(tokens, seed=tokens)
    calls = _record_cache_calls(monkeypatch)
    residual, fn, scale, base, weight, incoming = inputs
    mhc.pre(residual, fn, scale, base, weight, incoming)
    assert len(calls.launches) == 2 * -(-tokens // _ROWS)
    assert not calls.marked and calls.window is None
    assert calls.resets == 0


@pytest.mark.parametrize("fail_at", [0, 1, 3, 5])
def test_prefill_entry_takes_marks_off_after_an_error(mhc, monkeypatch, fail_at):
    residual, fn, scale, base, weight, incoming = _inputs(3 * _ROWS, seed=11)
    calls = _record_cache_calls(monkeypatch, fail_at)
    with pytest.raises(RuntimeError, match="launch failed"):
        mhc.pre(residual, fn, scale, base, weight, incoming)
    assert not calls.marked and calls.window is None


@pytest.mark.parametrize("tokens", [8, _ROWS - 1])
def test_entries_below_a_chunk_mark_nothing(mhc, monkeypatch, tokens):
    inputs = _inputs(tokens, seed=tokens)
    calls = _record_cache_calls(monkeypatch)
    # Below 128 rows the entry has other kernels, which the recorder does not replace.
    residual, fn, scale, base, weight, incoming = inputs
    mhc.pre(residual, fn, scale, base, weight, incoming)
    assert not calls.marked and calls.window is None and calls.resets == 0


@pytest.mark.parametrize("tokens", [_ROWS, 3 * _ROWS + 100])
def test_prefill_entry_bits_do_not_depend_on_the_cache_window(mhc, monkeypatch, tokens):
    residual, fn, scale, base, weight, incoming = _inputs(tokens, seed=12)
    with mhc_module.l2_persist_scope(torch.device(DEVICE)):
        windowed = mhc.pre(residual, fn, scale, base, weight, incoming)
    monkeypatch.setattr(mhc_module, "_ensure_l2_persist_limit", lambda dev: False)
    plain = mhc.pre(residual, fn, scale, base, weight, incoming)
    _assert_same_entry(windowed, plain, tokens)


def test_prefill_entry_does_not_hold_up_other_streams(mhc):
    """A copy that another stream gets after the entry is done while the kernels queued
    before the entry still run. Expert reads during a prompt's attention need that."""
    residual, fn, scale, base, weight, incoming = _inputs(2 * _ROWS, seed=13)
    device = torch.device(DEVICE)
    busy = torch.randn(8192, 8192, device=device)
    product = torch.empty_like(busy)
    source = torch.ones(1 << 20, dtype=torch.uint8).pin_memory()
    target = torch.empty(1 << 20, dtype=torch.uint8, device=device)
    side = torch.cuda.Stream(device)
    torch.matmul(busy, busy, out=product)
    with mhc_module.l2_persist_scope(device):
        mhc.pre(residual, fn, scale, base, weight, incoming)
        torch.cuda.synchronize(device)
        for _ in range(20):
            torch.matmul(busy, busy, out=product)
        mhc.pre(residual, fn, scale, base, weight, incoming)
        end = torch.cuda.current_stream(device).record_event()
        with torch.cuda.stream(side):
            target.copy_(source, non_blocking=True)
            copied = side.record_event()
        copied.synchronize()
        assert not end.query(), "the copy waited for the compute stream"
        torch.cuda.synchronize(device)
    assert torch.equal(target.cpu(), source)
