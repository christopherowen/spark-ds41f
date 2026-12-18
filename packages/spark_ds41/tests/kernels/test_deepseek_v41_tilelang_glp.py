# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLP steering's TileLang launch: a marked row's fold, as mHC's post kernel folds
it, projected within one rounding of FP64 and handed on so that the next fold
gives it back; an unmarked row untouched; and the step's row marks."""

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from tests.kernels.deepseek_v41_contracts import NAN  # noqa: E402
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry  # noqa: E402
from spark_ds41.tilelang import glp, glp_rows, prepare  # noqa: E402
from spark_ds41.tilelang.collectives import (  # noqa: E402
    RankOrderParts,
)
from spark_ds41.tilelang.mhc import _mhc_post  # noqa: E402

STREAMS, HIDDEN = 4, 5120


def _inputs(tokens: int, world: int = 1, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    parts = (randn(world, tokens, HIDDEN) / world).bfloat16()
    residual = randn(tokens, STREAMS, HIDDEN).bfloat16()
    post = torch.rand(tokens, STREAMS, generator=generator, device="cuda") * 2
    comb = torch.rand(tokens, STREAMS, STREAMS, generator=generator, device="cuda")
    comb /= comb.sum(dim=1, keepdim=True)
    direction = randn(HIDDEN)
    direction /= direction.double().norm().float()
    return parts, residual, post, comb, direction


def _write(parts: torch.Tensor) -> torch.Tensor:
    return parts[0] if parts.shape[0] == 1 else RankOrderParts(parts).sum()


def _fold(parts, residual, post, comb) -> torch.Tensor:
    """mHC's post kernel: the fold the next layer's post/pre computes."""
    out = torch.empty_like(residual)
    _mhc_post(_write(parts), residual, post, comb, out)
    return out


def _steer(
    parts,
    residual,
    post,
    comb,
    rows,
    direction,
    alpha: float,
    *,
    mean_streams: bool = False,
):
    """The launch on copies: the steered residual, post and comb."""
    residual, post, comb = residual.clone(), post.clone(), comb.clone()
    glp.glp_steer(
        parts,
        residual,
        post,
        comb,
        rows,
        direction,
        torch.tensor([alpha], device="cuda"),
        mean_streams,
    )
    return residual, post, comb


def _steer_write(parts, rows, direction, alpha: float) -> torch.Tensor:
    parts = parts.clone()
    glp.glp_steer_write(
        parts,
        rows,
        direction,
        torch.tensor([alpha], device="cuda"),
    )
    return parts


def _fp64(streams, direction, alpha: float) -> torch.Tensor:
    h, d = streams.double(), direction.double()
    return h - (alpha * (h @ d)).unsqueeze(-1) * d


def _fp64_mean(streams, direction, alpha: float) -> torch.Tensor:
    h, d = streams.double(), direction.double()
    dot = h.mean(dim=-2, keepdim=True) @ d
    return h - (alpha * dot).unsqueeze(-1) * d


def _ulp(x: torch.Tensor) -> torch.Tensor:
    """BF16's spacing at ``|x|`` (eight significant bits)."""
    _, exponent = torch.frexp(x.abs().clamp_min(2.0**-126))
    return torch.ldexp(torch.ones_like(x), exponent - 8)


def _marks(tokens: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (tokens,), generator=generator, dtype=torch.int32).cuda()


@pytest.mark.parametrize("tokens", [1, 7, 96, 384, 2048])
@pytest.mark.parametrize("alpha", [0.75, 1.0, 2.0])
def test_a_marked_row_is_its_fold_projected_within_one_rounding(tokens, alpha):
    parts, residual, post, comb, direction = _inputs(tokens, seed=tokens)
    rows = torch.ones(tokens, dtype=torch.int32, device="cuda")
    steered, _, _ = _steer(parts, residual, post, comb, rows, direction, alpha)
    exact = _fp64(_fold(parts, residual, post, comb), direction, alpha)
    # One rounding to BF16, plus the FP32 dot product's own error where an output
    # cancels to nearly zero (2^-24 bounds it).
    assert ((steered.double() - exact).abs() <= _ulp(exact) + 2.0**-24).all()


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_the_next_fold_gives_a_marked_row_back(world):
    parts, residual, post, comb, direction = _inputs(130, world=world, seed=world)
    rows = _marks(130, seed=world)
    steered, post2, comb2 = _steer(parts, residual, post, comb, rows, direction, 0.75)
    marked = rows.bool()
    eye = torch.eye(STREAMS, device="cuda").expand(int(marked.sum()), -1, -1)
    assert torch.equal(comb2[marked], eye)
    assert torch.equal(post2[marked], torch.zeros_like(post2[marked]))
    # Equal values: a negative zero may come back positive.
    assert torch.equal(_fold(parts, steered, post2, comb2)[marked], steered[marked])


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def test_an_unmarked_row_is_untouched():
    parts, residual, post, comb, direction = _inputs(130)
    rows = _marks(130, seed=3)
    steered, post2, comb2 = _steer(parts, residual, post, comb, rows, direction, 0.75)
    kept = ~rows.bool()
    for before, after in ((residual, steered), (post, post2), (comb, comb2)):
        assert torch.equal(_bits(after)[kept], _bits(before)[kept])
    unmarked = torch.zeros(130, dtype=torch.int32, device="cuda")
    none, _, _ = _steer(parts, residual, post, comb, unmarked, direction, 0.75)
    assert torch.equal(_bits(none), _bits(residual))


def test_a_row_is_independent_of_the_batch_and_the_other_marks():
    parts, residual, post, comb, direction = _inputs(130)
    every = torch.ones(130, dtype=torch.int32, device="cuda")
    full, _, _ = _steer(parts, residual, post, comb, every, direction, 0.75)
    for tokens in (1, 7, 64, 129):
        part, _, _ = _steer(
            parts[:, :tokens],
            residual[:tokens],
            post[:tokens],
            comb[:tokens],
            every[:tokens],
            direction,
            0.75,
        )
        assert torch.equal(part, full[:tokens]), tokens
    some = _marks(130, seed=5)
    mixed, _, _ = _steer(parts, residual, post, comb, some, direction, 0.75)
    assert torch.equal(mixed[some.bool()], full[some.bool()])


def test_repeatable():
    parts, residual, post, comb, direction = _inputs(384)
    rows = _marks(384)
    first = _steer(parts, residual, post, comb, rows, direction, 0.75)
    for _ in range(3):
        again = _steer(parts, residual, post, comb, rows, direction, 0.75)
        assert all(torch.equal(a, b) for a, b in zip(again, first))


def test_alpha_zero_leaves_the_fold():
    parts, residual, post, comb, direction = _inputs(96)
    rows = torch.ones(96, dtype=torch.int32, device="cuda")
    steered, _, _ = _steer(parts, residual, post, comb, rows, direction, 0.0)
    assert torch.equal(steered, _fold(parts, residual, post, comb))


def test_a_nonfinite_value_stays_in_its_row():
    parts, residual, post, comb, direction = _inputs(8)
    rows = torch.ones(8, dtype=torch.int32, device="cuda")
    clean, _, _ = _steer(parts, residual, post, comb, rows, direction, 0.75)
    residual[2, 1, 17] = NAN
    out, _, _ = _steer(parts, residual, post, comb, rows, direction, 0.75)
    assert torch.isnan(out[2]).any()
    others = [t for t in range(8) if t != 2]
    assert torch.equal(out[others], clean[others])


def test_no_tokens_launch_nothing():
    parts, residual, post, comb, direction = _inputs(0)
    rows = torch.zeros(0, dtype=torch.int32, device="cuda")
    _steer(parts, residual, post, comb, rows, direction, 0.75)
    _steer(parts, residual, post, comb, rows, direction, 3.5, mean_streams=True)
    _steer_write(parts, rows, direction, 3.5)


@pytest.mark.parametrize("tokens", [1, 7, 96, 384])
@pytest.mark.parametrize("alpha", [0.75, 1.0, 3.5])
def test_a_marked_row_with_mean_streams_projects_by_the_stream_mean(tokens, alpha):
    parts, residual, post, comb, direction = _inputs(tokens, seed=tokens + 100)
    rows = torch.ones(tokens, dtype=torch.int32, device="cuda")
    steered, _, _ = _steer(
        parts, residual, post, comb, rows, direction, alpha, mean_streams=True
    )
    folded = _fold(parts, residual, post, comb)
    exact = _fp64_mean(folded, direction, alpha)
    assert ((steered.double() - exact).abs() <= _ulp(exact) + 2.0**-24).all()
    assert not torch.allclose(exact, _fp64(folded, direction, alpha))


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_mean_streams_next_fold_and_unmarked_rows(world):
    parts, residual, post, comb, direction = _inputs(130, world=world, seed=world + 20)
    rows = _marks(130, seed=world + 20)
    steered, post2, comb2 = _steer(
        parts, residual, post, comb, rows, direction, 3.5, mean_streams=True
    )
    marked = rows.bool()
    eye = torch.eye(STREAMS, device="cuda").expand(int(marked.sum()), -1, -1)
    assert torch.equal(comb2[marked], eye)
    assert torch.equal(post2[marked], torch.zeros_like(post2[marked]))
    assert torch.equal(_fold(parts, steered, post2, comb2)[marked], steered[marked])
    kept = ~marked
    for before, after in ((residual, steered), (post, post2), (comb, comb2)):
        assert torch.equal(_bits(after)[kept], _bits(before)[kept])


@pytest.mark.parametrize("tokens", [1, 7, 96, 384])
@pytest.mark.parametrize("alpha", [0.75, 1.0, 3.5])
def test_a_marked_write_is_projected_within_one_rounding(tokens, alpha):
    parts, _, _, _, direction = _inputs(tokens, seed=tokens + 200)
    rows = torch.ones(tokens, dtype=torch.int32, device="cuda")
    steered = _steer_write(parts, rows, direction, alpha)
    exact = _fp64(_write(parts), direction, alpha)
    assert ((steered[0].double() - exact).abs() <= _ulp(exact) + 2.0**-24).all()


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_unreduced_write_sums_in_rank_order_and_zeroes_other_parts(world):
    parts, _, _, _, direction = _inputs(130, world=world, seed=world + 40)
    rows = _marks(130, seed=world + 40)
    steered = _steer_write(parts, rows, direction, 3.5)
    marked = rows.bool()
    exact = _fp64(_write(parts), direction, 3.5)[marked]
    reduced = _write(steered)[marked]
    assert ((reduced.double() - exact).abs() <= _ulp(exact) + 2.0**-24).all()
    if world > 1:
        assert torch.equal(
            steered[1:, marked], torch.zeros_like(steered[1:, marked])
        )
    kept = ~marked
    assert torch.equal(_bits(steered[:, kept]), _bits(parts[:, kept]))


def test_declared_as_the_forward_calls_it():
    registry = JitWarmupRegistry(vllm_config=None)
    with registry.activate():
        glp.declare(STREAMS, HIDDEN, (1, 4))
    calls = list(prepare.declared_calls(registry))
    assert calls == [
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 1, "per_stream", 1, False), {}),
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 4, "per_stream", 1, False), {}),
    ]

    fold_registry = JitWarmupRegistry(vllm_config=None)
    with fold_registry.activate():
        glp.declare(STREAMS, HIDDEN, (1, 4), mean_streams=True)
    fold_calls = list(prepare.declared_calls(fold_registry))
    assert fold_calls == [
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 1, "mean", 1, False), {}),
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 4, "mean", 1, False), {}),
        (glp.glp_steer_write_kernel, (HIDDEN, 1, 1, False), {}),
        (glp.glp_steer_write_kernel, (HIDDEN, 4, 1, False), {}),
    ]

    v4_registry = JitWarmupRegistry(vllm_config=None)
    with v4_registry.activate():
        glp.declare(
            STREAMS,
            HIDDEN,
            (1, 4),
            stream_convention="concat",
            rank=2,
            clamp_relu=True,
            include_write=False,
        )
    v4_calls = list(prepare.declared_calls(v4_registry))
    assert v4_calls == [
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 1, "concat", 2, True), {}),
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 4, "concat", 2, True), {}),
    ]

    v4_fold_registry = JitWarmupRegistry(vllm_config=None)
    with v4_fold_registry.activate():
        glp.declare(
            STREAMS,
            HIDDEN,
            (1, 3),
            stream_convention="mean",
            rank=2,
            clamp_relu=True,
            include_write=True,
        )
    v4_fold_calls = list(prepare.declared_calls(v4_fold_registry))
    assert v4_fold_calls == [
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 1, "mean", 2, True), {}),
        (glp.glp_steer_kernel, (STREAMS, HIDDEN, 3, "mean", 2, True), {}),
        (glp.glp_steer_write_kernel, (HIDDEN, 1, 2, True), {}),
        (glp.glp_steer_write_kernel, (HIDDEN, 3, 2, True), {}),
    ]


# GLP v2/v4: rank-k, ReLU half-space clamp, stream conventions, oblique probes & biases.


def _orthonormal_and_oblique(rank: int, width: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    raw = torch.randn(rank, width, generator=gen, device="cuda", dtype=torch.float64)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    v = q.T  # [rank, width], V @ V.T == I
    # Construct a non-trivial biorthogonal read probe W = V + U_perp with W @ V.T == I.
    noise = torch.randn(rank, width, generator=gen, device="cuda", dtype=torch.float64)
    noise = noise - (noise @ v.T) @ v
    noise = noise / noise.norm(dim=-1, keepdim=True) * 0.75
    w = v + noise
    assert float((w @ v.T - torch.eye(rank, device="cuda", dtype=torch.float64)).abs().max()) < 1e-12
    return v.float(), w.float()


def _fp64_v4(
    streams: torch.Tensor,
    direction: torch.Tensor,
    probe: torch.Tensor,
    bias: torch.Tensor,
    alphas: torch.Tensor,
    *,
    stream_convention: str,
    clamp_relu: bool,
) -> torch.Tensor:
    h = streams.double()  # [T, S, H]
    v = direction.double()  # [k, W]
    w = probe.double()  # [k, W]
    b = bias.double()  # [k]
    a = alphas.double()  # [k]
    if stream_convention == "per_stream":
        coef = torch.einsum("tsh,kh->tsk", h, w) - b
        if clamp_relu:
            coef = coef.clamp_min(0.0)
        delta = torch.einsum("tsk,k,kh->tsh", coef, a, v)
        return h - delta
    if stream_convention == "mean":
        h_mean = h.mean(dim=1)  # [T, H]
        coef = (h_mean @ w.T) - b  # [T, k]
        if clamp_relu:
            coef = coef.clamp_min(0.0)
        delta = (coef * a) @ v  # [T, H]
        return h - delta.unsqueeze(1)
    if stream_convention == "single":
        h0 = h[:, 0, :]  # [T, H]
        coef = (h0 @ w.T) - b  # [T, k]
        if clamp_relu:
            coef = coef.clamp_min(0.0)
        delta = (coef * a) @ v  # [T, H]
        out = h.clone()
        out[:, 0, :] = h0 - delta
        return out
    if stream_convention == "concat":
        t_len, s_len, h_len = h.shape
        h_flat = h.reshape(t_len, s_len * h_len)
        coef = (h_flat @ w.T) - b  # [T, k]
        if clamp_relu:
            coef = coef.clamp_min(0.0)
        delta = ((coef * a) @ v).reshape(t_len, s_len, h_len)
        return h - delta
    raise ValueError(stream_convention)


def _fp64_write_v4(
    write: torch.Tensor,
    direction: torch.Tensor,
    probe: torch.Tensor,
    bias: torch.Tensor,
    alphas: torch.Tensor,
    *,
    clamp_relu: bool,
) -> torch.Tensor:
    h = write.double()
    v = direction.double()
    w = probe.double()
    b = bias.double()
    a = alphas.double()
    coef = (h @ w.T) - b
    if clamp_relu:
        coef = coef.clamp_min(0.0)
    return h - (coef * a) @ v


@pytest.mark.parametrize("stream_convention", ["per_stream", "mean", "single", "concat"])
@pytest.mark.parametrize("rank", [1, 2, 4])
@pytest.mark.parametrize("clamp_relu", [False, True])
def test_v4_oblique_rank_k_clamp_and_stream_conventions_match_fp64(
    stream_convention, rank, clamp_relu
):
    tokens = 64
    parts, residual, post, comb, _ = _inputs(tokens, seed=rank * 31 + (1 if clamp_relu else 0))
    rows = _marks(tokens, seed=rank * 17)
    width = STREAMS * HIDDEN if stream_convention == "concat" else HIDDEN
    direction, probe = _orthonormal_and_oblique(rank, width, seed=rank * 101)
    bias = torch.linspace(-0.8, 0.9, rank, device="cuda", dtype=torch.float32)
    alphas = torch.linspace(0.65, 1.85, rank, device="cuda", dtype=torch.float32)

    steered, post2, comb2 = residual.clone(), post.clone(), comb.clone()
    glp.glp_steer(
        parts,
        steered,
        post2,
        comb2,
        rows,
        direction,
        alphas,
        probe=probe,
        bias=bias,
        stream_convention=stream_convention,
        clamp_relu=clamp_relu,
    )
    marked = rows.bool()
    kept = ~marked
    # Unmarked rows are strictly bit-identical.
    for before, after in ((residual, steered), (post, post2), (comb, comb2)):
        assert torch.equal(_bits(after)[kept], _bits(before)[kept])

    folded = _fold(parts, residual, post, comb)
    exact = _fp64_v4(
        folded,
        direction,
        probe,
        bias,
        alphas,
        stream_convention=stream_convention,
        clamp_relu=clamp_relu,
    )
    # 1 BF16 rounding + bounded FP32 accumulation error over rank directions.
    tol = _ulp(exact[marked]) + rank * (2.0**-21)
    assert ((steered[marked].double() - exact[marked]).abs() <= tol).all()

    # Next fold gives the steered streams back exactly.
    assert torch.equal(_fold(parts, steered, post2, comb2)[marked], steered[marked])

    # For `single`, streams 1..S-1 must remain strictly bit-identical to the unsteered fold.
    if stream_convention == "single":
        assert torch.equal(_bits(steered[marked, 1:]), _bits(folded[marked, 1:]))


def test_relu_negative_half_space_is_bit_identical_to_unsteered_fold():
    tokens = 32
    parts, residual, post, comb, direction = _inputs(tokens, seed=77)
    rows = torch.ones(tokens, dtype=torch.int32, device="cuda")
    folded = _fold(parts, residual, post, comb)
    # Large positive bias forces (h . d - bias) < 0 on every token & stream.
    bias = torch.tensor([1e4], device="cuda", dtype=torch.float32)
    alphas = torch.tensor([2.5], device="cuda", dtype=torch.float32)
    for conv in ("per_stream", "mean", "single"):
        steered, post2, comb2 = residual.clone(), post.clone(), comb.clone()
        glp.glp_steer(
            parts,
            steered,
            post2,
            comb2,
            rows,
            direction,
            alphas,
            bias=bias,
            stream_convention=conv,
            clamp_relu=True,
        )
        assert torch.equal(_bits(steered), _bits(folded)), conv


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("clamp_relu", [False, True])
def test_v4_oblique_companion_write_matches_fp64(world, rank, clamp_relu):
    tokens = 64
    parts, _, _, _, _ = _inputs(tokens, world=world, seed=world * 19 + rank)
    rows = _marks(tokens, seed=world * 23 + rank)
    direction, probe = _orthonormal_and_oblique(rank, HIDDEN, seed=rank * 53 + world)
    bias = torch.linspace(-0.5, 0.7, rank, device="cuda", dtype=torch.float32)
    alphas = torch.linspace(0.8, 1.5, rank, device="cuda", dtype=torch.float32)

    steered = parts.clone()
    glp.glp_steer_write(
        steered,
        rows,
        direction,
        alphas,
        probe=probe,
        bias=bias,
        clamp_relu=clamp_relu,
    )
    marked = rows.bool()
    kept = ~marked
    assert torch.equal(_bits(steered[:, kept]), _bits(parts[:, kept]))
    if world > 1:
        assert torch.equal(
            steered[1:, marked], torch.zeros_like(steered[1:, marked])
        )
    exact = _fp64_write_v4(
        _write(parts), direction, probe, bias, alphas, clamp_relu=clamp_relu
    )[marked]
    reduced = _write(steered)[marked]
    assert ((reduced.double() - exact).abs() <= _ulp(exact) + rank * (2.0**-21)).all()


def test_v4_concat_rank2_oblique_relu_is_batch_independent():
    tokens = 96
    parts, residual, post, comb, _ = _inputs(tokens, seed=314)
    direction, probe = _orthonormal_and_oblique(2, STREAMS * HIDDEN, seed=271)
    bias = torch.tensor([0.2, -0.3], device="cuda", dtype=torch.float32)
    alphas = torch.tensor([1.35, 0.7], device="cuda", dtype=torch.float32)
    every = torch.ones(tokens, dtype=torch.int32, device="cuda")

    full, p_full, c_full = residual.clone(), post.clone(), comb.clone()
    glp.glp_steer(
        parts,
        full,
        p_full,
        c_full,
        every,
        direction,
        alphas,
        probe=probe,
        bias=bias,
        stream_convention="concat",
        clamp_relu=True,
    )
    for sub in (1, 7, 45):
        out, p_sub, c_sub = (
            residual[:sub].clone(),
            post[:sub].clone(),
            comb[:sub].clone(),
        )
        glp.glp_steer(
            parts[:, :sub],
            out,
            p_sub,
            c_sub,
            every[:sub],
            direction,
            alphas,
            probe=probe,
            bias=bias,
            stream_convention="concat",
            clamp_relu=True,
        )
        assert torch.equal(_bits(out), _bits(full[:sub])), sub


# The step's row marks.


def _host_marks(starts: list[int], idx: list[int], marks: list[int], rows: int):
    out = [0] * rows
    for r, state in enumerate(idx):
        for t in range(starts[r], starts[r + 1]):
            out[t] = marks[state]
    return out


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_rows_take_their_requests_marks_and_padding_none(idx_dtype):
    # Three requests in states 4, 0 and 2 (marked 1, 0, 1), then graph padding.
    starts, idx, marks = [0, 3, 4, 10], [4, 0, 2], [0, 0, 1, 0, 1, 0]
    rows = torch.full((16,), 7, dtype=torch.int32, device="cuda")
    glp_rows.mark_rows(
        rows,
        torch.tensor(idx, dtype=idx_dtype, device="cuda"),
        torch.tensor(starts, dtype=torch.int32, device="cuda"),
        torch.tensor(marks, dtype=torch.int32, device="cuda"),
    )
    assert rows.tolist() == _host_marks(starts, idx, marks, 16)


def test_no_requests_mark_no_row():
    rows = torch.ones(8, dtype=torch.int32, device="cuda")
    glp_rows.mark_rows(
        rows,
        torch.zeros(0, dtype=torch.int64, device="cuda"),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        torch.ones(4, dtype=torch.int32, device="cuda"),
    )
    assert rows.tolist() == [0] * 8


def test_query_bounds_must_cover_the_requests():
    with pytest.raises(ValueError, match="query bounds"):
        glp_rows.mark_rows(
            torch.zeros(4, dtype=torch.int32, device="cuda"),
            torch.zeros(2, dtype=torch.int64, device="cuda"),
            torch.zeros(2, dtype=torch.int32, device="cuda"),
            torch.zeros(4, dtype=torch.int32, device="cuda"),
        )
