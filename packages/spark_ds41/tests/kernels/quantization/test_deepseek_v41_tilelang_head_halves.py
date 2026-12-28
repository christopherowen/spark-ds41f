# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The whole head's screening copy as two halves of 4 bits: certified bounds, and the bits of the full head."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from spark_ds41.sampling.tilelang_sampling import coupled_shard_pair_and_topk  # noqa: E402
from spark_ds41.tilelang import vocab as V  # noqa: E402
from spark_ds41.tilelang import vocab_halves as H  # noqa: E402

DEVICE = "cuda"
HALF = H.HALF
ROWS = (1, 2, 6, 16, 17, 32, 33, 48, 64, 65, 100, 127)


def _head(n, k, seed):
    """Head-like rows with values outside any exponent window, equal rows and a row of zeros."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    weight = (torch.randn(n, k, generator=generator, device=DEVICE) * 0.02).bfloat16()
    picks = torch.randint(0, weight.numel(), (24,), generator=generator, device=DEVICE)
    weight.view(-1)[picks[:16]] = -1.5e-7
    weight.view(-1)[picks[16:]] = 2.5
    weight[77] = 0.0
    weight[n // 2] = weight[5]
    weight[n - 3] = weight[5]
    return weight


def _layer(weight, halves=True):
    packed = V.pack_bf16_weight(weight.clone())
    layer = SimpleNamespace(
        weight=packed.values,
        weight_exception_rows=packed.exception_rows,
        weight_exception_entries=packed.exception_entries,
        weight_row_offsets=packed.row_offsets,
        packed_bf16_in_features=weight.shape[1],
        packed_bf16_exponent_base=packed.exponent_base,
        tilelang_vocab_dtype=torch.float32,
        tilelang_head_halves=halves,
    )
    V.prepare_packed_head(layer, torch.float32)
    return layer


def _values(table, scale):
    """The weights a table of codes stands for, in FP64."""
    n, half = table.shape
    grouped = table.view(n, half // HALF, 1, HALF)
    codes = torch.cat((grouped & 15, grouped >> 4), dim=2).reshape(n, half * 2)
    return (2 * codes.double() - 15) / 32 * scale.double()[:, None]


def _along(halves):
    """What the middle table stands for, along the directions and as weights, in FP64."""
    along = _values(halves.mid, halves.scale_mid)
    return along, along @ H._orthonormal(halves.directions.shape[1], along.device).T


def _bits(t):
    return t.contiguous().view(torch.int32)


def _dense(layer, x, vocab, vocab_start, top_k, cut=None):
    """The best pairs of the full-precision logits, first index first on a tie."""
    logits = V.project_head(layer, x)[:, :vocab].double()
    if cut is not None:
        held = cut >= 0
        logits[torch.arange(len(x), device=DEVICE)[held], cut[held].long()] = -float("inf")
    order = torch.sort(logits, dim=1, descending=True, stable=True)
    return order.values[:, :top_k].float(), (order.indices[:, :top_k] + vocab_start).float()


def _within(rest, halves):
    """Every row's true norms in the bound's groups, from exactly orthonormal directions."""
    basis = H._orthonormal(rest.shape[1], rest.device)
    inside = (rest @ basis).square()
    parts = [inside[:, a:z].sum(1) for a, z in zip((0, *H.GROUP_ENDS), H.GROUP_ENDS)]
    parts.append((rest.square().sum(1) - inside[:, : H.GROUP_ENDS[-1]].sum(1)).clamp_min(0))
    return torch.stack(parts, dim=1).sqrt()


@pytest.mark.parametrize("k", [512, 5120])
def test_both_bounds_hold_for_every_row(k):
    n = 1000
    weight = _head(n, k, seed=1)
    weight[11, 0] = float("inf")
    weight[12, 0] = float("nan")
    layer = _layer(weight)
    halves = H.ensure(layer)
    whole = weight.double()
    fine = torch.isfinite(whole).all(dim=1)
    first = whole - _values(H.rows_of_hi(halves), halves.scale_hi)
    second = first - _values(halves.lo, halves.scale_lo)
    assert (_within(first, halves) <= halves.row_bound.double())[fine].all()
    assert (_within(second, halves) <= halves.row_bound.double() - halves.row_drop.double())[fine].all()
    between = first - _along(halves)[1]
    assert (_within(between, halves) <= halves.row_bound.double() - halves.mid_drop.double())[fine].all()
    assert torch.isinf(halves.row_bound[~fine]).all() and int((~fine).sum()) == 2
    # As tight as on the real head (0.109 and 0.027 of a row's norm): a loose table would still be exact, but useless.
    norm = torch.linalg.vector_norm(whole, dim=1)
    usual = fine & (weight.float().abs().amax(1) < 1) & (norm > 0)
    tight = [(torch.linalg.vector_norm(rest, dim=1) / norm)[usual].mean().item() for rest in (first, second)]
    assert tight[0] < 0.13 and tight[1] < 0.04, tight


def test_the_inputs_norms_are_upper_bounds():
    layer = _layer(_head(256, 5120, seed=2))
    halves = H.ensure(layer)
    basis = H._orthonormal(5120, halves.hi.device)
    assert torch.linalg.matrix_norm(basis.T @ basis - torch.eye(H.DIRECTIONS, dtype=torch.float64, device=DEVICE), ord=2) < 1e-10
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    x = torch.randn(100, 5120, generator=generator, device=DEVICE)
    x[:40] = x[:40] @ basis[:, :64].float() @ basis[:, :64].float().T  # nothing outside the directions
    x[40:50] -= x[40:50] @ basis.float() @ basis.float().T  # nothing inside
    x[50] = 0.0
    x = x.bfloat16()
    V.project_head_greedy_pairs(layer, x)
    true = _within(x.double(), halves)
    bound = layer._tilelang_vocab_halves_scratch.x_norms[: len(x)].double()
    assert (true <= bound).all()
    size = torch.linalg.vector_norm(x.double(), dim=1, keepdim=True)
    assert ((bound - true) <= 0.1 * size + 1e-9).all() and ((bound - true)[50:] <= 0.004 * size[50:] + 1e-9).all()


def test_scores_with_the_middle_table_are_upper_bounds():
    """With the inputs' rounded products and rounded norms, as the kernels use them."""
    n, k = 4096, 5120
    weight = _head(n, k, seed=31)
    layer = _layer(weight)
    halves = H.ensure(layer)
    basis = H._orthonormal(k, DEVICE).float()
    x = torch.randn(100, k, device=DEVICE) * 0.5
    x[:50] = x[:50] @ basis @ basis.T + 0.1 * x[:50]  # mostly along the directions, as served inputs are
    x = x.bfloat16()
    V.project_head_greedy_pairs(layer, x)
    step = layer._tilelang_vocab_halves_scratch
    projected, norms = step.projected[: len(x)].double(), step.x_norms[: len(x)].double()
    size = torch.linalg.vector_norm(x.double(), dim=1, keepdim=True)
    assert ((projected - x.double() @ basis.double()).abs() <= 0.006 * size).all()
    coarse = x.double() @ _values(H.rows_of_hi(halves), halves.scale_hi).T + projected @ _along(halves)[0].T
    slack = norms @ (halves.row_bound - halves.mid_drop).double().T
    assert (x.double() @ weight.double().T <= coarse + slack).all()


@pytest.fixture(params=["two passes", "middle pass", "one pass", "as served"])
def way(request, monkeypatch):
    if request.param != "as served":
        monkeypatch.setattr(H, "in_one_pass", lambda rows, top_k: request.param == "one pass")
        monkeypatch.setattr(H, "has_middle", lambda rows: request.param == "middle pass")


@pytest.mark.parametrize("n,k", [(1000, 512), (4096, 5120), (129280, 5120)])
def test_greedy_pairs_have_the_bits_of_the_full_head(n, k, way):
    weight = _head(n, k, seed=n)
    weight[200] = weight[5]
    weight[200, 0] = (weight[200, 0].float() + 1e-4).bfloat16()
    layer, eight = _layer(weight), _layer(weight, halves=False)
    generator = torch.Generator(device=DEVICE).manual_seed(n + 1)
    x = (torch.randn(127, k, generator=generator, device=DEVICE) * 0.5).bfloat16()
    x[0] = 0.0
    x[2] = weight[200] * 30  # against its near and equal copies
    x[3] = weight[77 + 1] * 30
    x[5:40] += weight[300:335] * 12  # a clear winner, as in served steps
    whole = n > 100_000
    for rows in (6, 17, 100) if whole else ROWS:
        part = x[:rows].contiguous()
        for vocab, start in ((n - 37, 32320),) if whole else ((n, 0), (n - 37, 32320)):
            values, indices = _dense(layer, part, vocab, start, 4)
            pairs = V.project_head_greedy_pairs(layer, part, vocab=vocab, vocab_start=start)
            old = V.project_head_greedy_pairs(eight, part, vocab=vocab, vocab_start=start)
            assert torch.equal(_bits(pairs[:, :2]), _bits(old[:, :2])), (rows, vocab)
            assert torch.equal(pairs[:, 0], values[:, 0]) and torch.equal(pairs[:, 1], indices[:, 0]), (rows, vocab)
            pairs, best = V.project_head_greedy_pairs(layer, part, vocab=vocab, vocab_start=start, top_k=4)
            assert torch.equal(best[:, :4], values) and torch.equal(best[:, 4:], indices), (rows, vocab)
        cut = V.project_head_greedy_pairs(layer, part)[:, 1].int().contiguous()
        values, indices = _dense(layer, part, n, 0, 1, cut)
        pairs = V.project_head_greedy_pairs(layer, part, cut_cols=cut)
        assert torch.equal(pairs[:, 0], values[:, 0]) and torch.equal(pairs[:, 1], indices[:, 0]), rows


def test_a_row_of_nan_matches_the_8_bit_copy(way):
    weight = _head(1000, 1024, seed=4)
    weight[31, 3] = float("inf")
    layer, eight = _layer(weight), _layer(weight, halves=False)
    x = (torch.randn(3, 1024, device=DEVICE) * 0.5).bfloat16()
    x[1, 13] = float("nan")
    new, old = (V.project_head_greedy_pairs(one, x)[:, :2].clone() for one in (layer, eight))
    assert torch.equal(_bits(new), _bits(old))


def test_the_first_pass_scores_are_those_of_its_tables(way, monkeypatch):
    """Every upper bound the kernels write is the tables' score plus the bound: a kernel that misreads a table would still
    find the right tokens, because nearly every row would then be read in full."""
    n, k = 4096, 5120
    weight = _head(n, k, seed=21)
    layer = _layer(weight)
    table = H.ensure(layer)
    coarse = _values(H.rows_of_hi(table), table.scale_hi)
    both = coarse + _values(table.lo, table.scale_lo)
    x = (torch.randn(100, k, device=DEVICE) * 0.5).bfloat16()
    served, wrote = H.first_pass, []

    def first_pass(layer, kernel, x, x_norm, cut, vals, idxs, most, u_buf, *rest, **more):
        served(layer, kernel, x, x_norm, cut, vals, idxs, most, u_buf, *rest, **more)
        wrote.append(u_buf.double())  # the next kernels mark the candidates in it and write full scores over it

    monkeypatch.setattr(H, "first_pass", first_pass)
    for rows in (1, 6, 16, 17, 32, 33, 64, 65, 100):
        for top_k in (1, 4):
            part = x[:rows].contiguous()
            V.project_head_greedy_pairs(layer, part, top_k=top_k)
            one_pass = H.in_one_pass(rows, top_k)
            values, bound = (both, table.row_bound_both) if one_pass else (coarse, table.row_bound)
            norms = H._buffers(layer, part).x_norms.double()
            want = part.double() @ values.double().T + norms @ bound.double().T
            off = (wrote.pop() - want).abs().max()
            assert off < 2e-3, (rows, top_k, off)


@pytest.mark.parametrize("which", ["first", "middle", "second"])
def test_rows_that_sit_right_at_the_bound(which, way):
    """The winner's coarse score is as far below its true score as the bound allows, and a rival that the
    coarse table shows in full comes within a hair of it, just below or just above."""
    n, k, rows = 2048, 5120, 16
    weight = _head(n, k, seed=9)
    halves = H.ensure(_layer(weight))
    picks = torch.arange(400, 400 + rows, device=DEVICE)
    rest = weight.double() - _values(H.rows_of_hi(halves), halves.scale_hi)
    if which == "second":
        rest = rest - _values(halves.lo, halves.scale_lo)
    if which == "middle":
        rest = rest - _along(halves)[1]
    # Inputs along what the table leaves over of one row: Cauchy-Schwarz is then an equality.
    x = (rest[picks] / torch.linalg.vector_norm(rest[picks], dim=1, keepdim=True) * 40).bfloat16()
    for above in (False, True):
        for hair in (3e-3, 3e-4, 3e-5, 0.0):
            trial = weight.clone()
            score = (x.double() * weight[picks].double()).sum(1)
            size = (x.double() ** 2).sum(1)
            factor = score * (1 + hair if above else 1 - hair) / size
            trial[picks + 600] = (x.double() * factor[:, None]).bfloat16()
            layer = _layer(trial)
            table = H.ensure(layer)
            coarse, bound = _values(H.rows_of_hi(table), table.scale_hi)[picks], table.row_bound[picks].double()
            if which == "second":
                coarse = coarse + _values(table.lo, table.scale_lo)[picks]
                bound = bound - table.row_drop[picks].double()
            if which == "middle":
                coarse = coarse + _along(table)[1][picks]
                bound = bound - table.mid_drop[picks].double()
            tight = (score - (x.double() * coarse).sum(1)) / (_within(x.double(), table) * bound).sum(1)
            assert (tight > (0.99 if which == "first" else 0.8)).all(), tight.min()
            for width in (1, 6, rows):
                part = x[:width].contiguous()
                values, indices = _dense(layer, part, n, 0, 4)
                pairs, best = V.project_head_greedy_pairs(layer, part, top_k=4)
                one = V.project_head_greedy_pairs(layer, part)
                assert torch.equal(best[:, :4], values) and torch.equal(best[:, 4:], indices)
                assert torch.equal(one[:, 0], values[:, 0]) and torch.equal(one[:, 1], indices[:, 0])


def test_sampled_pairs_have_the_bits_of_the_full_head(way):
    n, k = 4096, 5120
    weight = _head(n, k, seed=12)
    layer, eight = _layer(weight), _layer(weight, halves=False)
    temperature = torch.tensor([0.0, 0.7, 1.0, 1.6], device=DEVICE)
    seeds = torch.tensor([101, 20202, 99991, 7], dtype=torch.int64, device=DEVICE)
    x = (torch.randn(64, k, device=DEVICE) * 0.5).bfloat16()
    x[8:40] += weight[300:332] * 12
    for rows in (1, 6, 16, 17, 32, 33, 64):
        part = x[:rows].contiguous()
        slots = torch.arange(rows, device=DEVICE) % 4
        pos = torch.arange(10, 10 + rows, device=DEVICE)
        state = dict(expanded_idx_mapping=slots, temperature=temperature, seeds=seeds, pos=pos)
        full = coupled_shard_pair_and_topk(V.project_head(layer, part), n, 1000, slots, temperature, seeds, pos)
        new = V.project_head_coupled_pairs(layer, part, vocab=n, vocab_start=1000, **state).clone()
        old = V.project_head_coupled_pairs(eight, part, vocab=n, vocab_start=1000, **state).clone()
        assert torch.equal(new[:, :2], full[:, :2]), rows
        assert torch.equal(_bits(new[:, :2]), _bits(old[:, :2])), rows
        new, old = (V.project_head_coupled_pairs(one, part, vocab=n, vocab_start=1000, top_k=4, **state)[1].clone() for one in (layer, eight))
        assert torch.equal(_bits(new), _bits(old)), rows
