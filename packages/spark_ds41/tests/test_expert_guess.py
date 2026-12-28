# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guesses of the experts the next layer needs: how likely each is (C, no GPU), and the
corrected router scores they come from (GPU)."""

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def reader():
    from spark_ds41.expert_slots import _native

    try:
        return _native.load()
    except RuntimeError as error:
        pytest.skip(str(error))


EXPERTS, RANKS, TOPK = 384, 8, 6


class _Layer:
    """One layer's guess and routes as the slot cache hands them over."""

    def __init__(self, rows):
        self.experts = np.zeros((rows, RANKS), dtype=np.int32)
        self.scores = np.zeros((rows, RANKS), dtype=np.float32)
        self.slots = np.full(EXPERTS, -1, dtype=np.int32)

    def ask(self, reader, model, layer, tick, live=None, least=0.0):
        rows = len(self.experts)
        live = (1 << rows) - 1 if live is None else live
        experts, chances = reader.guess_experts(
            model, layer, tick, self.experts.ctypes.data, self.scores.ctypes.data, rows, RANKS, TOPK,
            live & (2**64 - 1), live >> 64, self.slots.ctypes.data, EXPERTS, least,
        )
        return np.frombuffer(experts, np.int32), np.frombuffer(chances, np.float32)


def _learn(reader, model, layer, tick, routes):
    routes = np.ascontiguousarray(routes)
    return reader.learn_guess(
        model, layer, tick, routes.ctypes.data, int(routes.dtype == np.int64), *routes.shape
    )


def _draw(rng, layer):
    """Falling scores, and which of the experts the row really uses: surer far from the border."""
    rows = len(layer.experts)
    for row in range(rows):
        layer.experts[row] = rng.choice(EXPERTS, RANKS, replace=False)
    layer.scores[:] = np.sort(rng.gamma(2.0, 0.08, (rows, RANKS)), axis=1)[:, ::-1]


def test_chances_match_how_often_the_experts_are_needed(reader):
    rng, model = np.random.default_rng(3), reader.open_guess(3)
    offset = (-1.0, 0.0, 1.0)  # a layer can be harder to guess than another
    said, used = [], []
    for step in range(6000):
        at, layer = step % 3, _Layer(4)
        _draw(rng, layer)
        border = layer.scores[:, 5:7].mean(1, keepdims=True)
        truth = 1 / (1 + np.exp(-(9.0 * (layer.scores - border) - 0.3 + offset[at])))
        hit = rng.random(truth.shape) < truth
        experts, chances = layer.ask(reader, model, at, step)
        assert np.all(np.diff(chances) <= 0)
        routes = np.where(hit, layer.experts, EXPERTS + 7).astype(np.int64)
        if step >= 3000:
            needed = set(layer.experts[hit].tolist())
            said.extend(chances.tolist())
            used.extend(e in needed for e in experts.tolist())
        assert _learn(reader, model, at, step + 1, routes) == layer.experts.size
    said, used = np.array(said), np.array(used)
    for low in np.arange(0.1, 0.9, 0.1):
        here = (said >= low) & (said < low + 0.1)
        assert here.sum() > 500
        assert abs(said[here].mean() - used[here].mean()) < 0.05, low
    judged, right, expected = reader.guess_stats(model)
    assert judged == 6000 * 32 and abs(right - expected) < 0.02 * judged


def test_only_live_rows_and_experts_not_in_memory_are_named(reader):
    rng, model = np.random.default_rng(4), reader.open_guess(2)
    layer = _Layer(100)
    _draw(rng, layer)
    layer.experts %= 200
    layer.slots[::2] = 5
    live_rows = [0, 3, 63, 64, 99]
    live = sum(1 << row for row in live_rows)
    experts, chances = layer.ask(reader, model, 1, 10, live)
    want = {int(e) for row in live_rows for e in layer.experts[row] if e % 2}
    assert set(experts.tolist()) == want and len(experts) == len(want)
    limited, _ = layer.ask(reader, model, 1, 10, live, least=float(chances[4]))
    assert limited.tolist() == experts[: len(limited)].tolist() and 5 <= len(limited) < len(want)


def test_an_expert_two_rows_want_is_likelier(reader):
    model, layer = reader.open_guess(1), _Layer(2)
    layer.experts[:] = [np.arange(8), np.arange(8, 16)]
    layer.scores[:] = np.linspace(1.0, 0.3, RANKS)
    alone = dict(zip(*(a.tolist() for a in layer.ask(reader, model, 0, 1))))
    layer.experts[1] = np.arange(8)
    both = dict(zip(*(a.tolist() for a in layer.ask(reader, model, 0, 1))))
    for expert in range(8):
        assert both[expert] == pytest.approx(1 - (1 - alone[expert]) ** 2, abs=1e-3)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_a_guess_is_judged_once_and_only_by_the_next_call_of_its_layer(reader, dtype):
    rng, model = np.random.default_rng(5), reader.open_guess(4)
    layer = _Layer(3)
    _draw(rng, layer)
    routes = layer.experts[:, :TOPK].astype(dtype)
    layer.ask(reader, model, 2, 10)
    assert _learn(reader, model, 1, 11, routes) == 0  # another layer
    layer.ask(reader, model, 2, 10)
    assert _learn(reader, model, 2, 50, routes) == 0  # a later step
    layer.ask(reader, model, 2, 10)
    routes[1] = -1  # this row pads the batch
    assert _learn(reader, model, 2, 11, routes) == 2 * RANKS
    assert _learn(reader, model, 2, 11, routes) == 0
    assert reader.guess_stats(model)[:2] == (2 * RANKS, 2 * TOPK)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [1, 5, 24])
def test_corrected_scores_and_their_order(dtype, rows):
    from spark_ds41.tilelang import expert_offload

    torch.manual_seed(rows)
    logits = (4 * torch.randn(rows, EXPERTS, device="cuda")).to(dtype)
    bias, shift = torch.randn(EXPERTS, device="cuda") / 4, torch.randn(EXPERTS, device="cuda")
    raw = torch.full((32, EXPERTS), -7.0, device="cuda")
    experts = torch.full((32, RANKS), -7, dtype=torch.int32, device="cuda")
    scores = torch.full((32, RANKS), -7.0, device="cuda")
    expert_offload.router_lookahead_topk(logits, bias, shift, raw, experts, scores, RANKS)
    want = torch.sqrt(torch.nn.functional.softplus(logits.float() + shift)) + bias
    values, order = want.topk(RANKS)
    assert torch.equal(experts[:rows].long(), order)
    assert torch.allclose(scores[:rows], values, atol=1e-5)
    assert torch.equal(raw[:rows], logits.float())
    assert (raw[rows:] == -7).all() and (experts[rows:] == -7).all() and (scores[rows:] == -7).all()


@cuda
@pytest.mark.parametrize("shards", [2, 4])
def test_the_correction_moves_by_the_mean_error_of_the_routed_rows(shards):
    from spark_ds41.tilelang import expert_offload

    torch.manual_seed(shards)
    partials = torch.randn(shards, 5, EXPERTS, device="cuda")
    raw, shift = torch.randn(32, EXPERTS, device="cuda"), torch.randn(EXPERTS, device="cuda")
    routes = torch.randint(0, EXPERTS, (5, TOPK), device="cuda")
    routes[3] = -1
    live = torch.tensor([0, 1, 2, 4], device="cuda")
    want = shift + 0.3 * ((partials.sum(0) - raw[:5])[live].mean(0) - shift)
    before = shift.clone()
    expert_offload.router_guess_shift(partials, raw, routes, shift, 5, 0.3)
    assert torch.allclose(shift, want, atol=1e-5)
    want = before + 0.3 * ((partials.sum(0) - raw[:5])[:2].mean(0) - before)
    expert_offload.router_guess_shift(partials, raw, routes, before, 2, 0.3)  # two rows guessed
    assert torch.allclose(before, want, atol=1e-5)
    kept = shift.clone()
    routes[:] = -1  # nothing routed, or not a number: nothing learned
    expert_offload.router_guess_shift(partials, raw, routes, shift, 5, 0.3)
    assert torch.equal(shift, kept)
    routes[:] = 1
    partials[0, 0, 7] = torch.nan
    expert_offload.router_guess_shift(partials, raw, routes, shift, 5, 0.3)
    assert shift.isfinite().all() and shift[7] == kept[7] and not torch.equal(shift, kept)


@cuda
def test_a_predictor_learns_a_constant_error_of_its_layer():
    from spark_ds41.expert_slots.cache import RouterLookaheadPredictor

    torch.manual_seed(1)
    hidden = 256
    gate = torch.randn(EXPERTS, hidden, device="cuda", dtype=torch.bfloat16) / 8
    error = torch.randn(EXPERTS, device="cuda")
    predictor = RouterLookaheadPredictor(gate, torch.zeros(EXPERTS, device="cuda"), top_k=TOPK, max_rows=32)
    right = []
    for _ in range(20):
        x = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16)
        real = torch.nn.functional.linear(x, gate).float() + error
        routes = torch.sqrt(torch.nn.functional.softplus(real)).topk(TOPK).indices
        assert predictor.enqueue_captured_gpu(x) == 4
        torch.cuda.synchronize()
        named = predictor._pinned_topk_np[:4, :TOPK]
        right.append(np.mean([np.isin(a, b).mean() for a, b in zip(named, routes.cpu().numpy())]))
        predictor.learn_captured_gpu(torch.stack([real / 2, real / 2]), routes, predictor.take_guessed_rows())
        assert predictor.take_guessed_rows() == 0
    assert np.mean(right[-5:]) > 0.97 > np.mean(right[:1])
    assert torch.allclose(predictor.shift, error, atol=0.05)
