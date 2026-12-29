"""The recorder of ``names_ahead``: a dry run leaves no trace, its names are what the partial sum gives, and its own check sees a fault.

A small made-up model stands for the engine: per layer a piece (mixing, a cache row, routing) and a call that runs the
experts. The pieces reuse each other's memory, as those of a captured graph do, so a dry run destroys what is live
unless it is put back. On a GPU the same model runs through real captures as well.
"""

import pickle
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41 import names_ahead

LAYERS, EXPERTS, WIDTH, ROWS = 40, 32, 48, 5


class Guess:
    """The look-ahead: it learns in the piece of the next layer, so a repetition would teach it twice."""

    raw = None

    def __init__(self, device):
        self.shift = torch.zeros(EXPERTS, device=device)
        self._pinned_topk_host = torch.zeros((ROWS, 8), dtype=torch.int32)
        self._pinned_score_host = torch.zeros((ROWS, 8))


class Plan:
    def run(self, x, topk_ids, topk_weights, weights, output, *, workspace, shared, expert_to_slot, wait_w2):
        held = (expert_to_slot[topk_ids] >= 0) * topk_weights
        output.copy_(shared() + torch.einsum("rkw,rk->rw", torch.tanh(x[:, None] * weights[topk_ids]), held))


class Slots:
    nowait_decode = False

    def __init__(self, model, k, held):
        self.model, self.view_id = model, k
        g = torch.Generator().manual_seed(1000 + k)
        self.weights = torch.randn((EXPERTS, WIDTH), generator=g).to(model.device)
        self.expert_to_slot_np = np.where(held, 0, -1).astype(np.int32)
        self.expert_to_slot_gpu = torch.from_numpy(self.expert_to_slot_np.copy()).to(model.device)

    def run(self, plan, x, topk_ids, topk_weights, output, workspace, shared):
        names_ahead._sync()
        routes = self.model.pool._topk_stage_i64_host.numpy()
        assert (routes == topk_ids.cpu().numpy()).all()  # the shared memory holds this layer's routes again
        missing = np.unique(routes[self.expert_to_slot_np[routes] < 0])
        names_ahead.layer(self, routes, missing, 0)
        everything = torch.zeros_like(self.expert_to_slot_gpu)
        plan.run(x, topk_ids, topk_weights, self.weights, output, workspace=workspace, shared=shared, expert_to_slot=everything, wait_w2=None)


class Model:
    def __init__(self, device="cpu", held=None, layers=LAYERS):
        self.device, self.layers = torch.device(device), layers
        g = torch.Generator().manual_seed(3)
        self.start = torch.randn((ROWS, WIDTH), generator=g).to(device)
        self.mix = (torch.randn((WIDTH, WIDTH), generator=g) / WIDTH**0.5).to(device)
        self.gates = torch.randn((layers, WIDTH, EXPERTS), generator=g).to(device)
        self.cache = torch.zeros((layers, ROWS, WIDTH), device=device)
        self.final = torch.zeros((ROWS, WIDTH), device=device)
        self.words = torch.randn((WIDTH, 20), generator=torch.Generator().manual_seed(4)).to(device)
        held = np.ones((layers, EXPERTS), bool) if held is None else held
        self.slots = [Slots(self, k, held[k]) for k in range(layers)]
        self.guesses = [Guess(device) for _ in range(layers - 1)] + [None]
        self.plan = Plan()
        stage = torch.zeros((ROWS, 6), dtype=torch.int64)
        self.stage = stage.pin_memory() if self.device.type == "cuda" else stage
        self.pool = SimpleNamespace(
            views=self.slots, bg_inflight_map={(3, 7): 1}, _topk_stage_i32_host=None, _topk_stage_i64_host=self.stage,
            pair_ends=np.array([2, ROWS]), pair_seats=np.array([0, 1]), _pair_seat_of={"a": 0, "b": 1}, counts_prompt=False, runs_prompt=False,
        )

    def piece(self, k, h, out, into):
        """Everything between the experts of layer k - 1 and those of layer k; writes ``into`` (state, routes, weights)."""
        state, ids, weights = into
        if k:
            learn = self.guesses[k - 1].shift
            learn.add_(0.3 * (h + out).mean(0)[:EXPERTS])
        state.copy_(torch.tanh((h + out) @ self.mix))
        self.cache[k].copy_(state + (self.cache[k - 1] if k else 0))
        top = (state @ self.gates[k]).topk(6)
        weights.copy_(top.values.softmax(-1))
        ids.copy_(top.indices)
        self.stage.copy_(top.indices, non_blocking=True)

    def experts(self, k, state, ids, weights, out):
        names_ahead.captured(self.slots[k], (self.guesses[k], None) if self.guesses[k] else None)
        shared = lambda: state * 0.5
        if not names_ahead.dry(self.slots[k], self.plan, state, ids, weights, out, None, shared):
            self.slots[k].run(self.plan, state, ids, weights, out, None, shared)

    def results(self):
        names_ahead._sync()
        shifts = [g.shift for g in self.guesses if g]
        return [t.clone().cpu() for t in (self.cache, self.final, *shifts)]


class Pieces:
    """A capture on the CPU: two sets of memory that the layers use in turns, so layer k + 2 overwrites what layer k left."""

    def __init__(self, model):
        self.segments, self.model = [], model
        make = lambda: (torch.zeros(ROWS, WIDTH), torch.zeros((ROWS, 6), dtype=torch.int64), torch.zeros(ROWS, 6), torch.zeros(ROWS, WIDTH))
        self.sets = [make(), make()]
        self._names_ahead = points = names_ahead.Points()
        for k in range(model.layers):
            state, ids, weights, out = self.sets[k % 2]
            old, _, _, before = self.sets[(k + 1) % 2]
            old_, before_ = (model.start, torch.zeros(ROWS, WIDTH)) if k == 0 else (old, before)
            self.segments.append(lambda k=k, a=old_, b=before_, into=(state, ids, weights): model.piece(k, a, b, into))
            points.at.append(len(self.segments))
            points.views.append(model.slots[k])
            model.slots[k].__dict__["_names_ahead_guess"] = model.guesses[k]
            points.live.append(names_ahead.merged((t.data_ptr(), t.numel() * t.element_size()) for t in (state, ids, weights, out)))
            self.segments.append(lambda k=k, a=(state, ids, weights, out): model.experts(k, *a))
        state, _, _, out = self.sets[(model.layers - 1) % 2]
        self.segments.append(lambda: model.final.copy_(state + out))
        points.tokens = lambda rows: np.arange(rows, dtype=np.int64) * 3
        points.logits = lambda rows: model.final[:rows] @ model.words


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    fresh = dict(_dry=None, _step=None, _steps=0, _file=None, _names=None, _weights=None, _keep=None, _keep_check=None, _more=[], _cache_at=None, _routes_file=None, _whole=False)
    for name, value in fresh.items():
        monkeypatch.setattr(names_ahead, name, value)
    monkeypatch.setattr(names_ahead, "DIR", str(tmp_path))
    now = {}
    cache = types.ModuleType("spark_ds41.expert_slots.cache")
    cache.GlobalExpertSlotPool = SimpleNamespace(get_active_pool=lambda: now["model"].pool)
    parent = types.ModuleType("spark_ds41.expert_slots")
    parent.cache = cache
    monkeypatch.setitem(sys.modules, "spark_ds41.expert_slots", parent)
    monkeypatch.setitem(sys.modules, "spark_ds41.expert_slots.cache", cache)

    def blocks():
        model, sets = now["model"], now["capture"].sets
        own = [t for s in sets for t in s] + [model.final]  # the state that a capture hands out lies in its pool
        other = [model.cache, model.start, model.mix, *(g.shift for g in model.guesses if g)]
        size = lambda t: (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        return [(True, *size(t)) for t in own] + [(False, *size(t)) for t in other]

    if not torch.cuda.is_available():
        monkeypatch.setattr(names_ahead, "_blocks", blocks)
        monkeypatch.setattr(names_ahead, "_caches", lambda: [now["model"].cache.untyped_storage().data_ptr()])

    def steps(model, capture, count):
        now.update(model=model, capture=capture)
        results = []
        for _ in range(count):
            names_ahead.replay(capture)
            results.append(model.results())
        names_ahead._file.close()
        with open(tmp_path / "steps.pkl", "rb") as f:
            records = []
            while True:
                try:
                    records.append(pickle.load(f))
                except EOFError:
                    return results, records

    return steps


def some_held(seed=0, share=0.8, layers=LAYERS):
    return np.random.default_rng(seed).random((layers, EXPERTS)) < share


def plain_results(held, count):
    """The same steps without a recorder."""
    model = Model(held=held)
    capture, results = Pieces(model), []
    for _ in range(count):
        for segment in capture.segments:
            segment()
        results.append(model.results())
    return results


cpu_only = pytest.mark.skipif(torch.cuda.is_available(), reason="stands for the captures where there is no GPU")


@cpu_only
def test_steps_are_the_same_with_dry_runs(recorder):
    held = some_held()
    model = Model(held=held)
    results, records = recorder(model, Pieces(model), 16)
    for a, b in zip(results, plain_results(held, 16)):
        assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert [r["kind"] for r in records[:7]] == ["check", "short", "check", "short", "plain", "short", "whole"]
    assert sum(len(r["runs"]) for r in records) >= 8 * 4 and all(r["check"]["clean"] for r in records if r["kind"] == "check")


@cpu_only
def test_names_are_the_routes_when_everything_is_held(recorder):
    model = Model()
    _, records = recorder(model, Pieces(model), 40)
    runs = 0
    for r in records:
        assert r["rows"] == ROWS and len(r["routes"]) == LAYERS and not any(len(m) for m in r["missing"])
        for run in r["runs"]:
            runs += 1
            for d, names in enumerate(run["names"]):
                assert (names == r["routes"][run["first"] + 1 + d]).all()
    assert runs > 40


@cpu_only
@pytest.mark.parametrize("held", [None, some_held(4, 0.6)])
def test_a_run_to_the_end_tells_the_tokens(recorder, held):
    """With all experts in memory a dry run ends with the true run's tokens and probabilities; with some missing it does not, and the true run's are right."""
    model = Model(held=held)
    _, records = recorder(model, Pieces(model), 40)
    told = [(run, r) for r in records for run in r["runs"] if run["final"] is not None]
    assert {run["first"] for run, _ in told} >= {0, 8, 16, 24} and any(r["kind"] == "short" for _, r in told)
    assert all(("final" in r) == any(run["final"] is not None for run in r["runs"]) for r in records)
    want = (model.final @ model.words).log_softmax(-1)  # every step of this model ends in the same state
    same = 0
    for run, r in told:
        assert (r["tokens"] == np.arange(ROWS) * 3).all() and (r["final"]["token"] == want.argmax(-1).numpy()).all()
        np.testing.assert_allclose(r["final"]["next"][:-1], [want[i, 3 * (i + 1)] for i in range(ROWS - 1)], atol=1e-5)
        assert (r["final"]["first"] >= r["final"]["second"]).all()
        same += all(np.allclose(run["final"][k], r["final"][k], atol=1e-5) for k in r["final"])
    assert same == len(told) if held is None else same < len(told)


@cpu_only
def test_names_are_what_the_partial_sum_gives(recorder):
    held = some_held(1, 0.7)
    model = Model(held=held)
    _, records = recorder(model, Pieces(model), 2)
    short = records[1]
    assert short["kind"] == "short" and [r["first"] for r in short["runs"]] == [0, 8, 16, 24, 32]
    # Layer 0 by hand: its state, its routes, the sum without the missing experts, the routes of layer 1.
    state = torch.tanh(model.start @ model.mix)
    top = (state @ model.gates[0]).topk(6)
    w = top.values.softmax(-1) * torch.from_numpy(held[0])[top.indices]
    out = state * 0.5 + torch.einsum("rkw,rk->rw", torch.tanh(state[:, None] * model.slots[0].weights[top.indices]), w)
    want = (torch.tanh((state + out) @ model.mix) @ model.gates[1]).topk(6).indices
    run = short["runs"][0]
    assert (run["names"][0] == want.numpy()).all()
    assert (np.unpackbits(run["held"], axis=1)[:, :EXPERTS].astype(bool) == held).all()
    assert run["coming"] == [(3, 7)]
    assert len(run["ms_next"]) == len(run["ms_experts"]) == 8
    wrong = [(run["names"][0] != short["routes"][run["first"] + 1]).any() for run in short["runs"]]
    assert any(wrong)  # otherwise this proves little


@cpu_only
def test_check_finds_nothing_when_all_is_put_back(recorder):
    model = Model(held=some_held(2))
    _, records = recorder(model, Pieces(model), 1)
    check = records[0]["check"]
    assert records[0]["kind"] == "check" and len(records[0]["routes"]) == LAYERS and check["layers"] == LAYERS - 1
    assert check["clean"] and check["routes"] and check["again"] == check["trace"] == []
    assert check["back"]["live"] == 0 and check["back"]["other"] == 0
    assert check["back"]["cache"] == 1  # the dry run did write there, and the true run wrote it again


@cpu_only
def test_a_fault_stops_the_dry_runs(recorder):
    model = Model(held=some_held(2))
    capture = Pieces(model)
    state = capture.sets[0][0]
    for live in capture._names_ahead.live:  # as if this one had not been noticed at the capture
        live[:] = [(a, n) for a, n in live if not a <= state.data_ptr() < a + n]
    _, records = recorder(model, capture, 12)
    assert [r["kind"] for r in records] == ["check"] * names_ahead.TRIES + ["plain"] * (12 - names_ahead.TRIES)
    assert records[0]["check"]["trace"] and not any(r["check"]["clean"] for r in records[: names_ahead.TRIES])


@cpu_only
def test_other_memory_is_put_back_once_it_was_seen(recorder):
    held = some_held(2)
    model = Model(held=held)
    capture = Pieces(model)
    model.slots[5].__dict__["_names_ahead_guess"] = None  # so its correction is not known to be one
    results, records = recorder(model, capture, 8)
    first, later = records[0]["check"], records[2]["check"]
    assert first["back"]["other"] == 1 and first["others"] == [(EXPERTS * 4, (EXPERTS,), True)]
    assert later["back"]["other"] == 0 and later["clean"]
    want = plain_results(held, 1)[0]  # up to the first check it was taught more often than once; nothing else differs
    assert all(torch.equal(x, y) for k, (x, y) in enumerate(zip(results[0], want)) if k != 2 + 5)
    taught = [r[2 + 5] for r in results]  # afterwards every step teaches it once, whatever its kind
    ones = [b - a for a, b in zip(taught, taught[1:])]
    assert all(torch.allclose(d, want[2 + 5], atol=1e-5) for d in ones)


@cpu_only
def test_off_and_prompts_are_left_alone(recorder, tmp_path):
    model = Model(held=some_held())
    (tmp_path / "off").touch()
    _, records = recorder(model, Pieces(model), 6)
    assert {r["kind"] for r in records} == {"plain"} and not any(r["runs"] for r in records)


@cpu_only
def test_a_failed_dry_run_does_not_leave_the_mode_on(recorder, monkeypatch):
    model = Model(held=some_held())
    capture = Pieces(model)
    fail = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no memory"))
    recorder(model, capture, 1)
    names_ahead._file, names_ahead._steps = None, 1
    monkeypatch.setattr(model.plan, "run", fail)
    with pytest.raises(RuntimeError, match="no memory"):
        names_ahead.replay(capture)
    assert names_ahead._dry is None and names_ahead._step is None


def test_whole_conversations_are_kept_while_they_are_asked_for(recorder, monkeypatch, tmp_path):
    """Layers and sources land in routes.pkl, from the first layer of a step on, only while the file ``routes`` is there."""
    monkeypatch.setattr(names_ahead, "MODE", True)
    view = lambda k: SimpleNamespace(view_id=k, num_experts=8, nowait_decode=False, expert_to_slot_np=np.array([0, -1, 1, -1, -1, 2, 3, 4]))
    ids = np.array([[0, 1, 2], [1, 3, 5], [-1, -1, -1]])
    states = SimpleNamespace(
        total_len=SimpleNamespace(gpu=torch.tensor([2, 9, 3])), all_token_ids=SimpleNamespace(gpu=torch.arange(12).reshape(3, 4)),
    )
    source = lambda: names_ahead.source(torch.tensor([2, 0]), states, torch.tensor([[1, 2, 2], [-1, 0, 0]]), torch.tensor([[5, 6], [7, -1]]))
    names_ahead.routes(view(0), "prompt", ids)
    source()
    (tmp_path / "routes").touch()
    names_ahead.routes(view(1), "prompt", ids)  # its step began before
    assert not (tmp_path / "routes.pkl").exists()
    names_ahead.routes(view(0), "prompt", ids)
    names_ahead.routes(view(1), "decode", ids)
    source()
    (tmp_path / "routes").unlink()
    names_ahead.routes(view(2), "decode", ids)  # the step goes on to its end
    names_ahead.routes(view(0), "decode", ids)
    with open(tmp_path / "routes.pkl", "rb") as f:
        got = [pickle.load(f) for _ in range(4)]
        assert not f.read()
    assert [r[0] for r in got] == ["layer", "layer", "source", "layer"] and [r[2] for r in got if r[0] == "layer"] == [0, 1, 2]
    np.testing.assert_array_equal(got[0][4], ids)
    assert got[0][3] == "prompt" and got[0][5].tolist() == [1, 3]
    assert got[2][2].tolist() == [2, 0] and [t.tolist() for t in got[2][5]] == [[8, 9, 10], [0, 1]]


def test_turns():
    assert [names_ahead.kind_of(k, False) for k in range(4)] == ["plain", "short", "whole", "short"]
    assert names_ahead.kind_of(2, True) == "plain" and names_ahead.firsts("plain", 0, 40) == {}
    count = np.zeros(40, int)
    for step in range(1, 17, 2):
        for first, layers in names_ahead.firsts("short", step, 40).items():
            count[first] += 1
            assert 1 <= layers <= names_ahead.STRIDE and first + layers <= 39
    assert (count[:39] == 1).all() and count[39] == 0
    assert [names_ahead.firsts("whole", k, 40) for k in (2, 6, 10, 14, 18)] == [{0: 39}, {8: 31}, {16: 23}, {24: 15}, {0: 39}]


def test_merged():
    assert names_ahead.merged([(100, 10), (0, 50), (50, 50), (200, 8)]) == [(0, 110), (200, 8)]


def test_checksums_see_one_byte_and_an_exchange(monkeypatch):
    monkeypatch.setattr(names_ahead, "CHUNK", 1 << 12)
    monkeypatch.setattr(names_ahead, "_odd", None)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    t = torch.randint(0, 255, (3 * 4096 + 5,), dtype=torch.uint8, device=device)
    span = [(t.data_ptr(), t.numel())]
    was = names_ahead.checksums(span, device)
    assert (was == names_ahead.checksums(span, device)).all()
    for at in (0, 4096, 9000, t.numel() - 1):
        t[at] ^= 1
        assert (was != names_ahead.checksums(span, device)).all()
        t[at] ^= 1
    for a, b in ((0, 4096), (8, 16)):  # equal places of two chunks, and two words of one
        t[a : a + 8], t[b : b + 8] = t[b : b + 8].clone(), t[a : a + 8].clone()
        assert (was != names_ahead.checksums(span, device)).all()
        t[a : a + 8], t[b : b + 8] = t[b : b + 8].clone(), t[a : a + 8].clone()
    assert (was == names_ahead.checksums(span, device)).all()


@pytest.mark.skipif(not names_ahead.MODE, reason="the recorder is not switched on")
def test_switched_on():
    import spark_ds41.expert_slots.cache  # noqa: F401  the engine's own imports, with the recorder in them
    import spark_ds41.tilelang.moe_experts  # noqa: F401
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    assert BreakableCUDAGraphCapture.replay is names_ahead.replay


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_real_captures(recorder, monkeypatch):
    """The same through real graphs: the live memory comes from the allocator, two captures share a pool."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture as Capture, eager_break_during_capture

    monkeypatch.setattr(names_ahead, "MODE", True)
    enter = Capture.__enter__

    def entered(capture):
        capture._names_ahead_before = frozenset((a, n) for graph, a, n in names_ahead._blocks() if graph)
        return enter(capture)

    monkeypatch.setattr(Capture, "__enter__", entered)
    held = some_held(4)
    models = [Model("cuda", held) for _ in range(2)]  # one with the recorder, one without
    for m in models:
        monkeypatch.setattr(m, "layers", LAYERS)
    run = eager_break_during_capture(lambda k, model, *a: models[model].experts(k, *a))

    def forward(which):
        m = models[which]
        h, out = m.start, torch.zeros_like(m.start)
        for k in range(LAYERS):
            into = torch.empty_like(h), torch.empty((ROWS, 6), dtype=torch.int64, device="cuda"), torch.empty((ROWS, 6), device="cuda")
            m.piece(k, h, out, into)
            h, out = into[0], torch.empty_like(h)
            run(k, which, *into, out)
        m.final.copy_(h + out)
        names_ahead.final(SimpleNamespace(compute_logits_local=lambda h, m=m: h @ m.words), tokens, m.final)

    tokens = torch.arange(ROWS, device="cuda") * 3
    pool, captures = torch.cuda.graph_pool_handle(), []
    for which in (0, 0, 1):  # the first one only takes up memory
        with torch.no_grad(), Capture(pool=pool) as capture:
            forward(which)
        captures.append(capture)
    monkeypatch.setattr(names_ahead, "_caches", lambda: [models[0].cache.untyped_storage().data_ptr()])
    for m in models:
        for g in m.guesses:
            if g:
                g.shift.zero_()
    with torch.no_grad():
        results, records = recorder(models[0], captures[1], 16)
        for a in results:
            for segment in captures[2].segments:
                segment()
            assert all(torch.equal(x, y) for x, y in zip(a, models[1].results()))
        assert sum(len(r["runs"]) for r in records) >= 8 * 4
        assert all(ms > 0 for r in records for run_ in r["runs"] for ms in run_["ms_next"])
        told = [r for r in records if "final" in r]
        want = (models[1].final @ models[1].words).log_softmax(-1).cpu()
        assert told and all((r["tokens"] == np.arange(ROWS) * 3).all() and (r["final"]["token"] == want.argmax(-1).numpy()).all() for r in told)
    checks = [r["check"] for r in records if r["kind"] == "check"]
    assert checks and all(c["clean"] and c["back"]["live"] == 0 and c["back"]["cache"] == 1 for c in checks)
