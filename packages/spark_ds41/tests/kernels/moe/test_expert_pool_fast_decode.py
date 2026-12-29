# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.expert_slots.cache import (
    ExpertDiskCache,
    ExpertPackMeta,
    GlobalExpertSlotPool,
    pack_layer_experts,
)
from spark_ds41.tilelang import linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan


def _make_random_weights(
    num_experts: int, hidden: int, intermediate: int, *, seed: int
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate, hidden // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    ).view(torch.int8)
    s13 = torch.randint(
        125,
        129,
        (num_experts, 2 * intermediate, hidden // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden, intermediate // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    ).view(torch.int8)
    s2 = torch.randint(
        125,
        129,
        (num_experts, hidden, intermediate // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    return w13, s13, w2, s2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_fast_host_route_and_victim_select_bit_exact_with_python_path(
    tmp_path: Path, id_dtype: torch.dtype
):
    """Verify C decode_split_routes + C pool_select_victims produce bit-identical
    outputs and eviction decisions across 100%-hit, 100%-miss, mixed hit/miss,
    and padding-only steps."""
    hidden = 256
    intermediate = 128
    topk = 4
    num_experts = 16
    total_slots = 10

    w0 = _make_random_weights(num_experts, hidden, intermediate, seed=5151)
    w1 = _make_random_weights(num_experts, hidden, intermediate, seed=5152)

    ref_plan = MoeExpertsV41Plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()

    ref_w0 = ref_plan.prepare_weights(*w0)
    ref_w1 = ref_plan.prepare_weights(*w1)
    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(
        tmp_path / "fast_l0.bin", meta, *pool_plan.prepare_weights(*w0)
    )
    p1 = pack_layer_experts(
        tmp_path / "fast_l1.bin", meta, *pool_plan.prepare_weights(*w1)
    )

    pool = GlobalExpertSlotPool(
        meta,
        total_slots=total_slots,
        half_life_steps=16.0,
        prefill_protect_rows=8,
    )
    try:
        assert pool.fast_host_route is True
        v0 = pool.register_layer(meta=meta, pack_path=p0, nowait_decode=False)
        v1 = pool.register_layer(meta=meta, pack_path=p1, nowait_decode=False)
        v0.preload_experts_from_disk([0, 1, 2, 3, 4])
        v1.preload_experts_from_disk([0, 1, 2, 3, 4])

        rows = 4
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared_t = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")

        batches = [
            # 100% hits + dead padding row
            [[0, 1, 2, 3], [1, 2, 3, 4], [0, 4, 1, 2], [-1, -1, -1, -1]],
            # Mixed hits + misses forcing C pool_select_victims eviction
            [[0, 1, 10, 11], [2, 12, 3, 13], [1, 10, 2, 12], [-1, -1, -1, -1]],
            # 100% misses with deferred callable shared
            [[6, 7, 8, 9], [7, 8, 9, 14], [-1, -1, -1, -1], [-1, -1, -1, -1]],
            # All padding (-1)
            [[-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        ]

        for step_ids in batches:
            ids = torch.tensor(step_ids, dtype=id_dtype, device="cuda")
            shared_calls = [0]

            def _deferred_shared():
                shared_calls[0] += 1
                return shared_t

            out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
            out_fast = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
            ref_plan.run(x_q, ids, tw, ref_w0, out_ref, shared=shared_t)
            v0.run(pool_plan, x_q, ids, tw, out_fast, shared=_deferred_shared)
            torch.cuda.synchronize()
            live = (ids >= 0).any(dim=-1)
            if live.any():
                assert torch.equal(out_ref[live], out_fast[live])
            assert shared_calls[0] == 1

            out_ref1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
            out_fast1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
            ref_plan.run(x_q, ids, tw, ref_w1, out_ref1, shared=shared_t)
            v1.run(pool_plan, x_q, ids, tw, out_fast1, shared=lambda: shared_t)
            torch.cuda.synchronize()
            if live.any():
                assert torch.equal(out_ref1[live], out_fast1[live])

        summary = pool.timing_summary()
        assert summary["decode_steps"] == len(batches)
        assert summary["host_sync_ns"] > 0
        assert summary["host_route_evict_ns"] > 0
        assert (
            summary["w13_wait_bg_busy_ns"] + summary["w13_wait_bg_idle_ns"]
            == summary["w13_wait_ns"]
        )
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_the_first_read_leaves_before_the_slots_are_chosen(tmp_path: Path, monkeypatch):
    """A layer's order: first read, choice of the slots, the experts in memory, the rest.

    The choice needs the pair weights, which are made just before it and raised for copied text.
    The step's rows are counted for them behind the first kernels, in a prompt step behind the
    last."""
    hidden, intermediate, topk = 256, 128, 2
    weights = _make_random_weights(12, hidden, intermediate, seed=6161)
    plan = dict(swiglu_limit=7.0, out_dtype=torch.bfloat16)
    ref_plan = MoeExpertsV41Plan(12, topk, hidden, intermediate, **plan)
    pool_plan = MoeExpertsV41Plan(
        12, topk, hidden, intermediate, num_slots=8, narrow_codes=False, slot_map=True, **plan
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)
    pack = pack_layer_experts(tmp_path / "layer.bin", meta, *pool_plan.prepare_weights(*weights))
    pool = GlobalExpertSlotPool(meta, total_slots=8, prefill_protect_rows=8, pair_eviction=True)
    try:
        view = pool.register_layer(meta=meta, pack_path=pack)
        view.preload_experts_from_disk(range(8))
        order = []

        def note(owner, name):
            call = getattr(owner, name)

            def noted(*args, **kwargs):
                order.append(name)
                return call(*args, **kwargs)

            monkeypatch.setattr(owner, name, noted)

        for name in ("start_first_half", "pool_select_victims", "submit_pool_reads"):
            note(pool._mod, name)
        note(pool_plan, "run_routed")
        pairs = pool._mod.update_pair_gain

        def noted_pairs(*args):
            order.extend(name for name, on in zip(("weigh", "count"), args[-2:]) if on)
            return pairs(*args)

        monkeypatch.setattr(pool._mod, "update_pair_gain", noted_pairs)
        monkeypatch.setattr(
            pool, "hold_copied_text", lambda _, weigh=True: order.extend(["hold"] * weigh)
        )
        read = ["start_first_half", "weigh", "hold", "pool_select_victims", "submit_pool_reads"]
        x = linear.cast_mxfp8(torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda"))
        share = torch.full((2, topk), 0.5, device="cuda")
        for routes, want in (
            ([[0, 1], [2, 3]], ["run_routed", "weigh", "count", "hold"]),
            ([[0, 8], [9, 3]], [*read, "run_routed", "count", "run_routed"]),  # some are in memory
            ([[10, 11], [11, 10]], [*read, "count", "run_routed"]),  # none is
        ):
            ids = torch.tensor(routes, dtype=torch.int32, device="cuda")
            got, ref = (torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda") for _ in "ab")
            order.clear()
            view.run(pool_plan, x, ids, share, got)
            assert order == want
            ref_plan.run(x, ids, share, ref_plan.prepare_weights(*weights), ref)
            torch.cuda.synchronize()
            assert torch.equal(got, ref)
        order.clear()
        ids = torch.arange(32, dtype=torch.int32, device="cuda").reshape(16, 2) % 12
        x = linear.cast_mxfp8(torch.randn(16, hidden, dtype=torch.bfloat16, device="cuda"))
        got = torch.empty(16, hidden, dtype=torch.bfloat16, device="cuda")
        view.run(pool_plan, x, ids, torch.full((16, topk), 0.5, device="cuda"), got)
        assert "run_routed" in order and order[-1] == "count"
        assert order.count("count") == 1 and not {"weigh", "hold"} & set(order)
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("missing", ["none", "some", "all"])
def test_the_routes_are_read_while_the_shared_expert_runs(
    tmp_path: Path, monkeypatch, missing: str
):
    """The shared expert starts before the host has the routes, and the host does not wait
    for it. A result that another stream computes is still fetched just before its use."""
    hidden, intermediate, topk, total_slots = 256, 192, 2, 6
    w = _make_random_weights(12, hidden, intermediate, seed=9101)
    plan_args = dict(swiglu_limit=7.0, out_dtype=torch.bfloat16)
    ref_plan = MoeExpertsV41Plan(12, topk, hidden, intermediate, **plan_args)
    pool_plan = MoeExpertsV41Plan(
        12,
        topk,
        hidden,
        intermediate,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
        **plan_args,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)
    pack = pack_layer_experts(tmp_path / "l0.pack", meta, *pool_plan.prepare_weights(*w))
    pool = GlobalExpertSlotPool(meta, total_slots=total_slots)
    try:
        view = pool.register_layer(meta=meta, pack_path=pack)
        view.preload_experts_from_disk([0, 1, 2])
        routes = {"none": [[0, 1], [2, 0]], "some": [[0, 6], [7, 1]], "all": [[8, 9], [9, 10]]}
        ids = torch.tensor(routes[missing], dtype=torch.int32, device="cuda")
        tw = torch.softmax(torch.randn(2, topk, device="cuda"), dim=-1)
        x_q = linear.cast_mxfp8(torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda"))
        rows = torch.randn(2, hidden, dtype=torch.bfloat16, device="cuda") * 0.25
        big = torch.randn(4096, 4096, device="cuda")
        done = torch.cuda.Event()
        order = []

        def shared() -> torch.Tensor:
            order.append("shared")
            for _ in range(40):  # far longer than the host needs
                torch.mm(big, big)
            done.record()
            return rows

        split = pool._mod.decode_split_routes

        def split_routes(*args):
            order.append("routes, shared under way" if order and not done.query() else "routes")
            return split(*args)

        monkeypatch.setattr(pool._mod, "decode_split_routes", split_routes)
        out_ref = torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, ids, tw, ref_plan.prepare_weights(*w), out_ref, shared=rows)
        torch.mm(big, big)  # compiled and loaded before it is timed
        torch.cuda.synchronize()
        for own_stream in (True, False):  # the second run has its experts in memory
            shared._is_deferred_shared_fn = own_stream
            order.clear()
            out = torch.empty(2, hidden, dtype=torch.bfloat16, device="cuda")
            view.run(pool_plan, x_q, ids, tw, out, shared=shared)
            torch.cuda.synchronize()
            assert order == (
                ["shared", "routes, shared under way"] if own_stream else ["routes", "shared"]
            )
            assert torch.equal(out_ref, out)
        assert pool.timing_summary()["host_to_launch_ns"] > 0
    finally:
        pool.close()


class _SmallSteps:
    """One layer of 24 experts with 12 slots, in the shape that two Sparks serve, and the same
    layer with every expert in GPU memory. ``step`` runs both and compares every bit."""

    experts, topk, hidden = 24, 6, 5120

    def __init__(self, path: Path, resident):
        shape = (self.experts, self.topk, self.hidden, 1152)
        same = dict(
            swiglu_limit=10.0, out_dtype=torch.bfloat16, narrow_codes=True, world_size=2
        )
        weights = _make_random_weights(self.experts, self.hidden, 1152, seed=4242)
        self.whole = MoeExpertsV41Plan(*shape, **same)
        self.plan = MoeExpertsV41Plan(*shape, slot_map=True, **same)
        self.whole.declare_kernels()
        self.plan.declare_kernels()
        self.weights = self.whole.prepare_weights(*weights)
        meta = ExpertPackMeta.from_plan(self.plan)
        self.pool = GlobalExpertSlotPool(meta, total_slots=12, prefill_protect_rows=8)
        disk = ExpertDiskCache(path, chunk_experts=8, min_free_bytes=0)
        self.view = disk.build_or_load_pooled_layer(
            self.pool, "layer0", meta, self.plan, *(w.cpu() for w in weights)
        )
        self.gen = torch.Generator(device="cuda").manual_seed(77)
        self.hold(resident)

    def hold(self, experts) -> None:
        """Have exactly these experts in memory."""
        pool, view = self.pool, self.view
        pool.wait_all_pending()
        torch.cuda.synchronize()
        for expert in sorted(view.resident_experts() - set(experts)):
            slot = int(view.expert_to_slot_np[expert])
            pool._clear_owner(slot)
            pool._free_slots.append(slot)
        view.preload_experts_from_disk(sorted(experts))
        assert view.resident_experts() == set(experts)

    def step(self, routes, before=lambda: None) -> None:
        """``before`` is called just before the pool's layer: nothing here waits for the GPU
        after it."""
        rows = len(routes)
        ids = torch.tensor(routes, dtype=torch.int32, device="cuda")

        def random(columns, scale):
            values = torch.randn((rows, columns), generator=self.gen, device="cuda")
            return values * scale

        x = linear.cast_mxfp8(random(self.hidden, 0.5).bfloat16())
        share = torch.softmax(random(self.topk, 1.0), dim=-1)
        added = random(self.hidden, 0.1).bfloat16()
        want, got = (
            torch.full((rows, self.hidden), 7.0, dtype=torch.bfloat16, device="cuda")
            for _ in range(2)
        )
        self.whole.run(x, ids, share, self.weights, want, shared=added)

        def shared() -> torch.Tensor:
            return added

        shared._is_deferred_shared_fn = True
        before()
        self.view.run(self.plan, x, ids, share, got, shared=shared)
        torch.cuda.synchronize()
        assert torch.equal(want.view(torch.int16), got.view(torch.int16))


_BUSY_ROUNDS = 40  # of a product of two matrices of 4,096 rows: far longer than the host needs


@pytest.fixture
def small_steps(tmp_path: Path):
    steps = _SmallSteps(tmp_path, range(12))
    busy = torch.randn(4096, 4096, device="cuda")
    torch.mm(busy, busy)
    torch.cuda.synchronize()

    def keep_busy() -> torch.cuda.Event:
        """Give the GPU work, and return an event behind it."""
        for _ in range(_BUSY_ROUNDS):
            torch.mm(busy, busy)
        done = torch.cuda.Event()
        done.record()
        return done

    steps.keep_busy = keep_busy
    steps.step(_routes(3, [0, 13, 5, 17, 2, 20, 7]))  # every kernel compiled and loaded
    steps.pool.early_layers = steps.pool.late_guesses = 0
    yield steps
    steps.pool.close()


def _routes(rows: int, experts) -> list[list[int]]:
    """Rows of six different experts each, all of ``experts`` in turn."""
    experts = list(experts)
    return [[experts[(5 * r + k) % len(experts)] for k in range(6)] for r in range(rows)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [1, 2, 3, 6, 8])
def test_a_small_step_starts_before_the_routes_are_known(small_steps, monkeypatch, rows: int):
    """The experts in memory start before the host has the routes, whatever is missing then,
    and every bit is that of a layer that has all its experts. The two-row step is one kernel."""
    pool, view, plan = small_steps.pool, small_steps.view, small_steps.plan
    order = []
    for owner, name in ((plan, "start"), (pool._mod, "decode_split_routes")):
        call = getattr(owner, name)

        def noted(*args, _call=call, _name=name, **kwargs):
            order.append(_name)
            return _call(*args, **kwargs)

        monkeypatch.setattr(owner, name, noted)
    nobody = [-1] * 6
    cases = {
        "all in memory": _routes(rows, range(12)),
        "some missing": _routes(rows, [0, 13, 5, 17, 2, 20, 7, 9]),
        "one missing": _routes(rows, [3, 1, 22, 0, 4, 8]),
        "all missing": _routes(rows, range(12, 21)),
        "a padded row": [*_routes(rows, [1, 14, 3, 4, 5, 6, 0])[1:], nobody],
        "only padded rows": [nobody] * rows,
    }
    for name, routes in cases.items():
        small_steps.hold(range(12))
        before = view.misses
        order.clear()
        small_steps.step(routes)
        assert order == ([] if rows == 2 else ["start"]) + ["decode_split_routes"], name
        missing = {e for row in routes for e in row if e >= 12}
        assert view.misses - before == len(missing), name
    assert pool.timing_summary()["early_layers"] == (0 if rows == 2 else len(cases))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("arrives", ["before the table is read", "after it", "not landed"])
def test_a_guess_lands_while_the_first_kernels_wait(small_steps, monkeypatch, arrives: str):
    """A guess lands between the launch of a layer's first kernels and the end of the routes.
    The host counts it as in memory exactly if the kernels do."""
    pool, view = small_steps.pool, small_steps.view
    small_steps.hold(range(11))
    guessed = 15
    routes = _routes(3, [0, 1, guessed, 3, 4, 5, 6])
    assert view.prefetch_async([guessed], allow_behind_demand=True, stream_synced=True) == 1
    ready = pool.slot_ready_np
    slot = pool.bg_inflight_map[(view.view_id, guessed)]
    poll, wait = pool.poll_completed_bg, pool.wait_stream
    polls = []

    def wait_and_land(*, marked=False, land=False):
        assert marked and land and not ready[slot]
        if arrives == "before the table is read":
            wait(marked=marked, land=land)
            assert int(view.expert_to_slot_np[guessed]) == slot  # landed while the GPU was busy
            return
        torch.cuda.synchronize()  # the first kernels have read the table, and run
        while not ready[slot]:
            pool._mod.drain_ready_cqes(pool._reader, pool._consumer_stream(), True)
        if arrives == "after it":
            assert poll(send=False) == 1
        wait(marked=marked)

    # The poll ahead of the launch finds nothing yet.
    monkeypatch.setattr(pool, "poll_completed_bg", lambda *, send=True: polls.append(send) or 0)
    monkeypatch.setattr(pool, "wait_stream", wait_and_land)
    before = view.misses, view.lookahead_hits
    small_steps.step(routes, small_steps.keep_busy)
    assert polls and pool.early_layers == 1
    assert (view.misses, view.lookahead_hits) == (before[0], before[1] + 1)
    assert pool.late_guesses == (0 if arrives == "before the table is read" else 1)
    monkeypatch.undo()
    pool.wait_all_pending()
    assert view.resident_experts() == {*range(11), guessed}
    small_steps.step(routes)  # and the slot holds the expert


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_slot_is_given_up_before_the_first_kernels_have_read_the_table(
    small_steps, monkeypatch
):
    """The host knows the routes and gives slots to missing experts while the dispatch has not
    run yet. The dispatch still sees the table as the host split the routes by it."""
    pool, view, plan = small_steps.pool, small_steps.view, small_steps.plan
    small_steps.hold(range(12))
    routes = _routes(3, [0, 1, 18, 3, 4, 19, 6])
    start, read, finish = plan.start, view._read_missing, plan.finish_routed
    held, seen = [], []

    def start_late(*args, **kwargs):
        held.append(small_steps.keep_busy())  # behind the mark, ahead of the dispatch
        return start(*args, **kwargs)

    def read_missing(*args):
        table = view.expert_to_slot_np.copy()
        result = read(*args)
        changed = {int(e) for e in (table != view.expert_to_slot_np).nonzero()[0]}
        assert {18, 19} < changed and len(changed) == 4  # two came, two went
        assert not held[0].query()  # and the dispatch has not run
        return result

    def finish_routed(half, weights):
        seen.append(half.layout["route_pos"].clone())
        return finish(half, weights)

    monkeypatch.setattr(plan, "start", start_late)
    monkeypatch.setattr(view, "_read_missing", read_missing)
    monkeypatch.setattr(plan, "finish_routed", finish_routed)
    small_steps.step(routes)
    assert len(held) == len(seen) == 1
    here = [sum(e not in (18, 19) for e in row) for row in routes]
    assert (seen[0].view(3, 6) >= 0).sum(dim=1).tolist() == here


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_priority_io_defers_captured_nowait_behind_demand_misses(tmp_path: Path):
    """Verify priority_io does not dump captured nowait draft misses into io_uring
    ahead of a demand-miss target layer, and drains them cleanly once demand finishes."""
    hidden = 256
    intermediate = 128
    topk = 2
    total_slots = 16

    w_t0 = _make_random_weights(16, hidden, intermediate, seed=6101)
    w_t1 = _make_random_weights(16, hidden, intermediate, seed=6102)
    w_dr = _make_random_weights(8, hidden, intermediate, seed=6103)

    pool_plan16 = MoeExpertsV41Plan(
        16,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan8 = MoeExpertsV41Plan(
        8,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan16.declare_kernels()
    pool_plan8.declare_kernels()

    meta16 = ExpertPackMeta.from_plan(pool_plan16)
    meta8 = ExpertPackMeta.from_plan(pool_plan8)
    p0 = pack_layer_experts(
        tmp_path / "prio_t0.bin", meta16, *pool_plan16.prepare_weights(*w_t0)
    )
    p1 = pack_layer_experts(
        tmp_path / "prio_t1.bin", meta16, *pool_plan16.prepare_weights(*w_t1)
    )
    pd = pack_layer_experts(
        tmp_path / "prio_dr.bin", meta8, *pool_plan8.prepare_weights(*w_dr)
    )

    pool = GlobalExpertSlotPool(
        meta16,
        total_slots=total_slots,
        half_life_steps=16.0,
        prefill_protect_rows=8,
    )
    try:
        assert pool.priority_io is True
        v0 = pool.register_layer(meta=meta16, pack_path=p0, nowait_decode=False)
        v1 = pool.register_layer(meta=meta16, pack_path=p1, nowait_decode=False)
        vd = pool.register_layer(meta=meta8, pack_path=pd, nowait_decode=True)

        v0.preload_experts_from_disk([0, 1])
        v1.preload_experts_from_disk([0, 1])
        vd.preload_experts_from_disk([0, 1])

        # Simulate captured draft replay missing 5 cold experts [2, 3, 4, 5, 6]
        vd._captured_topk = 2
        assert vd._captured_topk_np is not None
        vd._captured_topk_np[:6] = [2, 3, 4, 5, 6, 0]
        pool.notify_nowait_graph_replay(3)

        rows = 2
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        # Layer 0 has a non-None dummy next_lookahead (non-final layer) and demand misses [8, 9]:
        # captured draft misses must sit in _deferred_nowait_queue (0 bg_bytes_read during v0!)
        dummy_pred = SimpleNamespace(predict_ranked_experts=lambda *_a, **_kw: [])
        ids_miss = torch.tensor([[0, 8], [1, 9]], dtype=torch.int32, device="cuda")
        v0.run(
            pool_plan16,
            x_q,
            ids_miss,
            tw,
            out,
            next_lookahead=(dummy_pred, v1),
            lookahead_hidden=x_bf16,
        )
        rstats_after_v0 = dict(pool._mod.stats(pool._reader))
        assert rstats_after_v0["w13_waits_bg_busy"] == 0
        assert len(pool._deferred_nowait_queue) == 5

        # Layer 1 is the final layer (next_lookahead=None): after its demand reads finish,
        # it drains at most 2 background draft reads while NVMe is idle.
        v1.run(pool_plan16, x_q, ids_miss, tw, out, next_lookahead=None)
        assert 1 <= len(pool.bg_inflight_map) + sum(
            1 for e in (2, 3, 4, 5, 6) if int(vd.expert_to_slot_np[e]) >= 0
        ) <= 2
        assert len(pool._deferred_nowait_queue) == 3
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deferred_pool_allocation_and_breakable_shared_mxfp8_replay(tmp_path: Path):
    """Verify (1) GlobalExpertSlotPool(defer_allocation=True) registers both cold
    and warm layers without allocating slots until finalize_allocation(),
    and (2) _run_breakable_slot_cache re-establishes provide_mxfp8(x_mxfp8) for
    deferred shared_experts replay when no outer provide_mxfp8 context is active."""
    from spark_ds41.expert_slots import ExpertDiskCache
    from spark_ds41.tilelang.linear import provided_mxfp8
    from spark_ds41.tilelang.moe_experts import _run_breakable_slot_cache

    hidden = 256
    intermediate = 128
    topk = 2
    total_slots = 12

    w0 = _make_random_weights(12, hidden, intermediate, seed=7101)
    w1 = _make_random_weights(12, hidden, intermediate, seed=7102)

    ref_plan = MoeExpertsV41Plan(
        12, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan = MoeExpertsV41Plan(
        12,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    ref_w0 = ref_plan.prepare_weights(*w0)
    ref_w1 = ref_plan.prepare_weights(*w1)

    meta = ExpertPackMeta.from_plan(pool_plan)
    disk_cache = ExpertDiskCache(tmp_path, min_free_bytes=0, chunk_experts=4)
    # Pre-create layer 0 pack so we exercise warm + cold together under defer_allocation=True
    p0_warm = tmp_path / "def_l0.bin"
    pack_layer_experts(p0_warm, meta, *pool_plan.prepare_weights(*w0))
    p1_cold = tmp_path / "def_l1.bin"

    pool = GlobalExpertSlotPool(
        meta,
        total_slots=total_slots,
        allocate_on_init=False,
        defer_allocation=True,
    )
    bound_calls = [0]
    try:
        assert not pool._allocated
        v0 = disk_cache.build_or_load_pooled_layer(
            pool,
            str(p0_warm),
            meta,
            pool_plan,
            *w0,
            initial_experts=[0, 1, 2],
            initial_slot_count=3,
        )
        assert not pool._allocated
        v1 = disk_cache.build_or_load_pooled_layer(
            pool,
            str(p1_cold),
            meta,
            pool_plan,
            *w1,
            initial_experts=[3, 4, 5],
            initial_slot_count=3,
        )
        assert not pool._allocated
        assert p1_cold.exists()
        pool.add_on_allocated_callback(
            lambda: bound_calls.__setitem__(0, bound_calls[0] + 1)
        )
        assert bound_calls[0] == 0

        pool.finalize_allocation()
        assert pool._allocated
        assert bound_calls[0] == 1
        assert all(int(v0.expert_to_slot_np[e]) >= 0 for e in (0, 1, 2))
        assert all(int(v1.expert_to_slot_np[e]) >= 0 for e in (3, 4, 5))

        rows = 4
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        ids = torch.tensor(
            [[0, 6], [1, 7], [2, 8], [0, 1]], dtype=torch.int32, device="cuda"
        )
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        shared_expected = (
            torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda") * 0.25
        )

        seen_mxfp8 = [0]

        class _FakeDeferredShared:
            def __init__(self) -> None:
                self._deferred_input = None
                self._output = [None]
                self._output_idx = 0

            def run_deferred_now(self) -> torch.Tensor:
                inp = self._deferred_input
                self._deferred_input = None
                assert inp is not None
                # Must succeed via provide_mxfp8 inside _run_breakable_slot_cache!
                mrows = provided_mxfp8(inp)
                assert mrows.values.data_ptr() == x_q.values.data_ptr()
                seen_mxfp8[0] += 1
                self._output[self._output_idx] = shared_expected
                return shared_expected

        fake_se = _FakeDeferredShared()
        out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_brk = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ws = torch.empty(512 * 1024, dtype=torch.uint8, device="cuda")

        ref_plan.run(x_q, ids, tw, ref_w0, out_ref, shared=shared_expected)
        # Call _run_breakable_slot_cache WITHOUT an outer provide_mxfp8(x_q),
        # matching post-capture BreakableCUDAGraph replay!
        _run_breakable_slot_cache(
            v0,
            pool_plan,
            (x_q.rows, x_q.values, x_q.scales),
            ids,
            tw,
            out_brk,
            ws,
            None,
            fake_se,
            None,
            x_bf16,
        )
        torch.cuda.synchronize()
        assert seen_mxfp8[0] == 1
        assert fake_se._deferred_input is None
        assert fake_se._output[0] is None
        assert torch.equal(out_ref, out_brk)

        out_ref1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_v1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, ids, tw, ref_w1, out_ref1, shared=shared_expected)
        v1.run(pool_plan, x_q, ids, tw, out_v1, shared=lambda: shared_expected)
        torch.cuda.synchronize()
        assert torch.equal(out_ref1, out_v1)
    finally:
        disk_cache.close()
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_piece_striped_bg_queue_zero_dup_promotion_and_stale_cancellation(
    tmp_path: Path,
):
    """Verify 2-tier piece-striped background queue, zero-duplicate demand
    promotion of in-flight/queued predictions, and stale-prediction cancellation
    with unstarted victim restoration."""
    hidden = 256
    intermediate = 192
    topk = 2
    total_slots = 6

    w0 = _make_random_weights(12, hidden, intermediate, seed=8101)
    w1 = _make_random_weights(12, hidden, intermediate, seed=8102)

    ref_plan = MoeExpertsV41Plan(
        12, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan = MoeExpertsV41Plan(
        12,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    ref_w1 = ref_plan.prepare_weights(*w1)

    meta = ExpertPackMeta.from_plan(pool_plan)
    assert meta.w13_tiles_slot_bytes >= 16384  # >= 2 x 8 KiB pieces
    p0 = pack_layer_experts(
        tmp_path / "p_l0.pack", meta, *pool_plan.prepare_weights(*w0)
    )
    p1 = pack_layer_experts(
        tmp_path / "p_l1.pack", meta, *pool_plan.prepare_weights(*w1)
    )

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots)
    pool._mod.set_queue_limits(pool._reader, 8192, 8192, 4096)
    try:
        v0 = pool.register_layer(meta=meta, pack_path=p0)
        v1 = pool.register_layer(meta=meta, pack_path=p1)
        v0.preload_experts_from_disk([0, 1, 2])
        v1.preload_experts_from_disk([3, 4, 5])
        assert all(int(v1.expert_to_slot_np[e]) >= 0 for e in (3, 4, 5))

        # Queue 3 predicted experts on v1 at current deadline; with 8 KiB in flight
        # only the highest-prob prediction starts its first 8 KiB piece while the
        # lower-prob predictions remain unstarted in bg_queue.
        sub = v1.prefetch_async(
            (),
            max_prefetch=3,
            exclude_view_id=0,
            allow_behind_demand=True,
            max_bg_inflight=6,
            stream_synced=True,
            ranked_with_probs=[(6, 0.96), (7, 0.88), (8, 0.80)],
            target_step=pool.call_counter + 1,
        )
        assert sub == 3

        # Now v1 actually routes [6] (promoted!) and [0] (true cold miss), NOT [7, 8]!
        rows = 2
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        ids = torch.tensor([[6, 0], [0, 6]], dtype=torch.int32, device="cuda")
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_got = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        ref_plan.run(x_q, ids, tw, ref_w1, out_ref)
        v1.run(pool_plan, x_q, ids, tw, out_got)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_got)

        st = dict(pool._mod.stats(pool._reader))
        # Stale predictions [7, 8] must have been cancelled/aborted (at least 1 unstarted!)
        assert st["bg_cancelled_unstarted"] >= 1
        assert (st["bg_cancelled_unstarted"] + st["bg_aborted_partial"]) >= 2
        assert (7 not in [e for (_, e) in pool.bg_inflight_map])
        assert (8 not in [e for (_, e) in pool.bg_inflight_map])
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pre_staged_topk_zero_event_sync_lookahead_and_prefill_workspace(
    tmp_path: Path,
):
    """Verify (1) pre-staged topk_ids + captured RouterLookaheadPredictor run
    bit-exactly with zero event syncs and update empirical lookahead table, and
    (2) TileLangExperts.workspace_shapes reserves prefill y_all bytes."""
    from spark_ds41.expert_slots.cache import RouterLookaheadPredictor
    from spark_ds41.tilelang.moe_experts import (
        TileLangExperts,
        _run_breakable_slot_cache,
    )

    hidden = 256
    intermediate = 128
    topk = 2
    total_slots = 12

    w0 = _make_random_weights(12, hidden, intermediate, seed=8201)
    w1 = _make_random_weights(12, hidden, intermediate, seed=8202)
    ref_plan = MoeExpertsV41Plan(
        12, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan = MoeExpertsV41Plan(
        12,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    ref_w0 = ref_plan.prepare_weights(*w0)
    ref_w1 = ref_plan.prepare_weights(*w1)

    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(
        tmp_path / "ps_l0.pack", meta, *pool_plan.prepare_weights(*w0)
    )
    p1 = pack_layer_experts(
        tmp_path / "ps_l1.pack", meta, *pool_plan.prepare_weights(*w1)
    )

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, prefill_protect_rows=8)
    try:
        v0 = pool.register_layer(meta=meta, pack_path=p0)
        v1 = pool.register_layer(meta=meta, pack_path=p1)
        v0.preload_experts_from_disk([0, 1, 2, 3])
        v1.preload_experts_from_disk([0, 1, 2, 3])

        gate_w = torch.randn(12, hidden, dtype=torch.bfloat16, device="cuda")
        bias = torch.zeros(12, dtype=torch.float32, device="cuda")
        pred = RouterLookaheadPredictor(gate_w, bias, top_k=4, max_rows=32)

        rows = 3
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        ids0 = torch.tensor(
            [[0, 1], [2, 3], [0, 2]], dtype=torch.int32, device="cuda"
        )
        ids1 = torch.tensor(
            [[1, 4], [2, 5], [0, 3]], dtype=torch.int32, device="cuda"
        )
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_ref0 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_got0 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ws = torch.empty(512 * 1024, dtype=torch.uint8, device="cuda")

        assert v0.stage_topk_pre_sync_gpu(ids0) is True
        la_rows = pred.enqueue_captured_gpu(x_bf16, max_pred_rows=8)
        assert la_rows == rows

        ref_plan.run(x_q, ids0, tw, ref_w0, out_ref0)
        _run_breakable_slot_cache(
            v0,
            pool_plan,
            (x_q.rows, x_q.values, x_q.scales),
            ids0,
            tw,
            out_got0,
            ws,
            None,
            None,
            (pred, v1),
            x_bf16,
            1,
            la_rows,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_ref0, out_got0)

        out_ref1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_got1 = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        ref_plan.run(x_q, ids1, tw, ref_w1, out_ref1)
        v1.run(pool_plan, x_q, ids1, tw, out_got1)
        torch.cuda.synchronize()
        assert torch.equal(out_ref1, out_got1)
        # Layer 1 judged layer 0's guess: every candidate not in memory then, on 3 rows.
        assert pool._mod.guess_stats(pool.guess_model())[0] > 0

        # Check workspace_shapes prefill y_all reservation
        from spark_ds41.tilelang import moe as _tl_moe

        fake_exp = SimpleNamespace(
            _plan=pool_plan,
            _slot_cache=v0,
            output_dtype=torch.bfloat16,
            workspace_dtype=lambda dt: dt,
        )
        ws1, ws2, out_sh = TileLangExperts.workspace_shapes(
            fake_exp,
            M=64,
            N=2 * intermediate,
            K=hidden,
            topk=topk,
            global_num_experts=12,
            local_num_experts=12,
            expert_tokens_meta=None,
            activation=None,
        )
        assert ws1 == (0,)
        assert out_sh == (64, hidden)
        base_b = _tl_moe.workspace_bytes(pool_plan.workspace_specs(64))
        aligned_b = (base_b + 255) // 256 * 256
        item_sz = torch.bfloat16.itemsize
        expected_el = (aligned_b + 64 * topk * hidden * 2 + item_sz - 1) // item_sz
        assert ws2 == (expected_el,)
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_phase_aware_circular_layer_distance_eviction_c_and_python_match(
    tmp_path: Path,
):
    """Verify phase-aware circular-layer-distance eviction (d/L + 1/p) evicts
    just-executed layers (cur-1, d=L-1) before imminent layers (cur+1, d=1)
    while still protecting genuinely hotter slots, and matches identically
    between C pool_select_victims and the Python fallback."""
    hidden = 256
    intermediate = 128
    topk = 2
    num_experts = 8
    total_slots = 12

    pool_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)

    packs = []
    for i in range(4):
        w = _make_random_weights(num_experts, hidden, intermediate, seed=9100 + i)
        packs.append(
            pack_layer_experts(
                tmp_path / f"phase_l{i}.bin", meta, *pool_plan.prepare_weights(*w)
            )
        )

    def _run_choice(fast_host: bool) -> tuple[list[int], list[int], list[int]]:
        pool = GlobalExpertSlotPool(
            meta, total_slots=total_slots, lru_window_frac=0.0, pair_eviction=True
        )
        try:
            pool.fast_host_route = fast_host
            views = [pool.register_layer(meta=meta, pack_path=p) for p in packs]
            for v in views:
                v.preload_experts_from_disk([0, 1, 2])
            pool.slot_score[:] = 2.0
            pool.slot_last_call[:] = 100
            pool.slot_probationary[:] = False
            pool.layer_min_floor[:] = 0
            _, victims_eq = pool.allocate_slots(
                1, [5, 6], exclude_view_id=1, stream_synced=True, tick=101
            )
            for s in range(total_slots):
                if pool.slot_owner_layer[s] == 0:
                    pool.slot_score[s] = 20.0
                elif pool.slot_owner_layer[s] == 2:
                    pool.slot_score[s] = 1.0
                elif pool.slot_owner_layer[s] == 3:
                    pool.slot_score[s] = 10.0
            _, victims_hot = pool.allocate_slots(
                1, [7], exclude_view_id=1, stream_synced=True, tick=102
            )
            # Experts that hardly ever run with the current ones go first, though warm.
            pool.pair_gain[3] = 0.01
            owners = pool.slot_owner_layer.copy()
            for s in range(total_slots):  # no ties: C and NumPy break them differently
                if owners[s] == 3:
                    pool.slot_score[s] = 10.0 + s
            _, victims_pair = pool.allocate_slots(
                1, [4, 3], exclude_view_id=1, stream_synced=True, tick=103
            )
            assert (owners[victims_pair] == 3).all()
            return victims_eq, victims_hot, victims_pair
        finally:
            pool.close()

    c_eq, c_hot, c_pair = _run_choice(True)
    py_eq, py_hot, py_pair = _run_choice(False)
    assert sorted(c_eq) == sorted(py_eq)
    assert c_hot == py_hot
    assert sorted(c_pair) == sorted(py_pair)

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, lru_window_frac=0.0)
    try:
        views = [pool.register_layer(meta=meta, pack_path=p) for p in packs]
        for v in views:
            v.preload_experts_from_disk([0, 1, 2])
        pool.slot_score[:] = 2.0
        pool.slot_last_call[:] = 100
        pool.slot_probationary[:] = False
        pool.layer_min_floor[:] = 0
        pre_owners = pool.slot_owner_layer.copy()
        _, vic = pool.allocate_slots(
            1, [5, 6], exclude_view_id=1, stream_synced=True, tick=101
        )
        assert all(int(pre_owners[s]) == 0 for s in vic)

        for s in range(total_slots):
            if pool.slot_owner_layer[s] == 0:
                pool.slot_score[s] = 20.0
            elif pool.slot_owner_layer[s] == 2:
                pool.slot_score[s] = 1.0
            elif pool.slot_owner_layer[s] == 3:
                pool.slot_score[s] = 10.0
        pre_owners2 = pool.slot_owner_layer.copy()
        _, vic2 = pool.allocate_slots(
            1, [7], exclude_view_id=1, stream_synced=True, tick=102
        )
        assert int(pre_owners2[vic2[0]]) == 2
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_runner_up_shadow_heat_and_experts_of_every_row_stay(tmp_path: Path):
    """Verify (1) runner-up shadow heat gives decaying credit without loading
    cold experts or touching slot_last_call, and (2) each row of a step, a draft that
    turns out wrong too, gives its experts the same score and last use."""
    hidden = 256
    intermediate = 128
    topk = 2
    num_experts = 12
    total_slots = 10

    w0 = _make_random_weights(num_experts, hidden, intermediate, seed=9201)
    pool_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    pool_plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(
        tmp_path / "ru_l0.bin", meta, *pool_plan.prepare_weights(*w0)
    )

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, prefill_protect_rows=8)
    try:
        v0 = pool.register_layer(meta=meta, pack_path=p0)
        v0.preload_experts_from_disk([0, 1, 2, 3])
        s2 = int(v0.expert_to_slot_np[2])
        assert s2 >= 0
        pool.slot_last_call[s2] = 77
        v0.expert_scores[2] = 1.0
        pool.slot_score[s2] = 1.0
        misses_before = v0.misses

        credited = v0.record_runner_up_shadow_heat([2, 9], credit=0.25)
        assert credited == 2
        assert v0.misses == misses_before
        assert int(v0.expert_to_slot_np[9]) == -1
        assert pytest.approx(float(v0.expert_scores[9]), abs=1e-5) == 0.25
        assert pytest.approx(float(v0.expert_scores[2]), abs=1e-5) == 1.25
        assert pytest.approx(float(pool.slot_score[s2]), abs=1e-5) == 1.25
        assert int(pool.slot_last_call[s2]) == 77

        s0 = int(v0.expert_to_slot_np[0])
        s3 = int(v0.expert_to_slot_np[3])
        v0.expert_scores[0] = 2.0
        pool.slot_score[s0] = 2.0
        pool.slot_last_call[s0] = 50
        v0.expert_scores[3] = 2.0
        pool.slot_score[s3] = 2.0
        pool.slot_last_call[s3] = 50
        pool.call_counter = 100

        rows = 3
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        ids = torch.tensor([[0, 1], [1, 2], [3, 7]], dtype=torch.int32, device="cuda")
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        v0.run(pool_plan, x_q, ids, tw, out)
        torch.cuda.synchronize()

        decayed_2 = 2.0 * float(pool._decay)
        for expert, slot in ((0, s0), (3, s3)):
            assert float(v0.expert_scores[expert]) == pytest.approx(decayed_2 + 1.0, abs=1e-4)
            assert int(pool.slot_last_call[slot]) > 50
        s7 = int(v0.expert_to_slot_np[7])
        assert s7 >= 0
        assert float(v0.expert_scores[7]) == pytest.approx(1.0, abs=1e-4)
        assert int(pool.slot_last_call[s7]) == int(pool.slot_last_call[s3])
        assert bool(pool.slot_probationary[s7]) is False
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefill_tail64_retention_lookahead_24rows_and_page_cache_drop(
    tmp_path: Path,
):
    """Verify (1) prefill retains experts routed by the final 64 prompt tokens
    resident & non-probationary for decode step 0, (2) RouterLookaheadPredictor
    + scaled_lookahead_budget cover all 24 rows (c=4), (3) default
    meta_staging_slots == 64, and (4) drop_checkpoint_page_cache advises
    both explicit paths and read-only mapped .safetensors files cleanly."""
    import mmap as _mmap

    from spark_ds41.expert_slots.cache import (
        RouterLookaheadPredictor,
        drop_checkpoint_page_cache,
    )

    hidden = 256
    intermediate = 128
    topk = 2
    num_experts = 48
    total_slots = 24

    w0 = _make_random_weights(num_experts, hidden, intermediate, seed=9301)
    ref_plan = MoeExpertsV41Plan(
        num_experts, topk, hidden, intermediate, swiglu_limit=7.0, out_dtype=torch.bfloat16
    )
    pool_plan = MoeExpertsV41Plan(
        num_experts,
        topk,
        hidden,
        intermediate,
        swiglu_limit=7.0,
        out_dtype=torch.bfloat16,
        num_slots=total_slots,
        narrow_codes=False,
        slot_map=True,
    )
    ref_plan.declare_kernels()
    pool_plan.declare_kernels()
    ref_w0 = ref_plan.prepare_weights(*w0)
    meta = ExpertPackMeta.from_plan(pool_plan)
    p0 = pack_layer_experts(
        tmp_path / "tail_l0.bin", meta, *pool_plan.prepare_weights(*w0)
    )

    pool = GlobalExpertSlotPool(meta, total_slots=total_slots, prefill_protect_rows=8)
    try:
        assert pool._requested_meta_staging_slots == 64
        v0 = pool.register_layer(meta=meta, pack_path=p0)
        v0.preload_experts_from_disk([0, 1, 2, 3])

        rows = 128
        ids_list = []
        for r in range(64):
            e_a = 4 + (r * 2) % 36
            e_b = 4 + (r * 2 + 1) % 36
            ids_list.append([e_a, e_b])
        for r in range(64):
            e_a = 40 + (r * 2) % 8
            e_b = 40 + (r * 2 + 1) % 8
            ids_list.append([e_a, e_b])
        ids = torch.tensor(ids_list, dtype=torch.int32, device="cuda")
        x_bf16 = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        x_q = linear.cast_mxfp8(x_bf16)
        tw = torch.softmax(
            torch.randn(rows, topk, dtype=torch.float32, device="cuda"), dim=-1
        )
        out_ref = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        out_got = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")

        ref_plan.run(x_q, ids, tw, ref_w0, out_ref)
        v0.run(pool_plan, x_q, ids, tw, out_got)
        torch.cuda.synchronize()
        assert torch.equal(out_ref, out_got)

        for te in range(40, 48):
            ts = int(v0.expert_to_slot_np[te])
            assert ts >= 0, f"tail expert {te} was not retained after prefill"
            assert bool(pool.slot_probationary[ts]) is False
            assert float(pool.slot_score[ts]) >= 1.0

        gate_w = torch.randn(num_experts, hidden, dtype=torch.bfloat16, device="cuda")
        bias = torch.zeros(num_experts, dtype=torch.float32, device="cuda")
        pred = RouterLookaheadPredictor(gate_w, bias, top_k=6, max_rows=32)
        x24 = torch.randn(24, hidden, dtype=torch.bfloat16, device="cuda")
        n_q = pred.enqueue_captured_gpu(x24)
        assert n_q == 24
        torch.cuda.synchronize()
        ranked, grid = pred.collect_pre_synced_ranked_with_col_cpu(24)
        assert grid is not None and grid.shape == (24, 6)
        assert len(ranked) > 0
        runner_ups = pred.collect_pre_synced_runner_ups_cpu(24)
        assert len(runner_ups) > 0
        cap_c1, _ = pool.scaled_lookahead_budget(2, behind_demand=False)
        cap_c4, inf_c4 = pool.scaled_lookahead_budget(24, behind_demand=False)
        assert cap_c4 > cap_c1
        assert inf_c4 >= 10

        sf_path = tmp_path / "dummy_shard.safetensors"
        sf_path.write_bytes(b"\x5a" * (64 * 1024))
        with open(sf_path, "rb") as f:
            mm = _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ)
            try:
                _ = mm[0]
                n_fadv, n_madv = drop_checkpoint_page_cache([sf_path])
                assert n_fadv >= 1
                assert n_madv >= 1
            finally:
                mm.close()
    finally:
        pool.close()
