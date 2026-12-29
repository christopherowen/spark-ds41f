# SPDX-License-Identifier: Apache-2.0
"""``prefill_next_use``: the slots serve the layers that a long prompt's next chunks run."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    pack_layer_experts,
)
from tests.kernels.moe.test_deepseek_v41_expert_slots import _make_random_weights

EXPERTS = 64


def _bare_pool(slots: int = 16, *, layers: int = 4, on: bool = True) -> GlobalExpertSlotPool:
    """A pool without a GPU. Slot ``s`` holds expert ``s // layers`` of layer ``s % layers``."""
    pool = GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=slots, device="cpu",
        allocate_on_init=False, defer_allocation=True, prefill_next_use=on,
    )
    pool.slot_ready_np = np.ones(slots, dtype=np.uint8)
    pool._free_slots = []
    pool._n_target_views = layers
    pool.slot_owner_layer[:] = np.arange(slots) % layers
    pool.slot_owner_expert[:] = np.arange(slots) // layers
    return pool


def test_a_plan_starts_with_enough_to_come_and_ends_with_a_decode_step():
    pool = _bare_pool()
    pool.plan_prefill("a", 2, 4095, alone=True)
    assert pool.prefill_layers == 0  # the rest does not pay for the slots
    pool.plan_prefill("a", 2, 4096, alone=True)
    assert pool.prefill_layers == 2
    pool.plan_prefill("a", 2, 200, alone=False)  # going on, and nobody decoded in between
    assert pool.prefill_layers == 2
    pool.plan_prefill("b", 2, 200, alone=False)  # another prompt starts afresh
    assert pool.prefill_layers == 0
    pool.plan_prefill("b", 2, 40000, alone=False)
    assert pool.prefill_layers == 2
    pool.decode_steps += 1
    pool.plan_prefill("b", 2, 30000, alone=False)
    assert pool.prefill_layers == 0
    pool.plan_prefill("b", 2, 20000, alone=False)
    assert pool.prefill_layers == 2
    pool.plan_prefill(None, 0, 0, alone=True)  # the last chunk, or a decode step
    assert pool.prefill_layers == 0
    pool.plan_prefill("b", 4, 40000, alone=True)  # it runs every layer
    assert pool.prefill_layers == 0
    off = _bare_pool(on=False)
    off.plan_prefill("a", 2, 40000, alone=True)
    assert off.prefill_layers == 0


def test_victims_are_the_slots_the_prompt_misses_least():
    pool = _bare_pool()
    pool.plan_prefill("a", 2, 40000, alone=True)
    pool.prefill_use[:2] = 50.0
    pool.prefill_use[0, 3] = 0.1  # slot 12: hardly used
    pool.slot_score[2], pool.slot_score[3] = 9.0, 0.5  # layers 2 and 3 are not planned
    pool.slot_probationary[5] = True
    pool.slot_owner_layer[8] = -1
    pool._next_view = 1

    order = [pool._next_use_victims(n, [])[-1:] for n in range(1, 4)]
    assert order[0] == [8]
    assert set(pool._next_use_victims(2, [])) == {8, 5}
    # Then all of layers 2 and 3, the one with the most decode use last.
    assert set(pool._next_use_victims(9, [])) == {8, 5, 3, 6, 7, 10, 11, 14, 15}
    assert set(pool._next_use_victims(10, [])) - set(pool._next_use_victims(9, [])) == {2}
    assert set(pool._next_use_victims(11, [])) - set(pool._next_use_victims(10, [])) == {12}
    # Layer 0 runs after layer 1, so its experts go before layer 1's.
    assert set(pool._next_use_victims(13, [])) - set(pool._next_use_victims(11, [])) == {0, 4}
    assert 8 not in pool._next_use_victims(3, [8])
    assert pool._next_use_victims(17, []) is None and pool._next_use_victims(16, [8]) is None

    pool.slot_ready_np[8] = 0  # being read
    assert 8 not in pool._next_use_victims(15, [])


def _start_prompt(pool: GlobalExpertSlotPool, step: str, layers: int, rows: int) -> None:
    """A step of one prompt with ``rows`` rows, 8 of them from layer ``layers`` on."""
    pool.start_prompt(step, np.array([rows]), layers, np.array([8]), answering=False)


def test_the_last_chunk_reads_back_what_the_later_layers_lack():
    pool = _bare_pool(2 * EXPERTS)  # as many as the plan's two layers have
    pool.views = [
        SimpleNamespace(
            expert_scores=np.zeros(EXPERTS, dtype=np.float32),
            expert_to_slot_np=np.full(EXPERTS, -1),
        )
        for _ in range(4)
    ]
    for slot in range(pool.total_slots):
        pool.views[slot % 4].expert_to_slot_np[slot // 4] = slot
    pool.plan_prefill("a", 2, 40000, alone=True)
    pool.plan_prefill("a", 0, 0, alone=True)
    assert (pool.prefill_layers, pool.closing_layers) == (0, 2)

    pool.views[2].expert_scores[[1, 40, 41]] = 5.0, 3.0, 1.0  # expert 1 is in memory
    pool.views[3].expert_scores[[50, 51]] = 4.0, 2.0
    assert pool._experts_to_read_back(0, set()) == {}  # nothing is done yet
    assert pool._experts_to_read_back(1, set()) == {3: [50, 51], 2: [40, 41]}
    spare = set(range(0, 128, 4)) - {0, 4}  # of layer 0's slots only two are free to go
    assert pool._experts_to_read_back(1, spare) == {3: [50], 2: [40]}
    assert pool._experts_to_read_back(2, set()) == {3: [50, 51]}  # layer 2 runs already
    assert pool._experts_to_read_back(3, set()) == {}

    pool.plan_prefill(None, 0, 0, alone=True)
    assert pool.closing_layers == 0
    pool.plan_prefill("a", 2, 40000, alone=True)
    pool.plan_prefill("b", 0, 0, alone=True)  # another prompt's
    assert pool.closing_layers == 0
    pool.plan_prefill("a", 2, 40000, alone=True)
    pool.decode_steps += 1
    pool.plan_prefill("a", 0, 0, alone=False)  # somebody decodes
    assert pool.closing_layers == 0
    small = _bare_pool(2 * EXPERTS - 1)  # the plan's layers do not fit
    small.plan_prefill("a", 2, 40000, alone=True)
    small.plan_prefill("a", 0, 0, alone=True)
    assert small.closing_layers == 0


def test_the_running_layer_keeps_its_experts_while_a_later_ones_are_read():
    """Which experts give their slots to a later layer's depends on the layer that runs."""
    for running, stay in ((0, {0, 2, 4, 6}), (None, {1, 3, 5, 7})):
        pool = _bare_pool(8, layers=2)
        _start_prompt(pool, "last", 1, 4096)
        pool._prompt_need[:, :4] = 0.9  # this step uses all that are there
        pool.views = [SimpleNamespace(expert_scores=np.zeros(EXPERTS)) for _ in range(2)]
        pool._set_owner = lambda *_: None
        gone = []
        pool._clear_owner = gone.append
        _, slots = pool.allocate_slots(
            1, [10, 11, 12, 13], is_prefill=True, stream_synced=True, tick=1, running=running
        )
        assert set(slots) == set(gone) == set(range(8)) - stay


def test_use_is_an_average_over_chunks():
    pool = _bare_pool()
    pool.count_prefill_use(1, np.array([3, 3, 3, 3, 5]))
    pool.count_prefill_use(1, np.array([5]))
    assert pool.prefill_use[1, 3] == 1.0 and pool.prefill_use[1, 5] == 0.75
    assert pool.prefill_use[0].sum() == 0.0


def test_lent_slots_hold_no_experts_until_they_come_back():
    pool = _bare_pool()
    pool.views = [
        SimpleNamespace(expert_to_slot_np=np.full(EXPERTS, -1), nowait_decode=False)
        for _ in range(4)
    ]
    pool._slot_writes = {"w13": [], "w2": []}
    pool.poll_completed_bg = pool.wait_all_pending = lambda: 0
    slots = pool.total_slots
    pool.slot_score[:] = np.arange(slots)[::-1]  # the last slots hold the least used experts
    pool.slot_score[slots - 1] = 99.0  # but for this one
    pool.slot_owner_layer[1] = pool.slot_owner_expert[1] = -1
    kept = (int(pool.slot_owner_layer[-1]), int(pool.slot_owner_expert[-1]))
    pool._free_slots = [1]
    pool._lend_slots(3)
    assert pool.lent_slots == 3 and pool._free_slots == []
    assert (int(pool.slot_owner_layer[1]), int(pool.slot_owner_expert[1])) == kept
    assert pool.slot_score[1] == 99.0
    assert (pool.slot_owner_layer[-3:] == -1).all()
    assert (pool.slot_ready_np[-3:] == 0).all()
    pool._lend_slots(5)  # a larger step borrows more
    assert pool.lent_slots == 5 and (pool.slot_ready_np[: slots - 5] == 1).all()
    pool.return_scratch()
    assert pool.lent_slots == 0 and (pool.slot_ready_np == 1).all()
    assert sorted(pool._free_slots) == list(range(slots - 5, slots))
    with pytest.raises(RuntimeError, match="expert slots"):
        pool._lend_slots(slots)


def test_memory_goes_and_comes_back():
    """The slots start without the memory, and a refusal is not repeated at every step."""
    pool = _bare_pool()
    slots = pool.total_slots
    calls = []
    pool.memory_slots, pool.mapped_slots, pool._allocated = 4, slots - 4, True
    answer = [False, True]

    def back() -> bool:
        calls.append("back")
        ok = answer.pop(0)
        pool.mapped_slots = slots if ok else slots - 4
        return ok

    def release() -> None:
        calls.append("release")
        pool.mapped_slots = slots - 4

    pool._take_memory_back, pool._release_memory = back, release
    pool.prepare_memory(16384, prompt_under_way=True)
    assert calls == []  # the prompt has it already
    for _ in range(10):
        pool.prepare_memory(1, prompt_under_way=True)
    assert calls == []
    for _ in range(4 + 255):
        pool.prepare_memory(1, prompt_under_way=False)
    assert calls == ["back"]
    pool.prepare_memory(1, prompt_under_way=False)
    assert calls == ["back", "back"]
    for rows in (200, 2000, 4095):  # the buffers always have the rows of these steps
        pool.prepare_memory(rows, prompt_under_way=False)
    assert calls == ["back", "back"]
    pool.prepare_memory(4096, prompt_under_way=False)
    assert calls == ["back", "back", "release"]


@pytest.mark.parametrize("option", [{"prefill_scratch_in_slots": True}, {"prefill_memory_slots": 4}])
def test_only_gpu_memory_is_lent(option: dict):
    with pytest.raises(ValueError, match="slot_memory"):
        GlobalExpertSlotPool(
            SimpleNamespace(num_experts=EXPERTS), total_slots=16, allocate_on_init=False, defer_allocation=True,
            **option,
        )


@pytest.mark.parametrize("lend", [False, True])
@pytest.mark.usefixtures("slot_memory")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_planned_prompt_reads_less_and_computes_the_same(
    tmp_path: Path, lend: bool, request: pytest.FixtureRequest
):
    from spark_ds41.tilelang import linear, moe

    if lend and request.getfixturevalue("slot_memory") != "device":
        pytest.skip("only GPU memory is lent")
    layers, planned, slots, topk, hidden, inter, rows = 16, 8, 256, 4, 256, 128, 1024
    if lend:
        hidden, inter = 1024, 512  # so that the scratch takes a quarter of the slots, not most
    ref_plan = moe.MoeExpertsV41Plan(
        EXPERTS, topk, hidden, inter, narrow_codes=False, slot_map=False
    )
    plan = moe.MoeExpertsV41Plan(
        EXPERTS, topk, hidden, inter, num_slots=slots, narrow_codes=False, slot_map=True
    )
    ref_plan.declare_kernels()
    plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(plan)
    refs, packs = [], []
    for lid in range(layers):
        raw = _make_random_weights(EXPERTS, hidden, inter, seed=9300 + lid)
        refs.append(ref_plan.prepare_weights(*raw))
        packs.append(
            pack_layer_experts(tmp_path / f"l{lid}.bin", meta, *plan.prepare_weights(*raw))
        )

    # Every chunk uses about 40 of a layer's experts, 320 in all: more than fit.
    rng = np.random.default_rng(11)
    likely = [rng.permutation(1.0 / np.arange(1, EXPERTS + 1) ** 3.0) for _ in range(layers)]

    def routes(lid: int, n: int) -> torch.Tensor:
        gumbel = rng.gumbel(size=(n, EXPERTS)) + np.log(likely[lid])
        return torch.from_numpy(np.argsort(-gumbel, axis=1)[:, :topk].astype(np.int32)).cuda()

    before = [routes(lid, rows) for lid in range(layers)]
    chunks = [[routes(lid, rows) for lid in range(layers)] for _ in range(6)]
    decode = [routes(lid, 1) for lid in range(layers)]
    x = linear.cast_mxfp8(torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda"))
    tw = torch.softmax(torch.randn(rows, topk, device="cuda"), dim=-1)
    shared = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")

    away = 32 if lend else 0  # slots whose memory the prompt takes

    def serve(on: bool) -> tuple[int, int]:
        pool = GlobalExpertSlotPool(
            meta, total_slots=slots, half_life_steps=32.0, prefill_protect_rows=8,
            prefill_next_use=on, prefill_scratch_in_slots=lend,
            prefill_memory_slots=away,
        )
        try:
            views = [pool.register_layer(meta=meta, pack_path=p) for p in packs]

            def step(lid: int, ids: torch.Tensor) -> None:
                n = ids.shape[0]
                got, want = (
                    torch.empty(n, hidden, dtype=torch.bfloat16, device="cuda") for _ in range(2)
                )
                part = type(x)(*(t[:n] for t in x)) if isinstance(x, tuple) else x[:n]
                views[lid].run(plan, part, ids, tw[:n], got, shared=shared[:n])
                ref_plan.run(part, ids, tw[:n], refs[lid], want, shared=shared[:n])
                torch.cuda.synchronize()
                assert torch.equal(got, want), (on, lid, n)

            pool.finalize_allocation()
            for _ in range(4):
                pool.prepare_memory(1, prompt_under_way=False)
            assert pool.mapped_slots == slots
            for lid in range(layers):
                step(lid, before[lid])
            assert pool._free_slots == []  # the last slots hold experts as well
            for slot in np.flatnonzero(pool.slot_owner_layer >= 0):  # and used in decode
                owner = views[int(pool.slot_owner_layer[slot])]
                owner.expert_scores[int(pool.slot_owner_expert[slot])] = 2.0
                pool.slot_score[slot] = 2.0
                pool.slot_last_call[slot] = 1
            pool.call_counter = 100
            reads = -sum(v.misses for v in views)

            for left, chunk in reversed(list(enumerate(reversed(chunks[:-1])))):
                pool.prepare_memory(4096, prompt_under_way=True)
                assert pool.mapped_slots == slots - away
                pool.plan_prefill("a", planned, 4096 * left + 200, alone=True)
                assert (pool.prefill_layers == planned) == on
                for lid in range(planned):
                    step(lid, chunk[lid])
            reads += sum(v.misses for v in views) + pool.ahead_reads
            ahead = pool.ahead_reads
            assert (pool.lent_slots > 0) == lend
            if on:
                assert int((pool.slot_owner_layer < planned).sum()) == slots
            for _ in range(8):  # a decode step between two chunks takes nothing back
                pool.prepare_memory(1, prompt_under_way=True)
            assert pool.mapped_slots == slots - away
            pool.plan_prefill("a", 0, 0, alone=True)
            assert pool.closing_layers == 0  # the plan's layers do not fit
            for lid in range(layers):
                step(lid, chunks[-1][lid])
            assert pool.ahead_reads == ahead
            pool.plan_prefill(None, 0, 0, alone=True)
            for _ in range(4):
                pool.prepare_memory(1, prompt_under_way=False)
            assert pool.mapped_slots == slots
            for lid in range(layers):
                step(lid, decode[lid])
            assert pool._ahead_view == -1 and not pool._w2_pending and pool.lent_slots == 0
            for lid, view in enumerate(views):
                held = np.flatnonzero(view.expert_to_slot_np >= 0)
                where = view.expert_to_slot_np[held]
                assert (pool.slot_owner_layer[where] == lid).all()
                assert (pool.slot_owner_expert[where] == held).all()
            return reads, ahead
        finally:
            pool.close()

    without, _ = serve(False)
    with_plan, ahead = serve(True)
    assert ahead > 0
    assert with_plan < 0.9 * without, (with_plan, without)


@pytest.mark.parametrize("kept", [EXPERTS, EXPERTS - 16, 8])
@pytest.mark.usefixtures("slot_memory")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_the_ranks_need_not_hold_the_same_experts(tmp_path: Path, kept: int):
    """A prompt's layer on one of two ranks, as ``run_ab_ffn_sp`` runs it: with all its experts
    in memory, in one wave with reads, or in several waves, the exchange gets the same bits.

    The second half of the shared expert's rows is not there before somebody waits for it.
    """
    from spark_ds41.model import kernels
    from spark_ds41.tilelang import linear, moe

    topk, hidden, inter, rows = 6, 5120, 1152, 2048
    raw = _make_random_weights(EXPERTS, hidden, inter, seed=9400)
    settings = dict(swiglu_limit=10.0, out_dtype=torch.float32, world_size=2)
    ref_plan = moe.MoeExpertsV41Plan(EXPERTS, topk, hidden, inter, slot_map=False, **settings)
    plan = moe.MoeExpertsV41Plan(
        EXPERTS, topk, hidden, inter, num_slots=EXPERTS, slot_map=True, **settings
    )
    ref_plan.declare_kernels()
    plan.declare_kernels()
    assert plan._uses_column_strips(rows)
    meta = ExpertPackMeta.from_plan(plan)
    pack = pack_layer_experts(tmp_path / "layer.bin", meta, *plan.prepare_weights(*raw))

    gen = torch.Generator(device="cuda").manual_seed(9401)
    x = linear.cast_mxfp8((torch.randn(rows, hidden, generator=gen, device="cuda") * 0.5).bfloat16())
    ids = torch.rand((rows, EXPERTS), generator=gen, device="cuda").argsort(dim=1)[:, :topk]
    ids = ids.to(torch.int32).contiguous()
    weights = torch.softmax(torch.randn(rows, topk, generator=gen, device="cuda"), dim=-1)
    shared = torch.randn(rows, hidden, generator=gen, device="cuda").bfloat16()
    want = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
    ref_plan.run(x, ids, weights, ref_plan.prepare_weights(*raw), want, shared=shared)

    late, waits = shared.clone(), []
    late[rows // 2 :] = float("nan")

    def wait() -> None:
        if not waits:
            late[rows // 2 :].copy_(shared[rows // 2 :])
        waits.append(1)

    pool = GlobalExpertSlotPool(meta, total_slots=EXPERTS, prefill_protect_rows=8)
    state = kernels._AB_FFN_STATE.set((rows // 4, wait))
    try:
        view = pool.register_layer(meta=meta, pack_path=pack)
        view.preload_experts_from_disk(list(range(kept)))
        combine = view.run(plan, x, ids, weights, None, shared=late)
        assert view.misses == EXPERTS - kept
        assert not hasattr(combine, "_sp_banded_run")  # it would change the exchange
        kernels.wait_shared_rows()  # the exchange, before it adds a rank's rows
        got = torch.full_like(want, float("nan"))
        for start in range(0, rows, rows // 4):
            combine(start, start + rows // 4, got[start : start + rows // 4])
        torch.cuda.synchronize()
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    finally:
        kernels._AB_FFN_STATE.reset(state)
        pool.close()


@pytest.mark.usefixtures("slot_memory")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_the_last_chunk_waits_for_fewer_experts_and_computes_the_same(tmp_path: Path):
    from spark_ds41.tilelang import linear, moe

    layers, planned, slots, topk, hidden, inter, rows = 8, 3, 256, 4, 256, 128, 1024
    ref_plan = moe.MoeExpertsV41Plan(EXPERTS, topk, hidden, inter, narrow_codes=False, slot_map=False)
    plan = moe.MoeExpertsV41Plan(
        EXPERTS, topk, hidden, inter, num_slots=slots, narrow_codes=False, slot_map=True
    )
    ref_plan.declare_kernels()
    plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(plan)
    refs, packs = [], []
    for lid in range(layers):
        raw = _make_random_weights(EXPERTS, hidden, inter, seed=9500 + lid)
        refs.append(ref_plan.prepare_weights(*raw))
        packs.append(pack_layer_experts(tmp_path / f"l{lid}.bin", meta, *plan.prepare_weights(*raw)))
    rng = np.random.default_rng(12)

    def routes(experts: range, n: int) -> torch.Tensor:
        ids = np.stack([rng.permutation(len(experts))[:topk] for _ in range(n)]) + experts.start
        return torch.from_numpy(ids.astype(np.int32)).cuda()

    chunks = [[routes(range(EXPERTS), rows) for _ in range(planned)] for _ in range(2)]
    # The later layers run 32 rows of the last chunk, with 20 experts that decode used too.
    last = [*(routes(range(EXPERTS), rows) for _ in range(planned))]
    last += [routes(range(20), 32) for _ in range(planned, layers)]
    x = linear.cast_mxfp8(torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda"))
    tw = torch.softmax(torch.randn(rows, topk, device="cuda"), dim=-1)

    def serve(request: str) -> tuple[int, int]:
        pool = GlobalExpertSlotPool(
            meta, total_slots=slots, half_life_steps=32.0, prefill_protect_rows=8, prefill_next_use=True
        )
        try:
            views = [pool.register_layer(meta=meta, pack_path=p) for p in packs]

            def step(name: str, routes: list[torch.Tensor]) -> None:
                _start_prompt(pool, name, planned, rows)
                for lid, ids in enumerate(routes):
                    n = ids.shape[0]
                    got, want = (
                        torch.empty(n, hidden, dtype=torch.bfloat16, device="cuda") for _ in "ab"
                    )
                    part = type(x)(*(t[:n] for t in x)) if isinstance(x, tuple) else x[:n]
                    views[lid].run(plan, part, ids, tw[:n], got)
                    ref_plan.run(part, ids, tw[:n], refs[lid], want)
                    torch.cuda.synchronize()
                    assert torch.equal(got, want), (request, name, lid)

            pool.finalize_allocation()
            for view in views[planned:]:
                view.expert_scores[:20] = 5.0
            for i, chunk in enumerate(chunks):
                pool.plan_prefill("a", planned, 40000 - i, alone=True)
                step(f"chunk {i}", chunk)
            pool.plan_prefill(request, 0, 0, alone=True)
            assert (pool.closing_layers > 0) == (request == "a")
            before = -sum(v.misses for v in views), -pool.ahead_reads
            step("last", last)
            return before[0] + sum(v.misses for v in views), before[1] + pool.ahead_reads
        finally:
            pool.close()

    waited, ahead = serve("a")
    alone, none = serve("another")
    assert ahead > 0 and none == 0
    assert waited < alone
