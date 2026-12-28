# SPDX-License-Identifier: Apache-2.0
"""``prefill_next_use``: the slots serve the layers that a long prompt's next chunks run."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import (
    READ_AHEAD_MAX,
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
    pool.layer_slot_count[:layers] = np.bincount(pool.slot_owner_layer, minlength=layers)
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
    pool.layer_slot_count[0] -= 1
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


def test_the_layers_share_the_slots_of_a_prompt_that_does_not_fit():
    """The first chunk leaves the first layers complete and the last ones with little. A layer
    that then loads its experts takes the slots of the fullest layers that have run."""
    pool = _bare_pool(56, layers=5)
    held = [16, 14, 2, 20, 4]  # layer 2 loads, layer 3 comes next, layer 4 is not planned
    pool.slot_owner_layer[:] = np.repeat(np.arange(5), held)
    pool.slot_owner_expert[:] = np.concatenate([np.arange(n) for n in held])
    pool.layer_slot_count[:5] = held
    pool.plan_prefill("a", 4, 40000, alone=True)
    pool.prefill_use[:4] = 50.0
    pool.prefill_use[1, 5] = 0.5  # an unlikely one goes before all others
    pool._next_view = 3

    def lost(count: int, protected=()) -> list[int]:
        slots = pool._next_use_victims(count, protected)
        assert len(set(slots)) == count and not set(slots) & set(protected)
        return np.bincount(pool.slot_owner_layer[slots], minlength=5).tolist()

    assert lost(4) == [0, 0, 0, 0, 4]
    assert 16 + 5 in pool._next_use_victims(5, [])
    # A share is 13: layer 0 gives until it holds no more than that.
    assert lost(4 + 3) == [2, 1, 0, 0, 4]
    assert lost(4 + 4) == [3, 1, 0, 0, 4]
    # Then the layer's own slots go, and before it those of the layers that ran last. Layer 3
    # runs next and keeps its slots, though it holds the most.
    own = [30, 31]
    assert lost(4 + 4 + 2) == [3, 1, 2, 0, 4]
    assert lost(4 + 4 + 13, own) == [3, 14, 0, 0, 4]
    pool._next_view = 0  # the chunk is over: now layer 3 has the most to give
    assert lost(4 + 1 + 4) == [0, 1, 0, 4, 4]
    # With slots for what is read ahead, the others are shared alike, and those by who ran last.
    pool.drive_slots = 16  # all of layer 0
    assert lost(4 + 1 + 4, range(16)) == [0, 1, 0, 4, 4]
    pool._next_view = 1
    assert np.bincount(pool.slot_owner_layer[pool._next_use_victims(3, [], end=20)]).tolist() == [3]


def test_use_is_an_average_over_chunks():
    pool = _bare_pool()
    pool.count_prefill_use(1, np.bincount([3, 3, 3, 3, 5], minlength=EXPERTS))
    pool.count_prefill_use(1, np.bincount([5], minlength=EXPERTS))
    assert pool.prefill_use[1, 3] == 1.0 and pool.prefill_use[1, 5] == 0.75
    assert pool.prefill_use[0].sum() == 0.0


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_one_count_tells_all_about_a_chunk_s_routes(dtype):
    rng = np.random.default_rng(3)
    ids = np.argsort(rng.random((3000, EXPERTS)), axis=1)[:, :6].astype(dtype)
    ids[ids == 7] = 8  # an expert that nobody uses, and rows that name one twice
    twice = (np.diff(np.sort(ids, axis=1), axis=1) == 0).any(axis=1)
    assert twice.any() and not cache._topk_valid_distinct(ids)
    distinct = ids[~twice]
    assert cache._topk_valid_distinct(distinct)
    ids[5:9, 2:] = -1
    counts = cache._count_routes(ids, EXPERTS)
    assert counts.size == EXPERTS + 1 and counts[0] == 16
    assert (np.flatnonzero(counts[1:]) == np.unique(ids[ids >= 0])).all()
    assert (counts[1:] == np.bincount(ids[ids >= 0], minlength=EXPERTS)).all()
    distinct[-1, -1] = -1
    assert not cache._topk_valid_distinct(distinct)
    assert not cache._topk_valid_distinct(None)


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

    def back(mapped: int) -> bool:
        assert mapped == slots
        calls.append("back")
        ok = answer.pop(0)
        pool.mapped_slots = slots if ok else slots - 4
        return ok

    def release(mapped: int, rows: int) -> None:
        assert (mapped, rows) == (slots - 4, 4096)
        calls.append("release")
        pool.mapped_slots = mapped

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


def test_a_long_chunk_takes_more_memory_than_a_usual_one():
    """And while one is paused, a usual chunk beside it leaves its memory alone."""
    pool = GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=32, device="cpu", allocate_on_init=False,
        defer_allocation=True, slot_memory="device", prefill_memory_slots=4,
        long_chunk_memory_slots=10, usual_chunk_rows=32816,
    )
    assert pool.mapped_slots == 22  # the start has the memory of the longest step
    pool._allocated = True
    moves = []

    def move(mapped: int, rows: int = 0) -> bool:
        moves.append((mapped, rows))
        pool.mapped_slots = mapped
        return True

    pool._take_memory_back = pool._release_memory = move
    pool.prepare_memory(32816, prompt_under_way=True)
    pool.prepare_memory(20000, prompt_under_way=True)
    assert moves == [(28, 32816)]
    pool.prepare_memory(61440, prompt_under_way=True)
    pool.prepare_memory(40000, prompt_under_way=True)
    assert moves[1:] == [(22, 61440)]
    pool.prepare_memory(2, prompt_under_way=True, paused_rows=40000)
    pool.prepare_memory(9000, prompt_under_way=True, paused_rows=40000)
    assert len(moves) == 2
    pool.prepare_memory(9000, prompt_under_way=True)
    assert moves[2:] == [(28, 9000)]
    for _ in range(4):
        pool.prepare_memory(1, prompt_under_way=False)
    assert moves[3:] == [(32, 0)]


def test_the_last_layers_of_a_long_chunk_have_more_slots(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    pool = GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=32, device="cpu", allocate_on_init=False,
        defer_allocation=True, slot_memory="device", prefill_memory_slots=4,
        long_chunk_memory_slots=10, usual_chunk_rows=32816,
    )
    ends = []
    pool._mapped_arrays = [SimpleNamespace(nbytes=3200, map_to=ends.append)]
    pool.slot_ready_np = np.ones(32, dtype=np.uint8)
    pool.slot_ready_np[22:] = 0
    pool._free_slots = []
    pool.end_long_chunk(32816)  # a usual chunk leaves its memory alone
    assert pool.mapped_slots == 22 and ends == []
    pool.end_long_chunk(40000)
    assert pool.mapped_slots == 28 and ends == [2800]
    assert sorted(pool._free_slots) == list(range(22, 28))
    assert pool.slot_ready_np[:28].all() and not pool.slot_ready_np[28:].any()
    pool.end_long_chunk(40000)
    assert pool.mapped_slots == 28 and ends == [2800]
    # The next chunk is a usual one: the buffers give up the rows it does not need.
    kept = []
    monkeypatch.setattr("spark_ds41.prompt_memory.unmap_tails", kept.append)
    pool._allocated = True
    pool.prepare_memory(20000, prompt_under_way=True)
    pool.prepare_memory(20000, prompt_under_way=True)
    assert kept == [20000]


@pytest.mark.parametrize("slots", [{"long_chunk_memory_slots": 0}, {"long_chunk_memory_slots": 3},
                                   {"long_chunk_memory_slots": 17}])
def test_long_chunks_need_their_share_of_the_slots(slots: dict):
    with pytest.raises(ValueError, match="long_chunk_memory_slots"):
        GlobalExpertSlotPool(
            SimpleNamespace(num_experts=EXPERTS), total_slots=32, allocate_on_init=False,
            defer_allocation=True, slot_memory="device", prefill_memory_slots=4,
            usual_chunk_rows=32816, **slots,
        )


@pytest.mark.parametrize(
    "option", [{"prefill_scratch_in_slots": True}, {"prefill_memory_slots": 4}, {"drive_slots": 4}]
)
def test_some_options_need_slots_in_gpu_memory(option: dict):
    with pytest.raises(ValueError, match="slot_memory"):
        GlobalExpertSlotPool(
            SimpleNamespace(num_experts=EXPERTS), total_slots=16, allocate_on_init=False, defer_allocation=True,
            **option,
        )


@pytest.mark.parametrize("split", [False, True], ids=["at-once", "split"])
@pytest.mark.parametrize("lend, drive", [(False, 0), (True, 0), (False, 48), (True, 48)])
@pytest.mark.usefixtures("slot_memory")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_planned_prompt_reads_less_and_computes_the_same(
    tmp_path: Path, lend: bool, drive: int, split: bool, request: pytest.FixtureRequest,
    monkeypatch,
):
    from spark_ds41.tilelang import linear, moe

    if (lend or drive) and request.getfixturevalue("slot_memory") != "device":
        pytest.skip("only GPU memory is lent, or has a part that the drive can write")
    layers, planned, slots, topk, hidden, inter, rows = 16, 8, 256, 4, 256, 128, 1024
    if split:  # a layer that misses any expert starts with those it has
        monkeypatch.setattr(cache, "SPLIT_MIN_ROWS", rows)
        monkeypatch.setattr(cache, "WAIT_FOR_EXPERTS", 0)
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
            prefill_memory_slots=away, drive_slots=drive,
        )
        chosen: list[int] = []  # the slots that read_ahead chose
        allocate = pool.allocate_slots

        def allocate_slots(*args, **kwargs):
            chosen.extend(kwargs.get("victims") or ())
            return allocate(*args, **kwargs)

        pool.allocate_slots = allocate_slots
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
            assert bool(chosen) == (on and drive > 0)
            assert max(chosen, default=0) <= drive
            if on and split:
                assert sum(v.prefill_windows for v in views[:planned]) >= 2 * planned
            if on:
                assert int((pool.slot_owner_layer < planned).sum()) == slots
            for _ in range(8):  # a decode step between two chunks takes nothing back
                pool.prepare_memory(1, prompt_under_way=True)
            assert pool.mapped_slots == slots - away
            pool.plan_prefill(None, 0, 0, alone=True)
            for lid in range(layers):
                step(lid, chunks[-1][lid])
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


def _reading_pool(rows: int = 1000):
    """A pool of four layers without a GPU that notes its reads. Chunks of ``rows`` used the even
    experts of layer 1 a lot and the odd ones never, and expert 0 is in slot 0."""
    pool = _bare_pool(slots=64)
    pool.views = [
        SimpleNamespace(
            view_id=v, num_experts=EXPERTS, expert_to_slot_np=np.full(EXPERTS, -1), nowait_decode=False,
            meta=SimpleNamespace(expert_stride=100), _ensure_file_registered=lambda v=v: v,
        )
        for v in range(4)
    ]
    pool.views[1].expert_to_slot_np[0] = 0
    pool.count_prefill_use(1, 8 * (np.arange(EXPERTS) % 2 == 0), rows)
    pool._prefill_rows[1] = rows
    pool.meta.expert_stride = 100
    read, done = [], [0]
    pool._reader = object()
    pool._mod = SimpleNamespace(
        stats=lambda _: {"total_bytes_read": done[0]},
        submit_pool_reads=lambda _r, _f, experts, slots, *_: read.append(
            (np.frombuffer(experts, np.int32).tolist(), np.frombuffer(slots, np.int32).tolist())
        ),
    )
    pool.allocate_slots = lambda _v, experts, **_: (list(experts), [s + 4 for s in range(len(experts))])
    pool.wait_all_pending = lambda: setattr(pool, "_w2_pending", False)
    return pool, read, done


def test_a_prompt_without_a_plan_reads_ahead_what_such_prompts_use():
    pool, read, _ = _reading_pool()
    likely = [e for e in range(2, EXPERTS, 2)]
    ahead = lambda rows: pool.prefetch_next_target_hotlist_for_prefill(0, rows=rows)
    pool._ahead_budget = 100
    pool.prompt_layers = 1
    pool._w2_pending = True  # what follows layer 0 does not run every row: the old way, which waits
    assert ahead(2000) == 0 and read == []
    pool._w2_pending, pool.prompt_layers = False, 2
    assert ahead(2000) == len(likely)
    experts, slots = read.pop()
    assert sorted(experts) == likely
    assert pool.slot_probationary[slots].all() and pool._ahead_slots == set(slots)
    pool.finish_read_ahead()
    # The same routes from forty times the rows: a small step hardly uses any of them.
    pool._prefill_rows[1] = 80000
    assert ahead(2000) == 0 and read == []


def test_read_ahead_goes_to_the_slots_the_drive_can_write():
    pool, read, _ = _reading_pool()
    pool.allocate_slots = lambda _v, experts, victims, **_: (list(experts), victims)
    pool.drive_slots, pool.prompt_layers, pool._ahead_budget = 24, 2, 10
    pool.slot_probationary[[1, 20, 40]] = True  # what was read ahead for the layer before
    pool.slot_score[:] = 5.0
    pool.slot_score[2:8] = 1.0
    pool.prefetch_next_target_hotlist_for_prefill(0, rows=1024, protected_slots={3, 50})
    experts, slots = read.pop()
    assert len(experts) == len(slots) == 10
    assert {1, 20, 2, 4, 5, 6, 7} < set(slots) < set(range(24)) - {3}
    # No more than there are slots.
    pool._w2_pending, pool._ahead_budget = False, 100
    pool.prefetch_next_target_hotlist_for_prefill(0, rows=1024, protected_slots={3, 50})
    assert set(read.pop()[1]) == set(range(24)) - {3}


def test_slots_the_caller_chose_are_no_longer_free():
    pool = _bare_pool()
    pool.views = [
        SimpleNamespace(
            expert_to_slot_np=np.full(EXPERTS, -1), expert_scores=np.zeros(EXPERTS), nowait_decode=False
        )
        for _ in range(4)
    ]
    pool.slot_owner_layer[2] = pool.slot_owner_expert[2] = -1
    pool._free_slots = [9, 2]
    experts, slots = pool.allocate_slots(
        1, [30, 20], is_prefill=True, stream_synced=True, tick=3, victims=[2, 5]
    )
    assert (experts, slots) == ([20, 30], [2, 5]) and pool._free_slots == [9]
    assert pool.slot_owner_expert[[2, 5]].tolist() == [20, 30]


def test_read_ahead_follows_what_the_drive_gets_done():
    pool, _, done = _reading_pool()
    pool.prompt_layers = 2
    pool._ahead_budget, budgets = 40, []
    for left in (0, 0, 3, 20, 500, 0):
        pool._ahead_view, pool._ahead_end = 1, 100 * left
        pool.finish_read_ahead()
        budgets.append(pool._ahead_budget)
    assert budgets == [50, 62, 62, 42, 8, 12]
    pool._ahead_budget, pool._ahead_view, pool._ahead_end = 150, 1, 0
    pool.finish_read_ahead()
    assert pool._ahead_budget == READ_AHEAD_MAX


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
