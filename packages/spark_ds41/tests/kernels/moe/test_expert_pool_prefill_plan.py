# SPDX-License-Identifier: Apache-2.0
"""``plan_prefill``: the slots serve the layers that a long prompt's next chunks run."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.cache import (
    ExpertPackMeta,
    GlobalExpertSlotPool,
    pack_layer_experts,
)
from tests.kernels.moe.test_deepseek_v41_expert_slots import _make_random_weights

EXPERTS = 64


def _small_steps(pool, n: int) -> None:
    """``n`` steps, and those beside which the slots get the memory that the ``n`` planned."""
    for _ in range(n):
        pool.prepare_memory(1, prompt_under_way=False)
    while pool._part is not None or pool._parts_back:
        pool.prepare_memory(1, prompt_under_way=False)


def _bare_pool(slots: int = 16, *, layers: int = 4) -> GlobalExpertSlotPool:
    """A pool without a GPU. Slot ``s`` holds expert ``s // layers`` of layer ``s % layers``."""
    pool = GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=slots, device="cpu",
        allocate_on_init=False, defer_allocation=True,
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
    pool._memory_slots_by_mark = [4]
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

    def lend() -> None:
        calls.append("lend")
        pool._lent_to_step, pool.mapped_slots = True, slots - 2

    pool._take_memory_back, pool._release_memory, pool._lend_to_step = back, release, lend
    watched = []
    pool.watch_prompt_cache = lambda rows, prompt: watched.append((rows, prompt, len(calls)))
    pool.prepare_memory(16384, prompt_under_way=True)
    assert calls == []  # the prompt has it already
    for _ in range(10):
        pool.prepare_memory(1, prompt_under_way=True)
    assert calls == []
    for _ in range(cache.MEMORY_BACK_STEPS + cache.MEMORY_BACK_RETRY_STEPS - 1):
        pool.prepare_memory(1, prompt_under_way=False)
    assert calls == ["back"]
    pool.prepare_memory(1, prompt_under_way=False)
    assert calls == ["back", "back"]
    calls.clear()
    pool.prepare_memory(1023, prompt_under_way=False)
    assert calls == []
    for rows in (2000, 4095):  # the buffers always have the rows of these steps
        pool.prepare_memory(rows, prompt_under_way=False)
    assert calls == ["lend"]
    pool.prepare_memory(4096, prompt_under_way=False)
    assert calls == ["lend", "release"]
    # A long step looks at PyTorch's blocks once the slots have given their memory.
    assert watched == [(16384, True, 0), (4096, True, 2)]


def test_the_cache_goes_back_before_the_guards_limit(monkeypatch):
    """The limit follows from the guard, from what other processes may take and from what one
    prompt step took, and each prompt step makes at most one return."""
    gib, mib = 1 << 30, 1 << 20
    least = 2 * gib + cache.COUNT_TAKES + cache.MEMORY_MARGIN
    pool = _bare_pool()
    pool.memory_slots, pool._allocated, pool.mapped_slots = 4, True, pool.total_slots
    pool.guard_bytes = 2 * gib
    held, free, given = [0], [4 * gib], []
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_: held[0])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: held.__setitem__(0, 0))
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: free[0])
    pool._give_cache_back = lambda available, limit: given.append((available, limit))
    pool._lend_to_step = lambda: None
    pool.watch_prompt_cache = lambda rows, prompt: None  # long steps: the next test

    def step(rows: int, takes: int = 0, prompt: bool = True) -> None:
        pool.prepare_memory(rows, prompt_under_way=False, prompt=prompt)
        held[0] += takes

    step(1, prompt=False)
    free[0] = gib  # below the guard already, but PyTorch keeps nothing of a prompt
    step(1, prompt=False)
    assert given == []
    free[0] = 4 * gib
    step(300, 200 * mib)
    step(1, prompt=False)
    assert given == [] and pool._cache_need == 200 * mib
    free[0] = least + 300 * mib
    step(300)  # fits the blocks it finds
    assert given == []
    step(500, 100 * mib)  # more rows than any before: it may take more
    assert given == [(free[0], least + 400 * mib)]
    step(1, prompt=False)
    assert pool._cache_need == 200 * mib and len(given) == 1
    free[0] = least + 100 * mib  # another process takes memory while the engine decodes
    step(1, prompt=False)
    assert given[1:] == [(free[0], least + 200 * mib)]
    for _ in range(3):  # nothing more to give until the next prompt step
        step(1, prompt=False)
    assert len(given) == 2
    # Longer steps have the slots' memory: they do not count, and what they leave goes back
    # with that memory.
    for rows in (4095, 9000):
        step(rows, 4 * gib)
        step(1, prompt=False)
    assert pool._cache_need == 200 * mib and len(given) == 2


def test_a_long_prompt_step_has_room_before_the_guards_limit(monkeypatch):
    """Each length of a chunk leaves PyTorch blocks of its own. They go back before
    the step that could bring the memory to the guard, and never between equal chunks."""
    gib, mib = 1 << 30, 1 << 20
    least = 2 * gib + cache.COUNT_TAKES + cache.MEMORY_MARGIN + cache.LONG_STEP_MARGIN
    pool = _bare_pool()
    assert pool.memory_slots == 0
    pool.guard_bytes = 2 * gib
    total, used, held, peak, top, given = 8 * gib, [0], [0], [0], [0], []
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_: used[0])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: peak[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_: held[0])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_: top[0])

    def reset(*_) -> None:
        peak[0], top[0] = used[0], held[0]

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: total - held[0])

    def back(available: int, limit: int) -> None:
        given.append((available, limit))
        held[0] = used[0]

    pool._give_cache_back = back

    def step(rows: int, takes: int = 0, new: int = 0, prompt: bool = True) -> None:
        """One that has ``takes`` in use at most, ``new`` of it from the driver."""
        pool.watch_prompt_cache(rows, prompt)
        peak[0] = used[0] + takes
        held[0] = top[0] = max(held[0] + new, peak[0])

    held[0] = 7 * gib
    step(8, prompt=False)  # no prompt step yet: this is not theirs
    step(900, 100 * mib)  # not before the pool has its memory
    assert given == [] and pool._prompt_rows == 0
    held[0] = 0
    pool._allocated = True
    step(16432, 2 * gib)
    step(16432, 2 * gib)
    step(9000, 2 * gib, new=gib)
    step(4, prompt=False)
    assert given == [] and held[0] == 3 * gib  # 5 available: enough for 2 more, and the rest
    assert pool._prompt_peaks == {15: 2 * gib}
    step(5000, gib, new=gib + 200 * mib)
    assert given == [(5 * gib, least + 2 * gib)][: len(given)]
    given.clear()
    held[0] = 4 * gib
    step(16432, 2 * gib)
    assert given == [(4 * gib, least + 2 * gib)] and held[0] == 2 * gib
    held[0] = 4 * gib
    for _ in range(3):  # the chunks that follow find their blocks
        step(16432, 2 * gib)
    assert len(given) == 1
    held[0] = total - least + mib  # another process took memory while the engine decodes
    for _ in range(3):
        step(4, prompt=False)
    assert given[1:] == [(least - mib, least)]
    held[0] = total - least + mib
    used[0] = held[0] - mib  # all of it in use: nothing to give
    step(700, 100 * mib)
    assert len(given) == 2
    # An image: what it has in use is not counted as the last prompt step's.
    used[0], held[0] = 0, 3 * gib
    peaks = dict(pool._prompt_peaks)
    pool.before_images()
    assert given[2:] == [(5 * gib, least + cache.IMAGE_MEMORY)] and held[0] == 0
    peak[0] = 3 * gib
    pool.after_images()
    assert pool._prompt_rows == 0  # the next step finds no blocks, whatever its length
    step(700, 100 * mib)
    step(1, prompt=False)
    pool._note_prompt_peak()
    assert pool._prompt_peaks == peaks | {10: 100 * mib} and len(given) == 3
    # The blocks that are free do not fit: the step gets more than it uses, and that counts.
    held[0] = 0
    step(16432, 2 * gib, new=3 * gib)
    pool._note_prompt_peak()
    assert pool._prompt_peaks[15] == 3 * gib
    held[0] = total - least - 3 * gib + mib
    step(16440, 2 * gib)
    assert given[3:] == [(least + 3 * gib - mib, least + 3 * gib)]


def test_the_need_of_a_prompt_step_comes_from_steps_no_shorter():
    pool = _bare_pool()
    assert pool._prompt_memory_need(16432) == 0
    pool._prompt_peaks = {10: 300}
    assert [pool._prompt_memory_need(r) for r in (5, 1023, 1024, 4000)] == [300, 300, 600, 1200]
    pool._prompt_peaks[15] = 2000
    assert [pool._prompt_memory_need(r) for r in (1023, 1024, 16432)] == [300, 2000, 2000]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_return_frees_only_what_nobody_uses():
    pool = _bare_pool()
    pool.device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.empty_cache()
    slots = cache._MappedDeviceArray(64 << 20, [32 << 20], pool.device.index)
    slots.map_tail()
    memory = torch.as_tensor(slots, device=pool.device)
    memory.fill_(7)
    used = torch.full((64 << 20,), 3, dtype=torch.uint8, device=pool.device)
    where, before = used.data_ptr(), torch.cuda.memory_reserved()
    for n in (100, 150, 200):
        torch.zeros(n << 20, dtype=torch.uint8, device=pool.device).add_(1)
    assert torch.cuda.memory_reserved() >= before + (450 << 20)
    pool._give_cache_back(0, 0)
    assert torch.cuda.memory_reserved() == before
    assert used.data_ptr() == where and bool((used == 3).all()) and bool((memory == 7).all())


def test_a_long_chunk_takes_more_memory_than_a_usual_one():
    """By its rows. And while one is paused, a usual chunk beside it leaves its memory alone."""
    pool = GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=32, device="cpu", allocate_on_init=False,
        defer_allocation=True, prefill_memory_slots=4, long_chunk_memory_slots=10,
        chunk_row_marks=(32816, 47152, 61488),
    )
    assert pool.mapped_slots == 22  # the start has the memory of the longest step
    pool._allocated = True
    moves = []

    def move(mapped: int, rows: int = 0) -> bool:
        moves.append((mapped, rows))
        pool.mapped_slots = mapped
        return True

    pool._take_memory_back = pool._release_memory = move
    pool.watch_prompt_cache = lambda rows, prompt: None
    pool.prepare_memory(32816, prompt_under_way=True)
    pool.prepare_memory(20000, prompt_under_way=True)
    assert moves == [(28, 32816)]
    pool.prepare_memory(61440, prompt_under_way=True)
    assert moves[1:] == [(22, 61440)]
    pool.prepare_memory(40000, prompt_under_way=True)
    assert moves[2:] == [(25, 40000)]
    pool.prepare_memory(2, prompt_under_way=True, paused_rows=40000)
    pool.prepare_memory(9000, prompt_under_way=True, paused_rows=40000)
    assert len(moves) == 3
    pool.prepare_memory(9000, prompt_under_way=True)
    assert moves[3:] == [(28, 9000)]
    for _ in range(cache.MEMORY_BACK_STEPS):
        pool.prepare_memory(1, prompt_under_way=False)
    assert moves[4:] == [(32, 0)]
    # The chunk before a long one gives a little more, for the rows that are read ahead.
    pool.prepare_memory(32816, prompt_under_way=True)
    pool.prepare_memory(32816, prompt_under_way=True, long_chunk_next=True)
    pool.prepare_memory(61440, prompt_under_way=True)
    pool.prepare_memory(61440, prompt_under_way=True, long_chunk_next=True)
    assert moves[5:] == [(28, 32816), (27, 32816), (22, 61440)]


def test_the_last_layers_of_a_long_chunk_have_more_slots(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    pool = GlobalExpertSlotPool(
        SimpleNamespace(num_experts=EXPERTS), total_slots=32, device="cpu", allocate_on_init=False,
        defer_allocation=True, prefill_memory_slots=4, long_chunk_memory_slots=10,
        chunk_row_marks=(32816, 47152, 61488),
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
    pool.watch_prompt_cache = lambda rows, prompt: None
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
            defer_allocation=True, prefill_memory_slots=4, chunk_row_marks=(32816, 47152, 61488), **slots,
        )


def test_at_most_half_of_the_slots_give_their_memory():
    with pytest.raises(ValueError, match="at most half"):
        GlobalExpertSlotPool(
            SimpleNamespace(num_experts=EXPERTS), total_slots=16, allocate_on_init=False, defer_allocation=True,
            prefill_memory_slots=9,
        )


@pytest.mark.parametrize("split", [False, True], ids=["at-once", "split"])
@pytest.mark.parametrize("lend", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_planned_prompt_reads_less_and_computes_the_same(
    tmp_path: Path, lend: bool, split: bool, monkeypatch
):
    from spark_ds41.tilelang import linear, moe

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
            prefill_scratch_in_slots=lend, prefill_memory_slots=away,
            allocate_on_init=False, defer_allocation=True,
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
            for _ in range(8):  # the start's own steps
                pool.prepare_memory(1, prompt_under_way=False)
            assert pool.mapped_slots == slots - away
            pool.resume_first_fill()
            _small_steps(pool, cache.MEMORY_BACK_STEPS)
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
            waits = -sum(v.misses for v in views)

            for left, chunk in reversed(list(enumerate(reversed(chunks[:-1])))):
                pool.prepare_memory(4096, prompt_under_way=True)
                assert pool.mapped_slots == slots - away
                if on:
                    pool.plan_prefill("a", planned, 4096 * left + 200, alone=True)
                assert (pool.prefill_layers == planned) == on
                for lid in range(planned):
                    step(lid, chunk[lid])
            waits += sum(v.misses for v in views)
            ahead = pool.ahead_reads
            assert (pool.lent_slots > 0) == lend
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
            if lend:  # first there is memory for half of the slots
                half = sum(
                    a.missing_bytes(a.nbytes // slots * (slots - away // 2))
                    for a in pool._mapped_arrays
                )
                ends = sum(a.end for a in pool._mapped_arrays)
                with monkeypatch.context() as patch:
                    patch.setattr(pool, "_processes_grow_to", 0)
                    patch.setattr(cache, "cpu_list_bytes", lambda cpu=None: 0)
                    patch.setattr(cache, "long_list_bytes", lambda but=None: 0)
                    patch.setattr(
                        cache, "_mem_available_bytes", lambda: pool.memory_to_leave + half
                        + ends - sum(a.end for a in pool._mapped_arrays)
                    )
                    patch.setattr(cache.prompt_memory, "mapped_tail_bytes", lambda: 0)
                    _small_steps(pool, cache.MEMORY_BACK_STEPS)
                assert slots - away // 2 <= pool.mapped_slots < slots
                for n in (rows, 1, rows // 2):  # with scratch in the slots, and without
                    for lid in range(layers):
                        step(lid, before[lid][:n])
                assert pool.lent_slots == 0
                assert pool.slot_owner_layer[slots - away : pool.mapped_slots].max() >= 0
                assert (pool.slot_owner_layer[pool.mapped_slots :] == -1).all()
            _small_steps(pool, cache.MEMORY_BACK_RETRY_STEPS)
            assert pool.mapped_slots == slots
            if lend:  # a prompt that borrows less
                pool.prepare_memory(rows, prompt_under_way=False)
                assert pool.mapped_slots < slots
                for lid in range(layers):
                    step(lid, chunks[0][lid])
                _small_steps(pool, cache.MEMORY_BACK_STEPS)
                assert pool.mapped_slots == slots
            for lid in range(layers):
                step(lid, decode[lid])
            assert pool._ahead_view == -1 and not pool._w2_pending and pool.lent_slots == 0
            for lid, view in enumerate(views):
                held = np.flatnonzero(view.expert_to_slot_np >= 0)
                where = view.expert_to_slot_np[held]
                assert (pool.slot_owner_layer[where] == lid).all()
                assert (pool.slot_owner_expert[where] == held).all()
            return waits, ahead
        finally:
            pool.close()

    without, _ = serve(False)
    with_plan, ahead = serve(True)
    assert ahead > 0
    # Some of what is read ahead is not needed: that may cost reads, but not more than the plan saves.
    assert with_plan < 0.9 * without and with_plan + ahead < without, (with_plan, ahead, without)


def _reading_pool():
    """Four layers with experts 0 to 11 in slots, and a list of the reads that it queues."""
    pool = _bare_pool(48, layers=4)
    pool.views = [
        SimpleNamespace(
            view_id=i, num_experts=EXPERTS, nowait_decode=False, file_idx=i,
            expert_scores=np.zeros(EXPERTS, dtype=np.float32),
            expert_to_slot_np=np.full(EXPERTS, -1), _ensure_file_registered=lambda i=i: i,
        )
        for i in range(4)
    ]
    for slot in range(48):
        pool.views[slot % 4].expert_to_slot_np[slot // 4] = slot
    sent = []
    pool._reader = object()
    pool._mod = SimpleNamespace(
        BG_TIER_AHEAD=2, enqueue_pool_bg_reads=lambda *a: sent.append(a[1:])
    )
    return pool, sent


@pytest.mark.parametrize(
    ("chunks", "read"),
    [
        ([("a", 100)], 30),
        ([("a", 100), ("a", 100)], 30),  # the layers after a pause, of the same chunk
        ([("a", 100), ("a", 8192)], 8),
        ([("a", 100), ("a", 8192), ("b", 8192)], 30),  # another prompt, its start was cached
    ],
)
def test_after_the_first_chunk_only_what_the_prompt_uses_is_read_ahead(
    monkeypatch, chunks, read
):
    """A large first chunk uses nearly every expert. The later ones miss those that it did not
    use, where the slots hold all the others, and reading them takes slots from other layers."""
    from spark_ds41.expert_slots import cache

    monkeypatch.setattr(cache, "READ_AHEAD_EXPERTS", 30)
    pool, sent = _reading_pool()
    pool.plan_prefill("a", 2, 40000, alone=True)
    pool.prefill_use[1, 12:20] = 5.0
    pool._next_view = 1
    for request, start in chunks:
        pool.start_chunk(request, start)
    assert pool.prefetch_next_target_hotlist_for_prefill(0, rows=8192) == read
    experts = np.frombuffer(sent[0][1], np.int32)
    order = np.frombuffer(sent[0][4], np.float32)
    assert set(experts[np.argsort(-order)][:8].tolist()) == set(range(12, 20))


def test_what_is_read_ahead_takes_no_slot_that_is_still_in_use(monkeypatch):
    """Layer 0 has just started its last wave, in slots 0, 4 and 8. Reading ahead for layer 1
    leaves those alone, and layer 1's own."""
    from spark_ds41.expert_slots import cache

    monkeypatch.setattr(cache, "READ_AHEAD_EXPERTS", 30)  # layers 2 and 3 hold only 24
    pool, sent = _reading_pool()
    pool.plan_prefill("a", 2, 40000, alone=True)
    pool.prefill_use[:2] = 50.0
    pool.prefill_use[1, 30], pool.prefill_use[1, 40] = 90.0, 0.0
    pool._next_view = 1
    running = {0, 4, 8}

    assert pool.prefetch_next_target_hotlist_for_prefill(
        0, rows=4096, protected_slots=running
    ) == 30
    _, experts, slots, _, order, tier = sent[0]
    experts, slots = np.frombuffer(experts, np.int32), np.frombuffer(slots, np.int32)
    assert tier == 2 and 40 not in experts  # nobody used it
    assert (slots % 4 != 1).all() and (slots % 4 == 0).sum() == 6
    assert experts[np.argmax(np.frombuffer(order, np.float32))] == 30  # the likeliest first
    assert not running & set(slots.tolist()) and len(set(slots.tolist())) == slots.size
    assert all(pool.views[0].expert_to_slot_np[s // 4] == s for s in running)
    # Nobody takes an expert for resident before it has arrived.
    assert (pool.views[1].expert_to_slot_np[experts] == -1).all()
    assert {pool.bg_inflight_map[(1, int(e))] for e in experts} == set(slots.tolist())


def _wide_layers(tmp_path: Path, layers: int, experts: int, topk: int):
    from spark_ds41.tilelang import moe

    hidden, inter = 256, 128
    ref_plan = moe.MoeExpertsV41Plan(
        experts, topk, hidden, inter, narrow_codes=False, slot_map=False
    )
    plan = moe.MoeExpertsV41Plan(
        experts, topk, hidden, inter, num_slots=900, narrow_codes=False, slot_map=True
    )
    ref_plan.declare_kernels()
    plan.declare_kernels()
    meta = ExpertPackMeta.from_plan(plan)
    refs, packs = [], []
    for lid in range(layers):
        raw = _make_random_weights(experts, hidden, inter, seed=9500 + lid)
        refs.append(ref_plan.prepare_weights(*raw))
        packs.append(
            pack_layer_experts(tmp_path / f"w{lid}.bin", meta, *plan.prepare_weights(*raw))
        )
    return ref_plan, plan, meta, refs, packs


@pytest.mark.parametrize("planned", [4, 0])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_the_answers_do_not_depend_on_what_is_read_ahead(
    tmp_path: Path, planned: int, monkeypatch: pytest.MonkeyPatch
):
    """Chunks that use nearly all of 384 experts a layer, in slots for 225, with 0, 60 or 128
    of the next layer's read ahead. The layer finds none of them, a part or all in its slots;
    the reader has metadata staging for 16, so more than 64 of them are taken over unstarted."""
    from spark_ds41.expert_slots import cache
    from spark_ds41.tilelang import linear

    layers, experts, topk, rows, slots = 6, 384, 6, 1024, 900
    monkeypatch.setattr(cache, "READ_AHEAD_ANY_ROWS", rows)
    monkeypatch.setattr(cache, "SPLIT_MIN_ROWS", rows)
    ref_plan, plan, meta, refs, packs = _wide_layers(tmp_path, layers, experts, topk)
    gen = torch.Generator(device="cuda").manual_seed(9501)
    x = linear.cast_mxfp8(torch.randn(rows, 256, generator=gen, device="cuda").bfloat16())
    weights = torch.softmax(torch.randn(rows, topk, generator=gen, device="cuda"), dim=-1)
    shared = torch.randn(rows, 256, generator=gen, device="cuda").bfloat16()
    chunks = [
        [
            torch.rand((rows, experts), generator=gen, device="cuda")
            .argsort(dim=1)[:, :topk].to(torch.int32).contiguous()
            for _ in range(layers)
        ]
        for _ in range(4)
    ]
    want = [
        [
            ref_plan.run(
                x, ids, weights, refs[lid],
                torch.empty(rows, 256, dtype=torch.bfloat16, device="cuda"), shared=shared,
            ).clone()
            for lid, ids in enumerate(chunk)
        ]
        for chunk in chunks
    ]

    def serve(ahead: int) -> tuple[int, int, int]:
        monkeypatch.setattr(cache, "READ_AHEAD_EXPERTS", ahead)
        pool = GlobalExpertSlotPool(
            meta, total_slots=slots, half_life_steps=32.0, prefill_protect_rows=8,
            meta_staging_slots=16,
        )
        taken_over = 0
        claim = pool.claim_read_ahead

        def count(*args):
            nonlocal taken_over
            coming, where = claim(*args)
            taken_over = max(taken_over, len(coming))
            return coming, where

        pool.claim_read_ahead = count
        try:
            views = [pool.register_layer(meta=meta, pack_path=p) for p in packs]
            pool.finalize_allocation()
            pool.whole_layers = 4
            for n, chunk in enumerate(chunks):
                pool.plan_prefill("a" if planned else None, planned, 40000, alone=True)
                for lid in range(planned or layers):
                    if (lid + n) % 3 == 1:  # an attention that takes until all has arrived
                        while pool.bg_inflight_map:
                            pool.poll_completed_bg()
                    elif (lid + n) % 3 == 2:  # and one that ends in between
                        for _ in range(40):
                            pool.poll_completed_bg()
                    got = torch.full((rows, 256), float("nan"), dtype=torch.bfloat16, device="cuda")
                    views[lid].run(plan, x, chunk[lid], weights, got, shared=shared)
                    torch.cuda.synchronize()
                    assert torch.equal(got, want[n][lid]), (ahead, n, lid)
                    for view in views:
                        held = np.flatnonzero(view.expert_to_slot_np >= 0)
                        where = view.expert_to_slot_np[held]
                        assert (pool.slot_owner_layer[where] == view.view_id).all()
                        assert (pool.slot_owner_expert[where] == held).all()
            one = torch.empty(1, 256, dtype=torch.bfloat16, device="cuda")
            part = type(x)(*(t[:1] for t in x)) if isinstance(x, tuple) else x[:1]
            pool.plan_prefill(None, 0, 0, alone=True)
            for lid in range(layers):
                views[lid].run(plan, part, chunks[0][lid][:1], weights[:1], one, shared=shared[:1])
                torch.cuda.synchronize()
                assert torch.equal(one, want[0][lid][:1]), (ahead, lid)
            assert pool._ahead_view == -1
            return pool.ahead_reads, taken_over, int(pool._mod.stats(pool._reader)["total_bytes_read"])
        finally:
            pool.close()

    assert serve(0)[:2] == (0, 0)
    few, _, _ = serve(60)
    many, taken_over, _ = serve(128)
    assert 0 < few < many
    if planned:
        assert taken_over > 64


class _Noted:
    """The native reader, with a note of every call that asks for a layer's own reads."""

    def __init__(self, module, notes):
        self._module, self._notes = module, notes

    def __getattr__(self, name):
        return getattr(self._module, name)

    def submit_pool_reads(self, reader, files, experts, *args):
        if experts:
            self._notes.append(("reads", len(experts) // 4))
        return self._module.submit_pool_reads(reader, files, experts, *args)


@pytest.mark.parametrize("ahead", [0, 60])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kernels_start_before_more_reads_while_the_drive_is_busy(
    tmp_path: Path, ahead: int, monkeypatch: pytest.MonkeyPatch
):
    """A layer that misses more than ``KERNELS_BEFORE_READS`` experts asks for them before it
    launches the kernels of those it has: the drive has nothing else to do. While it still reads
    ahead for this layer it has, so there the kernels, which the GPU waits for, come first."""
    from spark_ds41.expert_slots import cache
    from spark_ds41.tilelang import linear

    experts, topk, rows, slots = 384, 6, 1024, 450
    monkeypatch.setattr(cache, "READ_AHEAD_ANY_ROWS", rows)
    monkeypatch.setattr(cache, "READ_AHEAD_EXPERTS", ahead)
    monkeypatch.setattr(cache, "SPLIT_MIN_ROWS", rows)
    _, plan, meta, _, packs = _wide_layers(tmp_path, 3, experts, topk)  # a plan leaves one out
    gen = torch.Generator(device="cuda").manual_seed(9601)
    x = linear.cast_mxfp8(torch.randn(rows, 256, generator=gen, device="cuda").bfloat16())
    weights = torch.softmax(torch.randn(rows, topk, generator=gen, device="cuda"), dim=-1)
    ids = torch.rand((rows, experts), generator=gen, device="cuda").argsort(dim=1)[:, :topk]
    ids = ids.to(torch.int32).contiguous()
    pool = GlobalExpertSlotPool(
        meta, total_slots=slots, half_life_steps=32.0, prefill_protect_rows=8,
        meta_staging_slots=16,
    )
    notes: list[tuple[str, int]] = []
    try:
        views = [pool.register_layer(meta=meta, pack_path=p) for p in packs]
        pool.finalize_allocation()
        views[1].preload_experts_from_disk(list(range(200)))
        pool._mod = _Noted(pool._mod, notes)
        for name in ("run_routed", "run_stripped_scatter"):
            def launch(*args, _run=getattr(plan, name), **kwargs):
                notes.append(("kernels", 0))
                return _run(*args, **kwargs)

            monkeypatch.setattr(plan, name, launch)
        pool.plan_prefill("a", 2, 40000, alone=True)
        assert pool.prefill_layers == 2
        pool.prefill_use[:] = 50.0
        pool._next_view = 1
        reads = pool.prefetch_next_target_hotlist_for_prefill(0, rows=rows)
        assert reads == ahead
        # As when attention ends at once: what was read ahead is still on its way.
        out = torch.empty(rows, 256, dtype=torch.bfloat16, device="cuda")
        views[1].run(plan, x, ids, weights, out)
        torch.cuda.synchronize()
        assert [kind for kind, _ in notes[:2]] == (["kernels", "reads"] if ahead else ["reads", "kernels"])
        assert sum(count for kind, count in notes if kind == "reads") > cache.KERNELS_BEFORE_READS
    finally:
        pool.close()


@pytest.mark.parametrize("kept", [EXPERTS, EXPERTS - 16, 8])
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


@pytest.mark.parametrize(
    "rows,resident,planned,later,layer,wave,limit",
    [
        (16383, 8, True, False, 0, 48, 48),
        (16384, 8, True, False, 0, 48, 8),
        (32768, 8, False, True, 0, 48, 48),
        (32769, 8, False, False, 0, 48, 48),
        (58543, 0, False, True, 0, 48, 48),
        (58543, 8, False, True, 18, 48, 8),
        (58543, 8, False, True, 19, 48, 48),
        (58543, 8, False, True, 25, 48, 48),
        (58543, 8, False, True, 10, 4, 4),
    ],
)
def test_large_continuation_wave_limit(rows, resident, planned, later, layer, wave, limit):
    pool = SimpleNamespace(whole_layers=20, later_chunk=later)
    assert cache._wave_limit(wave, rows, resident, planned, pool, layer) == limit
