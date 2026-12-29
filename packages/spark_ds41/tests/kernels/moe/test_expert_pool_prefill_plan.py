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
    answer = [False, True]

    def back() -> bool:
        calls.append("back")
        ok = answer.pop(0)
        pool.mapped_slots = slots if ok else slots - 4
        return ok

    def release() -> None:
        calls.append("release")
        pool.mapped_slots = slots - 4

    def lend() -> None:
        calls.append("lend")
        pool._lent_to_step, pool.mapped_slots = True, slots - 2

    pool._take_memory_back, pool._release_memory, pool._lend_to_step = back, release, lend
    pool.prepare_memory(16384, prompt_under_way=True)
    assert calls == []  # the prompt has it already
    for _ in range(10):
        pool.prepare_memory(1, prompt_under_way=True)
    assert calls == []
    for _ in range(4 + cache.MEMORY_BACK_RETRY_STEPS - 1):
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


def test_the_cache_goes_back_before_the_guards_limit(monkeypatch):
    """The limit follows from the guard, from what other processes may take and from what one
    prompt step took, and each prompt step makes at most one return."""
    gib, mib = 1 << 30, 1 << 20
    least = 2 * gib + cache.OTHERS_MEMORY
    pool = _bare_pool()
    pool.memory_slots, pool._allocated, pool.mapped_slots = 4, True, pool.total_slots
    pool.guard_bytes = 2 * gib
    held, free, given = [0], [4 * gib], []
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_: held[0])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: held.__setitem__(0, 0))
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: free[0])
    pool._give_cache_back = lambda available, limit: given.append((available, limit))
    pool._lend_to_step = pool._release_memory = lambda: None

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


def test_the_last_slots_give_their_memory_when_little_is_available(monkeypatch):
    """After PyTorch's cache, a part at a time, and they come back like those a prompt had."""
    gib, slot = 1 << 30, 64 << 20
    least = 2 * gib + cache.OTHERS_MEMORY
    pool = _bare_pool()
    pool.memory_slots, pool._allocated, pool.mapped_slots = 8, True, pool.total_slots
    pool.guard_bytes, pool._slot_parts = 2 * gib, [8, 14, 16]
    free, lists, calls = [least], [0], []
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: free[0])
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda *_: lists[0])

    def empty() -> None:
        calls.append("lists")
        free[0], lists[0] = free[0] + lists[0], 0

    def unmap(keep: int) -> None:
        calls.append(keep)
        free[0] += (pool.mapped_slots - keep) * slot
        pool.mapped_slots, pool._slot_parts = keep, [p for p in pool._slot_parts if p <= keep]

    monkeypatch.setattr(cache, "empty_cpu_lists", empty)
    pool._unmap_slots, pool._step_slots = unmap, lambda: 2
    pool._take_memory_back = lambda: calls.append("back")
    step = lambda: pool.prepare_memory(1, prompt_under_way=False)
    step()
    assert calls == []  # just enough
    free[0], lists[0] = least - slot, slot
    step()
    assert calls == ["lists"] and pool.mapped_slots == 16
    free[0] -= slot
    step()
    assert calls[1:] == [14] and pool._lent_to_step and free[0] == least + slot
    for _ in range(cache.MEMORY_BACK_STEPS - 2):
        step()
    assert calls[2:] == []
    step()
    assert calls[2:] == ["back"]  # refused here
    free[0] = least - slot
    pool._watch_memory()  # no step runs, and the other process goes on
    assert calls[3:] == [8]
    free[0] = gib
    pool._watch_memory()
    assert calls[4:] == []  # no more to give


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_return_frees_only_what_nobody_uses():
    pool = _bare_pool()
    pool.device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.empty_cache()
    slots = cache._MappedDeviceArray(64 << 20, 32 << 20, pool.device.index)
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
                if on:
                    pool.plan_prefill("a", planned, 4096 * left + 200, alone=True)
                assert (pool.prefill_layers == planned) == on
                for lid in range(planned):
                    step(lid, chunk[lid])
            reads += sum(v.misses for v in views) + pool.ahead_reads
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
                with monkeypatch.context() as patch:
                    patch.setattr(cache, "cpu_list_bytes", lambda cpu=None: 0)
                    patch.setattr(
                        cache, "_mem_available_bytes", lambda: cache.MEMORY_BACK_MIN_AVAILABLE + half
                    )
                    patch.setattr(cache.prompt_memory, "mapped_tail_bytes", lambda: 0)
                    for _ in range(4):
                        pool.prepare_memory(1, prompt_under_way=False)
                assert slots - away // 2 <= pool.mapped_slots < slots
                for n in (rows, 1, rows // 2):  # with scratch in the slots, and without
                    for lid in range(layers):
                        step(lid, before[lid][:n])
                assert pool.lent_slots == 0
                assert pool.slot_owner_layer[slots - away : pool.mapped_slots].max() >= 0
                assert (pool.slot_owner_layer[pool.mapped_slots :] == -1).all()
            for _ in range(cache.MEMORY_BACK_RETRY_STEPS):
                pool.prepare_memory(1, prompt_under_way=False)
            assert pool.mapped_slots == slots
            if lend:  # a prompt that borrows less
                pool.prepare_memory(rows, prompt_under_way=False)
                assert pool.mapped_slots < slots
                for lid in range(layers):
                    step(lid, chunks[0][lid])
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
