"""The slots' memory, sorted by the half of the DRAM that it lies in."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import cache, halves
from spark_ds41.expert_slots.cache import (
    MAP_GRANULE,
    ExpertPackMeta,
    GlobalExpertSlotPool,
    _create_memory,
    _MappedDeviceArray,
    _SortedMemory,
)

HIDDEN, INTERMEDIATE = 5120, 2304
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _simulated(kind: np.ndarray, gain: float, noise: float):
    rng = np.random.default_rng(1)

    def times(addresses, device):
        k = kind[addresses]
        apart = k[0::2] != k[1::2]
        return 17000 * (1 + gain * apart) * (1 + noise * rng.standard_normal(apart.size))

    return times


@pytest.mark.parametrize("share", [0.55, 0.2])
@pytest.mark.parametrize("noise", [0.02, 0.05])
def test_times_tell_the_halves(share, noise):
    kind = np.random.default_rng(2).random(20000) < share
    times = _simulated(kind, 0.08, noise)
    known = halves.two_kinds(np.arange(kind.size), times)
    assert all(kind[k].all() or not kind[k].any() for k in known)
    assert kind[known[0][0]] != kind[known[1][0]]
    score = halves.compare(np.arange(kind.size), known, times, sweeps=6)
    assert ((score > 0) == (kind == kind[known[0][0]])).mean() > 0.995


def test_a_piece_is_not_read_twice_in_a_row():
    seen = []

    def times(addresses, device):
        seen.append(addresses[0::2])
        return np.ones(addresses.size // 2)

    halves.compare(np.arange(4000), (np.arange(100), np.arange(100, 200)), times, sweeps=2)
    order = np.concatenate(seen)
    assert order.size == 4 * 4000
    for first, second in zip(seen, seen[1:], strict=False):
        assert np.array_equal(np.sort(second), np.arange(4000))
        assert np.count_nonzero(first == second) < 20


def test_memory_without_halves_is_left_alone():
    kind = np.random.default_rng(2).random(20000) < 0.5
    assert halves.two_kinds(np.arange(kind.size), _simulated(kind, 0.0, 0.03)) is None
    one = np.zeros(20000, dtype=bool)
    assert halves.two_kinds(np.arange(one.size), _simulated(one, 0.08, 0.03)) is None
    assert halves.two_kinds(np.arange(100), None) is None


def _pool(total: int, tail: int) -> GlobalExpertSlotPool:
    meta = ExpertPackMeta.from_plan(
        SimpleNamespace(num_experts=384, hidden=HIDDEN, intermediate=INTERMEDIATE, block_N=128)
    )
    return GlobalExpertSlotPool(
        meta, total_slots=total, slot_memory="device", prefill_memory_slots=tail,
        allocate_on_init=False, defer_allocation=True,
    )


LARGE = _SortedMemory.LARGE


@needs_gpu
def test_sides_lie_apart_and_the_rest_is_freed(monkeypatch):
    """A third of the pieces is of one kind; the other kind, with more, is side 0's."""
    kinds = []

    def two_kinds(at, *, device):
        return at[:1], at[1:2]

    def compare(at, known, *, sweeps, device):
        piece = np.concatenate([np.repeat(np.arange(at.size // 8), 8), np.zeros(at.size % 8, int)])
        kinds.append(np.where(piece % 3 == 0, 0.04, -0.04))
        return kinds[-1]

    monkeypatch.setattr(halves, "two_kinds", two_kinds)
    monkeypatch.setattr(halves, "compare", compare)
    torch.cuda.init()
    made = {}

    def create(cuda, nbytes, device_id):
        handle = _create_memory(cuda, nbytes, device_id)
        made[handle.value] = (len(made), nbytes)
        return handle

    monkeypatch.setattr(cache, "_create_memory", create)
    memory = _SortedMemory(
        [(6 * LARGE + 3 * MAP_GRANULE, 0), (2 * LARGE, 1)], 0, most=12 * LARGE, keep=0
    )
    front = memory.take(6 * LARGE + 3 * MAP_GRANULE, 0)
    back = memory.take(2 * LARGE, 1)
    assert [size for _, size in front] == [LARGE] * 6 + [MAP_GRANULE] * 3
    assert [size for _, size in back] == [LARGE] * 2
    assert all(made[h.value][0] % 3 != 0 for h, size in front if size == LARGE)
    assert all(made[h.value][0] % 3 == 0 for h, _ in back)
    freed, really_free = [], memory._cuda.cuMemRelease
    memory._cuda.cuMemRelease = lambda handle: freed.append(handle.value) or really_free(handle)
    memory.release()
    assert sorted(freed) == sorted(set(made) - {h.value for h, _ in front + back})
    array = _MappedDeviceArray(8 * LARGE, 6 * LARGE + 3 * MAP_GRANULE, 0, front)
    x = torch.as_tensor(array, device="cuda:0").view(torch.int64)
    tail = _SortedMemory([(array.tail_bytes, 0)], 0, most=0, keep=0)
    array.map_tail(tail.take(array.tail_bytes, 0))
    tail.release()
    assert array.tail_mapped
    x.copy_(torch.arange(x.numel(), device="cuda"))
    # Copies from the host that cross from one piece to the next, as the reader makes them.
    for edge in (LARGE, 6 * LARGE, 6 * LARGE + MAP_GRANULE, array.body):
        at = edge // 8 - 1000
        x[at : at + 2000].copy_(torch.arange(2000).pin_memory(), non_blocking=True)
        assert torch.equal(x[at : at + 2000].cpu(), torch.arange(2000))
        x[at : at + 2000] = torch.arange(at, at + 2000, device="cuda")
    torch.cuda.synchronize()
    array.unmap_tail()
    assert not array.tail_mapped
    array.map_tail()
    body = x[: array.body // 8]
    assert torch.equal(body, torch.arange(body.numel(), device="cuda"))
    del x, body, array
    for handle, _ in back:
        memory._cuda.cuMemRelease(handle)


@needs_gpu
def test_it_goes_on_until_it_has_enough_of_each_half(monkeypatch):
    """The first pieces all lie in one half."""
    made = []

    def create(cuda, nbytes, device_id):
        made.append(nbytes)
        return _create_memory(cuda, nbytes, device_id)

    looks = []

    def compare(at, known, *, sweeps, device):
        looks.append(at.size)
        return np.full(at.size, 0.04 if len(looks) < 3 else -0.04)

    monkeypatch.setattr(cache, "_create_memory", create)
    monkeypatch.setattr(halves, "compare", compare)
    torch.cuda.init()
    memory = _SortedMemory([(2 * LARGE, 0), (LARGE, 1)], 0, most=0, keep=0, known=((), ()))
    more = _SortedMemory.MORE // LARGE
    assert made == [LARGE] * (3 + 2 * more) and looks == [8 * 3, 8 * more, 8 * more]
    assert list(memory._score[LARGE]) == [0.04] * (3 + more) + [-0.04] * more
    memory.release()


@needs_gpu
def test_it_stops_before_the_node_runs_out(monkeypatch):
    left, made = [6 * LARGE], []

    def create(cuda, nbytes, device_id):
        made.append(_create_memory(cuda, nbytes, device_id))
        left[0] -= nbytes
        return made[-1]

    monkeypatch.setattr(cache, "_create_memory", create)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: left[0])
    monkeypatch.setattr(cache, "KEEP_TOLERANCE", 0)
    torch.cuda.init()
    freed, release = [], _SortedMemory.release

    def spy(memory):
        freed.extend(handle for free in memory._free.values() for handle in free)
        release(memory)

    monkeypatch.setattr(_SortedMemory, "release", spy)
    with pytest.raises(MemoryError):
        _SortedMemory([(6 * LARGE, 0)], 0, most=0, keep=2 * LARGE)
    assert len(made) == 4 and freed == made
    left[0], made[:] = 6 * LARGE, []
    memory = _SortedMemory([(2 * LARGE, 0)], 0, most=100 * LARGE, keep=2 * LARGE)
    assert len(made) == 4  # two to choose from, and no more
    memory.release()


@needs_gpu
def test_without_room_the_prompt_buffers_keep_their_memory(monkeypatch):
    pool = _pool(total=64, tail=8)
    pool._ensure_allocated()
    calls = []

    def no_room():
        raise MemoryError("no room")

    monkeypatch.setattr(pool, "_map_tails", no_room)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: 100 << 30)
    monkeypatch.setattr(cache.prompt_memory, "back_workspaces", lambda: None)
    monkeypatch.setattr(cache.prompt_memory, "unmap_tails", lambda: calls.append("unmap"))
    monkeypatch.setattr(cache.prompt_memory, "map_tails", lambda: calls.append("map"))
    assert pool._take_memory_back() is False
    assert calls == ["unmap", "map"] and pool.mapped_slots == 56


@needs_gpu
def test_a_small_pool_takes_its_memory_as_it_comes():
    pool = _pool(total=64, tail=8)
    pool.reserve_memory()
    assert all(not pieces for pieces in pool._reserved) and pool._reserved
    pool._ensure_allocated()
    pool._map_tails()
    assert all(array.tail_mapped or not array.tail_bytes for array in pool._mapped_arrays)
    assert not pool._sorted


@needs_gpu
def test_a_pool_has_its_tiles_apart_and_keeps_that_after_a_prompt(monkeypatch):
    """The real thing on a part of this node's memory, with enough slots to tell the halves."""
    available = cache._mem_available_bytes()
    monkeypatch.setattr(cache, "RESERVE_KEEP_AVAILABLE", max(12 << 30, available - (80 << 30)))
    monkeypatch.setattr(cache, "MEMORY_BACK_MIN_AVAILABLE", max(12 << 30, available - (90 << 30)))
    pool = _pool(total=1200, tail=100)
    pool.reserve_memory()
    reserved = sum(size for pieces in pool._reserved for _, size in pieces)
    assert reserved >= sum(n for n, _ in pool._array_slot_bytes()) * 1100
    assert pool.estimated_allocation_bytes() < 1 << 30
    pool._ensure_allocated()
    if not pool._sorted:
        pytest.skip("this node's memory shows no two halves")
    sides = [side for _, side in pool._array_slot_bytes()]
    first = 8 * np.arange(128, dtype=np.int64) << 20
    known = tuple(pool._mapped_arrays[sides.index(k)].address + first for k in (0, 1))

    def right(where) -> list[float]:
        out = []
        for array, side in zip(pool._mapped_arrays, sides, strict=True):
            at = array.address + np.arange(*where(array), 4 << 20, dtype=np.int64)
            if at.size >= 64:
                score = halves.compare(at, known, sweeps=6, device=pool.device)
                out.append(float(((score > 0) == (side == 0)).mean()))
        return out

    assert min(right(lambda a: (0, a.body))) > 0.97
    for _ in range(2):  # as after a long prompt
        pool._map_tails()
        assert min(right(lambda a: (a.body, a.size))) > 0.9
        for array in pool._mapped_arrays:
            array.unmap_tail()


@needs_gpu
def test_the_kernel_times_every_pair():
    x = torch.ones(300 * MAP_GRANULE, dtype=torch.uint8, device="cuda")
    start = -(-x.data_ptr() // MAP_GRANULE) * MAP_GRANULE
    pieces = start + np.random.default_rng(0).integers(0, 298, 2000) * MAP_GRANULE
    took = halves.pair_times(pieces, torch.device("cuda", 0))
    assert took.shape == (1000,) and (took >= 0).all()
    # 4 MiB at 100 to 2,500 GB/s (the L2 may hold a piece that was read just before).
    assert 1_600 < np.median(took) < 42_000
