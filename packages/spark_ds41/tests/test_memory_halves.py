"""The slots' memory, sorted by the half of the DRAM that it lies in."""

import ctypes

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import halves
from spark_ds41.expert_slots.cache import (
    MAP_GRANULE,
    _create_memory,
    _MappedDeviceArray,
    _SortedPieces,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _simulated(kind: np.ndarray, gain: float, noise: float):
    rng = np.random.default_rng(1)

    def times(addresses, device):
        k = kind[addresses]
        apart = k[0::2] != k[1::2]
        return 17000 * (1 + gain * apart) * (1 + noise * rng.standard_normal(apart.size))

    return times


@pytest.mark.parametrize("share", [0.55, 0.2])
@pytest.mark.parametrize("noise", [0.02, 0.06])
def test_times_tell_the_halves(share, noise):
    kind = np.random.default_rng(2).random(20000) < share
    score = halves.tell_halves(np.arange(kind.size), _simulated(kind, 0.08, noise))
    right = ((score > 0) == kind).mean()
    assert max(right, 1 - right) > 0.995


def test_memory_without_halves_is_left_alone():
    kind = np.random.default_rng(2).random(20000) < 0.5
    assert halves.tell_halves(np.arange(kind.size), _simulated(kind, 0.0, 0.03)) is None
    one = np.zeros(20000, dtype=bool)
    assert halves.tell_halves(np.arange(one.size), _simulated(one, 0.08, 0.03)) is None
    assert halves.tell_halves(np.arange(100), None) is None


def _free() -> int:
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]


@needs_gpu
def test_sorted_pieces_make_one_array_whose_end_comes_and_goes(monkeypatch):
    count = 96
    seen = {}

    def tell(addresses, *, device):
        seen["addresses"] = addresses
        return np.where(np.arange(count) % 3 == 0, -1.0, 1.0)  # 64 pieces of the first kind

    monkeypatch.setattr(halves, "tell_halves", tell)
    torch.cuda.init()
    before = _free()
    memory = _SortedPieces(count * MAP_GRANULE, 0)
    assert (np.diff(seen["addresses"]) == MAP_GRANULE).all()
    all_of_it = {piece.value for piece in memory.pieces}
    front = memory.take_front(40 * MAP_GRANULE)
    back = memory.take_back(20 * MAP_GRANULE)
    assert len(front) == 40 and len(back) == 20
    assert len({p.value for p in front} | {p.value for p in back}) == 60
    memory.release()
    assert len(all_of_it) == count and not memory.pieces

    array = _MappedDeviceArray(50 * MAP_GRANULE, 40 * MAP_GRANULE, 0, front)
    x = torch.as_tensor(array, device="cuda:0").view(torch.int64)
    array.map_tail()
    x.copy_(torch.arange(x.numel(), device="cuda"))
    # A copy that crosses from one piece to the next.
    at = 7 * MAP_GRANULE // 8 - 1000
    x[at : at + 2000] = torch.arange(2000).cuda()
    torch.cuda.synchronize()
    assert torch.equal(x[at : at + 2000].cpu(), torch.arange(2000))
    array.unmap_tail()
    array.map_tail()
    body = x[: 40 * MAP_GRANULE // 8]
    want = torch.arange(body.numel(), device="cuda")
    want[at : at + 2000] = torch.arange(2000).cuda()
    assert torch.equal(body, want)
    del x, body, want, array
    for piece in back:
        memory._cuda.cuMemRelease(piece)
    torch.cuda.empty_cache()
    assert before - _free() < 64 << 20


@needs_gpu
def test_fewer_pieces_than_the_body_are_its_end():
    cuda = ctypes.CDLL("libcuda.so.1")
    torch.cuda.init()
    pieces = [_create_memory(cuda, MAP_GRANULE, 0) for _ in range(3)]
    array = _MappedDeviceArray(8 * MAP_GRANULE, 8 * MAP_GRANULE, 0, pieces)
    x = torch.as_tensor(array, device="cuda:0")
    x.fill_(7)
    assert (x == 7).all() and len(array._handles) == 4


@needs_gpu
def test_the_kernel_times_every_pair():
    x = torch.ones(300 * MAP_GRANULE, dtype=torch.uint8, device="cuda")
    start = -(-x.data_ptr() // MAP_GRANULE) * MAP_GRANULE
    pieces = start + np.random.default_rng(0).integers(0, 298, 2000) * MAP_GRANULE
    took = halves.pair_times(pieces, torch.device("cuda", 0))
    assert took.shape == (1000,) and (took >= 0).all()
    # 4 MiB at 100 to 2,500 GB/s (the L2 may hold a piece that was read just before).
    assert 1_600 < np.median(took) < 42_000
