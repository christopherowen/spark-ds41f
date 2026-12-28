# SPDX-License-Identifier: Apache-2.0
"""A KV cache whose end has memory only while requests need it."""

from types import SimpleNamespace

import pytest
import torch

from spark_ds41 import kv_memory
from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker
from vllm.v1.worker import utils

MIB = 1 << 20


@pytest.fixture
def kept(monkeypatch):
    monkeypatch.setattr(kv_memory, "kept_bytes", lambda: 64 * MIB)
    monkeypatch.setattr(kv_memory, "PART_BYTES", 50 * MIB)


def test_the_parts_and_their_slots(kept):
    assert kv_memory.ends(256 * MIB) == [n * MIB for n in (64, 114, 164, 214, 256)]
    assert kv_memory.slots(256 * MIB, 17 * MIB) == [3, 6, 9, 12]
    for whole in (None, 0, 40 * MIB, 64 * MIB):
        assert kv_memory.ends(whole) == [whole or 0] and kv_memory.slots(whole, MIB) == []


@pytest.fixture
def cache(kept, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setattr(kv_memory, "_array", lambda: None)
    monkeypatch.setattr(kv_memory, "wanted", 1 << 30)
    torch.zeros(1, device="cuda")  # CUDA is up before the KV cache
    with kv_memory.allocation():
        yield utils._allocate_kv_cache_buffer(256 * MIB, torch.device("cuda:0"))


def test_only_a_cache_larger_than_what_stays_is_lent(cache):
    small = utils._allocate_kv_cache_buffer(32 * MIB, torch.device("cuda:0"))
    assert small.shape == (32 * MIB,) and small.dtype == cache.dtype == torch.int8
    assert kv_memory.wanted == 4 and kv_memory.idle_bytes() == 0
    assert not cache.any()


def test_a_part_goes_when_the_slots_take_it_and_comes_back_first(cache, monkeypatch):
    calls = []
    monkeypatch.setattr(
        GlobalExpertSlotPool, "get_active_pool",
        lambda: SimpleNamespace(release_kv_memory=lambda parts: calls.append(parts)),
    )
    monkeypatch.setattr(
        SparkNVMeOffloadingWorker, "get_active_worker",
        lambda: SimpleNamespace(finish_stores=lambda: calls.append("stores")),
    )
    address = cache.data_ptr()
    cache.fill_(5)
    kv_memory.need(4)
    kv_memory.need(1)
    assert calls == [] and kv_memory.wanted == 1
    assert kv_memory.idle_bytes() == 142 * MIB  # which has memory until the slots ask for it
    torch.cuda.synchronize()
    free = torch.cuda.mem_get_info()[0]
    kv_memory.unmap_idle()
    kv_memory.unmap_idle()
    assert calls == ["stores"] and kv_memory.idle_bytes() == 0
    assert torch.cuda.mem_get_info()[0] - free > 110 * MIB
    assert (cache[: 114 * MIB] == 5).all()
    kv_memory.need(0)
    kv_memory.unmap_idle()
    assert (cache[: 64 * MIB] == 5).all()
    kv_memory.need(2)
    assert calls == ["stores", "stores", 2] and kv_memory.idle_bytes() == 0
    cache[64 * MIB : 164 * MIB].fill_(6)
    kv_memory.need(4)
    assert calls[-1] == 4
    cache[164 * MIB :].fill_(7)
    assert cache.data_ptr() == address
    for value, start, end in ((5, 0, 64), (6, 64, 164), (7, 164, 256)):
        assert (cache[start * MIB : end * MIB] == value).all()
