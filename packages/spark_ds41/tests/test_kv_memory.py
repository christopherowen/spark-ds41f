# SPDX-License-Identifier: Apache-2.0
"""A KV cache whose end has memory only while requests need it."""

from types import SimpleNamespace

import pytest
import torch

from spark_ds41 import kv_memory
from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker
from vllm.v1.worker import utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

MIB = 1 << 20


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(kv_memory, "kept_bytes", lambda: 64 * MIB)
    monkeypatch.setattr(kv_memory, "_array", lambda: None)
    monkeypatch.setattr(kv_memory, "wanted", True)
    torch.zeros(1, device="cuda")  # CUDA is up before the KV cache
    with kv_memory.allocation():
        yield utils._allocate_kv_cache_buffer(256 * MIB, torch.device("cuda:0"))


def test_only_a_cache_larger_than_what_stays_is_lent(cache):
    small = utils._allocate_kv_cache_buffer(32 * MIB, torch.device("cuda:0"))
    assert small.shape == (32 * MIB,) and small.dtype == cache.dtype == torch.int8
    assert kv_memory.mapped_tail_bytes() == 192 * MIB
    assert not cache.any()


def test_the_end_goes_when_the_slots_take_it_and_comes_back_first(cache, monkeypatch):
    calls = []
    monkeypatch.setattr(
        GlobalExpertSlotPool, "get_active_pool",
        lambda: SimpleNamespace(release_kv_memory=lambda: calls.append("slots")),
    )
    monkeypatch.setattr(
        SparkNVMeOffloadingWorker, "get_active_worker",
        lambda: SimpleNamespace(finish_stores=lambda: calls.append("stores")),
    )
    address = cache.data_ptr()
    cache.fill_(5)
    kv_memory.need(True)
    kv_memory.need(False)
    assert calls == [] and not kv_memory.wanted
    assert kv_memory.mapped_tail_bytes() == 192 * MIB  # until the slots ask for it
    torch.cuda.synchronize()
    free = torch.cuda.mem_get_info()[0]
    kv_memory.unmap_tail()
    kv_memory.unmap_tail()
    assert calls == ["stores"] and kv_memory.mapped_tail_bytes() == 0
    assert torch.cuda.mem_get_info()[0] - free > 150 * MIB
    assert (cache[: 64 * MIB] == 5).all()
    kv_memory.need(True)
    assert calls == ["stores", "slots"] and kv_memory.wanted
    cache[64 * MIB :].fill_(7)
    assert cache.data_ptr() == address
    assert (cache[: 64 * MIB] == 5).all() and (cache[64 * MIB :] == 7).all()
