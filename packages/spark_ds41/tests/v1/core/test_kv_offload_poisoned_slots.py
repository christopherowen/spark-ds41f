# SPDX-License-Identifier: Apache-2.0
"""A store that meets a faulted request's block takes no slots for the blocks after it."""

from types import SimpleNamespace

import pytest

from spark_ds41.kv_offload.manager import SparkNVMeOffloadingManager
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)

pytestmark = pytest.mark.cpu_test

SLOTS = 16


def _key(name: int, group: int = 0):
    return make_offload_key(name.to_bytes(32, "big"), group)


def _request(name: str):
    return SimpleNamespace(req_id=name, num_prompt_tokens=8192, num_tokens=8192)


def _store(manager, keys, request):
    return manager.prepare_store(keys, request, trigger=StoreTrigger.ON_COMPUTE)


def _finish(manager, plan, request):
    transfer = CompletedTransfer(
        keys=tuple(plan.keys_to_store),
        req_context=request,
        trigger=StoreTrigger.ON_COMPUTE,
        success=True,
    )
    manager.on_step_end(StepEndContext(transfers=(transfer,)))


@pytest.mark.parametrize("groups", [1, 3])
def test_a_poisoned_block_costs_no_slots(groups):
    manager = SparkNVMeOffloadingManager(
        num_slots=SLOTS, slab_bytes=4096, boot_epoch=7, min_offload_tokens=0
    )
    faulted, other, last = _request("faulted"), _request("other"), _request("last")
    shared = [_key(1, group) for group in range(groups)]
    in_flight = _store(manager, shared, faulted)
    rest = [_key(100 + index) for index in range(SLOTS - groups)]
    _finish(manager, _store(manager, rest, last), last)
    manager.invalidate_request_keys(shared, req_id="faulted")

    # The drive is full. The other request shares the block and has one more after it.
    offered = [_key(name, group) for group in range(groups) for name in (1, 2)]
    for _ in range(SLOTS):
        plan = _store(manager, offered, other)
        assert not plan.keys_to_store and list(plan.keys_to_retry) == offered
        assert not plan.evicted_keys
    assert all(manager.lookup(key, None) is LookupResult.HIT for key in rest)

    # Once the faulted save is over, both blocks are stored and every slot is in use.
    _finish(manager, in_flight, faulted)
    plan = _store(manager, offered, other)
    assert list(plan.keys_to_store) == offered and not plan.keys_to_retry
    _finish(manager, plan, other)
    assert all(manager.lookup(key, None) is LookupResult.HIT for key in offered)
    assert manager.num_resident == SLOTS
