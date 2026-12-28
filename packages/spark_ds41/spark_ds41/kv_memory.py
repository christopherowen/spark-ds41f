# SPDX-License-Identifier: Apache-2.0
"""The KV cache's memory, whose end the expert slots use while no request needs it.

Only a very long context needs every block of the KV pool. With
``expert_offload.kv_memory_kept_bytes`` the blocks past that size are lent, in parts of
``PART_BYTES``: the scheduler (``model/lent_blocks.py``) hands them out only when the others do
not suffice, the first part first, and says with every step how many parts must have their
memory. ``GlobalExpertSlotPool`` gives up the memory of its last slots for them before that
step, and gets it back in a small step after the last request that used them. The cache's
address stays the same, so captured graphs stay valid.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

logger = logging.getLogger("vllm." + __name__)

# About eight expert slots of one Spark, or the text of 150,000 tokens.
PART_BYTES = 128 << 20

# The memory behind the KV cache; its tensor owns it.
_array: Callable[[], Any] = lambda: None
# How many parts the step that runs may touch. So all of them until the scheduler says
# otherwise: the steps before serving use the pool as they like.
wanted = 1 << 30


def kept_bytes() -> int:
    """The KV cache bytes that always have memory. 0: all of them."""
    from spark_ds41.cluster_features import get_expert_offload_config

    eo = get_expert_offload_config()
    return eo.kv_memory_kept_bytes if eo.enabled else 0


def ends(nbytes: int | None) -> list[int]:
    """Where a KV cache of ``nbytes`` ends without a part, with one, and so on."""
    kept = kept_bytes()
    if not nbytes or not 0 < kept < nbytes:
        return [nbytes or 0]
    return [*range(kept, nbytes, PART_BYTES), nbytes]


def slots(nbytes: int | None, slot_bytes: int) -> list[int]:
    """How many expert slots of ``slot_bytes`` the first part takes, the first two, and so on."""
    kept, *rest = ends(nbytes)
    return [-(-(end - kept) // slot_bytes) for end in rest]


@contextmanager
def allocation() -> Iterator[None]:
    """Inside, vLLM's KV cache buffer is one whose end can come and go."""
    from vllm.v1.worker import utils

    plain = utils._allocate_kv_cache_buffer

    def allocate(raw_size: int, device: torch.device) -> torch.Tensor:
        if device.type != "cuda" or len(ends(raw_size)) == 1:
            return plain(raw_size, device)
        return _allocate(raw_size, device)

    utils._allocate_kv_cache_buffer = allocate
    try:
        yield
    finally:
        utils._allocate_kv_cache_buffer = plain


def _allocate(nbytes: int, device: torch.device) -> torch.Tensor:
    from spark_ds41.expert_slots.cache import _MappedDeviceArray

    global _array, wanted
    index = torch.cuda.current_device() if device.index is None else device.index
    kept, *rest = ends(nbytes)
    array = _MappedDeviceArray(nbytes, kept, index, cuts=rest[:-1])
    array.map_tail()
    out = torch.as_tensor(array, device=f"cuda:{index}").view(torch.int8).zero_()
    _array, wanted = weakref.ref(array), len(rest)
    logger.info(
        "[kv_memory] %.2f of %.2f GiB of the KV cache are lent to the expert slots, in %d parts",
        array.tail_bytes / 2**30, nbytes / 2**30, len(rest),
    )
    return out


def need(parts: int) -> None:
    """Before a step writes any block: how many parts it, or one after it, may use."""
    global wanted
    wanted = parts
    array = _array()
    if array is None or not array.missing_bytes(parts):
        return
    from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

    pool = GlobalExpertSlotPool.get_active_pool()
    if pool is not None:
        pool.release_kv_memory(parts)
    array.map_tail(parts)


def idle_bytes() -> int:
    """The memory that ``unmap_idle`` would free."""
    array = _array()
    return array.mapped_bytes(wanted) if array is not None else 0


def unmap_idle() -> None:
    """The parts that no step uses lose their memory. The GPU must be idle."""
    array = _array()
    if array is None or not idle_bytes():
        return
    from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

    worker = SparkNVMeOffloadingWorker.get_active_worker()
    if worker is not None:
        worker.finish_stores()  # they may still read blocks that no request holds
    array.unmap_tail(wanted)
