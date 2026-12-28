# SPDX-License-Identifier: Apache-2.0
"""The KV cache's memory, whose end the expert slots use while no request needs it.

Only a very long context needs every block of the KV pool. With
``expert_offload.kv_memory_kept_bytes`` the blocks past that size are lent: the scheduler
(``model/lent_blocks.py``) hands them out only when the others do not suffice, and says with
every step whether the workers must have their memory. ``GlobalExpertSlotPool`` gives up the
memory of its last slots for them before that step, and gets it back in a small step after the
last request that used one. The cache's address stays the same, so captured graphs stay valid.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

logger = logging.getLogger("vllm." + __name__)

# The memory behind the KV cache; its tensor owns it.
_array: Callable[[], Any] = lambda: None
# Whether the step that runs may touch any block. So until the scheduler says otherwise: the
# steps before serving use the pool as they like.
wanted = True


def kept_bytes() -> int:
    """The KV cache bytes that always have memory. 0: all of them."""
    from spark_ds41.cluster_features import get_expert_offload_config

    eo = get_expert_offload_config()
    return eo.kv_memory_kept_bytes if eo.enabled else 0


@contextmanager
def allocation() -> Iterator[None]:
    """Inside, vLLM's KV cache buffer is one whose end can come and go."""
    from vllm.v1.worker import utils

    plain = utils._allocate_kv_cache_buffer

    def allocate(raw_size: int, device: torch.device) -> torch.Tensor:
        kept = kept_bytes()
        if device.type != "cuda" or not 0 < kept < raw_size:
            return plain(raw_size, device)
        return _allocate(raw_size, kept, device)

    utils._allocate_kv_cache_buffer = allocate
    try:
        yield
    finally:
        utils._allocate_kv_cache_buffer = plain


def _allocate(nbytes: int, kept: int, device: torch.device) -> torch.Tensor:
    from spark_ds41.expert_slots.cache import _MappedDeviceArray

    global _array, wanted
    index = torch.cuda.current_device() if device.index is None else device.index
    array = _MappedDeviceArray(nbytes, kept, index)
    array.map_tail()
    out = torch.as_tensor(array, device=f"cuda:{index}").view(torch.int8).zero_()
    _array, wanted = weakref.ref(array), True
    logger.info(
        "[kv_memory] %.2f of %.2f GiB of the KV cache are lent to the expert slots",
        array.tail_bytes / 2**30, nbytes / 2**30,
    )
    return out


def need(all_blocks: bool) -> None:
    """Before a step writes any block: whether it, or one after it, may use a lent one."""
    global wanted
    wanted = all_blocks
    array = _array()
    if not all_blocks or array is None or array.tail_mapped:
        return
    from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

    pool = GlobalExpertSlotPool.get_active_pool()
    if pool is not None:
        pool.release_kv_memory()
    array.map_tail()


def mapped_tail_bytes() -> int:
    """The memory that ``unmap_tail`` would free."""
    array = _array()
    return array.tail_bytes if array is not None and array.tail_mapped else 0


def unmap_tail() -> None:
    """The lent blocks lose their memory. The GPU must be idle."""
    array = _array()
    if array is None or not array.tail_mapped:
        return
    from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

    worker = SparkNVMeOffloadingWorker.get_active_worker()
    if worker is not None:
        worker.finish_stores()  # they may still read blocks that no request holds
    array.unmap_tail()
