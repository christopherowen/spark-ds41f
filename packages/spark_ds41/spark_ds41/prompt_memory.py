# SPDX-License-Identifier: Apache-2.0
"""GPU buffers with a row for every token of the largest prompt chunk.

A decode step uses the first few rows of such a buffer. On one Spark the rest is worth more as
expert slots, so with ``expert_offload.prefill_memory_slots`` only the first ``BODY_ROWS`` rows
keep their memory between long prompts. ``GlobalExpertSlotPool.prepare_memory`` gives the other
rows memory before a prompt step of that many rows, and takes it back for the slots afterwards.
The buffer's address stays the same, so captured graphs that use its first rows stay valid.
"""

from __future__ import annotations

import contextlib
import logging
import math
import weakref
from collections.abc import Callable
from typing import Any

import torch

from spark_ds41.worker.mem_utils import lock_for_kernels, unlock_for_kernels

logger = logging.getLogger("vllm." + __name__)

# Steps of fewer rows than this never touch the rest of a buffer, and the slots keep their
# memory during them: a prompt of a few thousand tokens then drops no experts.
BODY_ROWS = 4096
# Smaller tails are not worth their mapping calls.
MIN_TAIL_BYTES = 8 << 20

_buffers: list[_ChunkBuffer] = []
# Called once small steps follow a long prompt, to give back other memory it used.
_trimmers: list[weakref.WeakMethod] = []


class _ChunkBuffer:
    """The memory behind one ``chunk_buffer`` or workspace; the tensor owns it."""

    def __init__(self, array: Any, dtype: torch.dtype, fill: float | None) -> None:
        self.array = weakref.ref(array)
        self.dtype = dtype
        self.fill = fill
        self.body = array.body  # what ``unmap_tail`` leaves

    def map_tail(self) -> None:
        array = self.array()
        if array is None or array.tail_mapped:
            return
        array.map_tail()
        if self.fill is not None:
            torch.as_tensor(array, device=f"cuda:{array.device_id}")[array.body :].view(
                self.dtype
            ).fill_(self.fill)


    def unmap_tail(self) -> None:
        array = self.array()
        if array is not None:
            array.unmap_tail()
            array.grow_body(self.body)

    def keep(self, nbytes: int) -> None:
        """A small step uses the first ``nbytes``: keep their memory between long prompts."""
        if nbytes > self.body:
            logger.info("[prompt_memory] small steps use %.1f MiB of a workspace", nbytes / 2**20)
            self.body = nbytes
            array = self.array()
            if array is not None and not array.tail_mapped:
                array.grow_body(nbytes)


def enabled() -> bool:
    from spark_ds41.cluster_features import get_expert_offload_config

    eo = get_expert_offload_config()
    return eo.enabled and eo.prefill_memory_slots > 0


def rows_beside_the_slots(rows: int) -> int:
    """The largest prompt step of up to ``rows`` rows that runs beside all the expert slots.

    Larger ones take their memory from the last slots (``GlobalExpertSlotPool.prepare_memory``).
    """
    return min(rows, BODY_ROWS - 1) if enabled() else rows


def chunk_buffer(
    rows: int,
    *row_shape: int,
    dtype: torch.dtype,
    device: torch.device | str | None = None,
    fill: float | None = 0,
) -> torch.Tensor:
    """A ``[rows, *row_shape]`` tensor of ``fill`` (``None``: any values).

    Its rows from ``BODY_ROWS`` on are ``fill`` again at the start of every long prompt.
    """
    dev = torch.get_default_device() if device is None else torch.device(device)
    row_bytes = math.prod(row_shape) * dtype.itemsize
    if (
        dev.type != "cuda"
        or (rows - BODY_ROWS) * row_bytes < MIN_TAIL_BYTES
        or not enabled()
    ):
        if fill is None:
            return torch.empty((rows, *row_shape), dtype=dtype, device=dev)
        return torch.full((rows, *row_shape), fill, dtype=dtype, device=dev)
    from spark_ds41.expert_slots.cache import _MappedDeviceArray

    index = torch.cuda.current_device() if dev.index is None else dev.index
    array = _MappedDeviceArray(rows * row_bytes, BODY_ROWS * row_bytes, index)
    array.map_tail()
    out = torch.as_tensor(array, device=f"cuda:{index}").view(dtype).view(rows, *row_shape)
    if fill is not None:
        out.fill_(fill)
    _buffers.append(_ChunkBuffer(array, dtype, fill))
    return out


class HostRows:
    """Private host memory ``[rows, row_bytes]`` that the GPU reads in place, locked and
    registered (``lock_for_kernels``). Its bytes from ``body`` on have memory only while a long prompt
    runs, like the rest of a ``chunk_buffer``."""

    _HUGE = 2 << 20

    def __init__(self, rows: int, row_bytes: int, body: int, device: torch.device) -> None:
        import mmap

        import numpy as np

        self.device = device
        self.nbytes = rows * row_bytes
        self.size = -(-self.nbytes // self._HUGE) * self._HUGE
        self.body = min(self.size, -(-body // self._HUGE) * self._HUGE)
        self.tail_mapped = False
        # Zeroing 192 MiB takes 4 ms with huge pages and 27 ms without.
        self._map = mmap.mmap(-1, self.size + self._HUGE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self._map.madvise(mmap.MADV_HUGEPAGE)
        start = np.frombuffer(self._map, dtype=np.uint8).ctypes.data
        self.pointer = -(-start // self._HUGE) * self._HUGE
        self._offset = self.pointer - start
        self._take(0, self.body)
        self.host, self.device_view = (
            torch.empty(0, dtype=torch.uint8, device=where).set_(
                torch._C._construct_storage_from_data_pointer(self.pointer, where, self.nbytes),
                0, (rows, row_bytes), (row_bytes, 1),
            )
            for where in (torch.device("cpu"), device)
        )
        _buffers.append(_ChunkBuffer(self, torch.uint8, None))

    def _take(self, begin: int, end: int) -> None:
        populate_write = 23  # MADV_POPULATE_WRITE, since Linux 5.14
        if begin < end:
            with contextlib.suppress(OSError):  # then mlock brings its pages
                self._map.madvise(populate_write, self._offset + begin, end - begin)
            lock_for_kernels(self.pointer + begin, end - begin)

    def map_tail(self) -> None:
        if not self.tail_mapped:
            self._take(self.body, self.size)
        self.tail_mapped = True

    def unmap_tail(self) -> None:
        import mmap

        if self.tail_mapped and self.body < self.size:
            unlock_for_kernels(self.pointer + self.body, self.size - self.body)
            self._map.madvise(mmap.MADV_DONTNEED, self._offset + self.body, self.size - self.body)
        self.tail_mapped = False

    def grow_body(self, nbytes: int) -> None:
        """The body never grows: small steps use no more than ``BODY_ROWS`` rows."""

    def close(self) -> None:
        """Free the memory; the GPU must be done with it."""
        if self.pointer:
            self.unmap_tail()
            unlock_for_kernels(self.pointer, self.body)
            self.pointer = 0


def host_rows(rows: int, row_bytes: int, per_token: int, device: torch.device) -> HostRows | None:
    """Host memory for ``per_token`` rows of every token of the largest prompt chunk, or None
    where nothing is lent between long prompts."""
    body = BODY_ROWS * per_token * row_bytes
    if rows * row_bytes - body < MIN_TAIL_BYTES or not enabled():
        return None
    return HostRows(rows, row_bytes, body, device)


def trim_after_prompts(trim: Callable[[], None]) -> None:
    """Have the bound method ``trim`` called when small steps follow a long prompt."""
    if enabled():
        _trimmers.append(weakref.WeakMethod(trim))


def trim() -> None:
    for trimmer in _trimmers:
        if (call := trimmer()) is not None:
            call()


def back_workspaces() -> None:
    """Back vLLM's scratch workspaces the same way, once they have their final size and before
    any graph uses them: when the slots first take their memory, or else before the capture.

    What a small step takes of a workspace does not go by its rows. So each keeps what the
    captured graphs and the small steps have asked for.
    """
    from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

    if not enabled() or not is_workspace_manager_initialized():
        return
    manager = current_workspace_manager()
    if getattr(manager, "_prompt_memory", None) is not None:
        return
    from spark_ds41.expert_slots.cache import _MappedDeviceArray

    backed: dict[int, tuple[torch.Tensor, _ChunkBuffer]] = {}
    for i, workspace in enumerate(manager._current_workspaces):
        if workspace is None or workspace.device.type != "cuda":
            continue
        nbytes, index = workspace.numel(), workspace.device.index
        if nbytes < MIN_TAIL_BYTES:
            continue
        torch.cuda.synchronize(index)
        manager._current_workspaces[i] = workspace = None
        torch.cuda.empty_cache()
        array = _MappedDeviceArray(nbytes, 1, index)
        array.map_tail()
        out = torch.as_tensor(array, device=f"cuda:{index}")
        manager._current_workspaces[i] = out
        buffer = _ChunkBuffer(array, torch.uint8, None)
        _buffers.append(buffer)
        backed[i] = (out, buffer)
    logger.info(
        "[prompt_memory] %d workspaces of %.1f MiB give their memory back between long prompts",
        len(backed),
        sum(out.numel() for out, _ in backed.values()) / 2**20,
    )
    ensure = manager._ensure_workspace_size

    def ensure_and_keep(required_bytes: int, workspace_id: int | None = None) -> torch.Tensor:
        workspace = ensure(required_bytes, workspace_id)
        for out, buffer in backed.values():
            if out is workspace:
                array = buffer.array()
                if array is not None and (
                    not array.tail_mapped or torch.cuda.is_current_stream_capturing()
                ):
                    buffer.keep(required_bytes)
        return workspace

    manager._ensure_workspace_size = ensure_and_keep
    manager._prompt_memory = backed


def mapped_tail_bytes() -> int:
    """The memory that ``unmap_tails`` would free."""
    arrays = [(b.array(), b.body) for b in _buffers]
    return sum(a.size - max(a.body, body) for a, body in arrays if a and a.tail_mapped)


def map_tails() -> None:
    """Give every buffer all of its rows."""
    _buffers[:] = [b for b in _buffers if b.array() is not None]
    for buffer in _buffers:
        buffer.map_tail()


def unmap_tails() -> None:
    """Leave every buffer its first ``BODY_ROWS`` rows. The GPU must be idle."""
    for buffer in _buffers:
        buffer.unmap_tail()
