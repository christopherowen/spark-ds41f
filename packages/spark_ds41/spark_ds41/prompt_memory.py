# SPDX-License-Identifier: Apache-2.0
"""GPU buffers with a row for every token of the largest prompt chunk.

A decode step uses the first few rows of such a buffer. On one Spark the rest is worth more as
expert slots, so with ``expert_offload.prefill_memory_slots`` only the first ``BODY_ROWS`` rows
keep their memory between long prompts. ``GlobalExpertSlotPool.prepare_memory`` gives the other
rows memory before a prompt step of that many rows, and takes it back for the slots afterwards.
Where some chunks are longer than the usual ones (``cluster_features.ChunkSizes``), the rows past
a usual chunk's have memory only for those, and only as many as the chunk has.
The buffer's address stays the same, so captured graphs that use its first rows stay valid.
"""

from __future__ import annotations

import contextlib
import logging
import math
import weakref
from collections.abc import Callable, Sequence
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


class MovableEnd:
    """Memory at one address whose end can come and go.

    ``marks`` are the places, in bytes, where it may end; the last is ``size``. It never ends
    before the first one, the ``body``. Nothing may use what lies past the end, and the GPU
    must be idle when it moves down. ``_map`` and ``_unmap`` bring and free what lies between
    two marks.
    """

    marks: list[int]
    end: int

    def _set_marks(self, marks: Sequence[int], size: int, granule: int) -> None:
        self.size = size
        self.marks = sorted({min(size, -(-max(1, m) // granule) * granule) for m in (*marks, size)})
        self.end = self.marks[0]

    @property
    def body(self) -> int:
        return self.marks[0]

    @property
    def tail_mapped(self) -> bool:
        return self.end > self.body

    def end_for(self, nbytes: int) -> int:
        """Where the memory ends if it is to hold the first ``nbytes``."""
        return next(mark for mark in self.marks if mark >= min(nbytes, self.size))

    def map_to(self, nbytes: int) -> None:
        """End the memory at the first mark that leaves ``nbytes`` of it."""
        target = self.end_for(nbytes)
        while self.end < target:
            mark = self.end_for(self.end + 1)
            self._map(self.end, mark - self.end)
            self.end = mark
        while self.end > target:
            mark = max(m for m in self.marks if m < self.end)
            self._unmap(mark, self.end - mark)
            self.end = mark

    def _map(self, start: int, nbytes: int) -> None:
        raise NotImplementedError

    def _unmap(self, start: int, nbytes: int) -> None:
        raise NotImplementedError


class _ChunkBuffer:
    """The memory behind one ``chunk_buffer`` or workspace; the tensor owns it."""

    def __init__(
        self, array: Any, dtype: torch.dtype, fill: float | None, row_bytes: float
    ) -> None:
        self.array = weakref.ref(array)
        self.dtype = dtype
        self.fill = fill
        self.row_bytes = row_bytes
        self.chunk_marks = tuple(_row_marks()[1:])
        self.body = array.body  # what ``unmap_tail`` leaves

    def map_tail(self, rows: int | None = None) -> None:
        """Give the first ``rows`` rows memory, or all of them."""
        array = self.array()
        start = 0 if array is None else array.end
        target = 0 if array is None else self._end_for(array, rows)
        if target <= start:
            return
        array.map_to(target)
        if self.fill is not None:
            torch.as_tensor(array, device=f"cuda:{array.device_id}")[start:target].view(
                self.dtype
            ).fill_(self.fill)

    def unmap_tail(self, rows: int = 0) -> None:
        """Take the memory of the rows past the first ``rows``, but for the body."""
        array = self.array()
        if array is None:
            return
        target = self._end_for(array, rows)
        if target < array.end:
            array.map_to(target)
        if array.end == array.body:
            array.grow_body(self.body)

    def _end_for(self, array: Any, rows: int | None) -> int:
        if rows is None:
            return array.size
        if rows >= BODY_ROWS:
            # Slot loans change at row boundaries. The next step in the same band
            # will reuse this mapping even if it is larger. Rounding just the bytes
            # could leave the first rows of a band in the preceding allocation.
            rows = next((mark for mark in self.chunk_marks if rows <= mark), None)
            if rows is None:
                return array.size
        return array.end_for(math.ceil(rows * self.row_bytes))

    def keep(self, nbytes: int) -> None:
        """A small step uses the first ``nbytes``: keep their memory between long prompts."""
        if nbytes > self.body:
            logger.info("[prompt_memory] small steps use %.1f MiB of a workspace", nbytes / 2**20)
            self.body = nbytes
            array = self.array()
            if array is not None and array.end == array.body:
                array.grow_body(nbytes)

    def need(self, nbytes: int) -> None:
        """A large step uses the first ``nbytes``, which may be more than its share."""
        array = self.array()
        if array is not None and nbytes > array.end:
            array.map_to(nbytes)


def enabled() -> bool:
    from spark_ds41.cluster_features import get_expert_offload_config

    eo = get_expert_offload_config()
    return eo.enabled and eo.prefill_memory_slots > 0


def _row_marks() -> list[int]:
    """The rows after which the memory of a buffer may end."""
    from spark_ds41.cluster_features import get_chunk_sizes

    return [BODY_ROWS, *(rows for rows in get_chunk_sizes().row_marks() if rows > BODY_ROWS)]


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
    marks = [mark * row_bytes for mark in _row_marks()]
    array = _MappedDeviceArray(rows * row_bytes, marks, index)
    array.map_to(array.size)
    out = torch.as_tensor(array, device=f"cuda:{index}").view(dtype).view(rows, *row_shape)
    if fill is not None:
        out.fill_(fill)
    _buffers.append(_ChunkBuffer(array, dtype, fill, row_bytes))
    return out


class HostRows(MovableEnd):
    """Private host memory ``[rows, row_bytes]`` that the GPU reads in place, locked and
    registered (``lock_for_kernels``). Its bytes from the first of ``marks`` on have memory only
    while a long prompt runs, like the rest of a ``chunk_buffer``."""

    _HUGE = 2 << 20

    def __init__(
        self, rows: int, row_bytes: int, marks: Sequence[int], per_token: int, device: torch.device
    ) -> None:
        import mmap

        import numpy as np

        self.device = device
        self.nbytes = rows * row_bytes
        self._set_marks(marks, -(-self.nbytes // self._HUGE) * self._HUGE, self._HUGE)
        # Zeroing 192 MiB takes 4 ms with huge pages and 27 ms without.
        self._pages = mmap.mmap(-1, self.size + self._HUGE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self._pages.madvise(mmap.MADV_HUGEPAGE)
        start = np.frombuffer(self._pages, dtype=np.uint8).ctypes.data
        self.pointer = -(-start // self._HUGE) * self._HUGE
        self._offset = self.pointer - start
        self._map(0, self.end)
        self.host, self.device_view = (
            torch.empty(0, dtype=torch.uint8, device=where).set_(
                torch._C._construct_storage_from_data_pointer(self.pointer, where, self.nbytes),
                0, (rows, row_bytes), (row_bytes, 1),
            )
            for where in (torch.device("cpu"), device)
        )
        _buffers.append(_ChunkBuffer(self, torch.uint8, None, row_bytes * per_token))

    def _map(self, start: int, nbytes: int) -> None:
        populate_write = 23  # MADV_POPULATE_WRITE, since Linux 5.14
        with contextlib.suppress(OSError):  # then mlock brings its pages
            self._pages.madvise(populate_write, self._offset + start, nbytes)
        lock_for_kernels(self.pointer + start, nbytes)

    def _unmap(self, start: int, nbytes: int) -> None:
        import mmap

        unlock_for_kernels(self.pointer + start, nbytes)
        self._pages.madvise(mmap.MADV_DONTNEED, self._offset + start, nbytes)

    def grow_body(self, nbytes: int) -> None:
        """The body never grows: small steps use no more than ``BODY_ROWS`` rows."""

    def close(self) -> None:
        """Free the memory; the GPU must be done with it."""
        if self.pointer:
            self.map_to(0)
            unlock_for_kernels(self.pointer, self.body)
            self.pointer = 0


def host_rows(rows: int, row_bytes: int, per_token: int, device: torch.device) -> HostRows | None:
    """Host memory for ``per_token`` rows of every token of the largest prompt chunk, or None
    where nothing is lent between long prompts."""
    body = BODY_ROWS * per_token * row_bytes
    if rows * row_bytes - body < MIN_TAIL_BYTES or not enabled():
        return None
    marks = [mark * per_token * row_bytes for mark in _row_marks()]
    return HostRows(rows, row_bytes, marks, per_token, device)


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
    captured graphs and the small steps have asked for, and gets more when a chunk asks for more
    than its rows' share.
    """
    from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

    if not enabled() or not is_workspace_manager_initialized():
        return
    manager = current_workspace_manager()
    if getattr(manager, "_prompt_memory", None) is not None:
        return
    from spark_ds41.cluster_features import get_chunk_sizes
    from spark_ds41.expert_slots.cache import _MappedDeviceArray

    sizes = get_chunk_sizes()
    most = sizes.most_rows or 1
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
        array = _MappedDeviceArray(
            nbytes, [1, *(nbytes * rows // most for rows in sizes.row_marks())], index
        )
        array.map_to(array.size)
        out = torch.as_tensor(array, device=f"cuda:{index}")
        manager._current_workspaces[i] = out
        buffer = _ChunkBuffer(array, torch.uint8, None, nbytes / most)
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
                    array.end == array.body or torch.cuda.is_current_stream_capturing()
                ):
                    buffer.keep(required_bytes)
                buffer.need(required_bytes)
        return workspace

    manager._ensure_workspace_size = ensure_and_keep
    manager._prompt_memory = backed


def mapped_tail_bytes() -> int:
    """The memory that ``unmap_tails`` would free."""
    arrays = [(b.array(), b.body) for b in _buffers]
    return sum(max(0, a.end - max(a.body, body)) for a, body in arrays if a)


def map_tails(rows: int | None = None) -> None:
    """Give every buffer at least its first ``rows`` rows, or all of them."""
    _buffers[:] = [b for b in _buffers if b.array() is not None]
    for buffer in _buffers:
        buffer.map_tail(rows)


def unmap_tails(rows: int = 0) -> None:
    """Leave every buffer its first ``rows`` rows, and never fewer than ``BODY_ROWS``, once no
    kernel uses the others."""
    if _buffers:
        torch.cuda.synchronize()
    for buffer in _buffers:
        buffer.unmap_tail(rows)
