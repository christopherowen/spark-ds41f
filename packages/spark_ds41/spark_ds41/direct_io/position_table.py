# SPDX-License-Identifier: Apache-2.0
"""Rotary position tables in host memory of which only the rows in use exist.

The cosines and sines of a million positions take 256 MiB, and there are two such tables. A
request uses the rows up to its own length. So a table's values wait in a file, and the GPU
reads a private copy of the rows in use, which are locked and registered (``lock_for_kernels``)
before the step that needs them is launched: the first ``LOCKED_ROWS`` from the start, more
when a request comes near their end. The GPU never reads the file's own pages: the kernel may
drop those at any time, and the GPU would then wait in the middle of a step. Rows once there
stay, since a step may still be reading them when its request ends.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import weakref
from collections.abc import Iterable

import numpy as np
import torch

from spark_ds41.worker.mem_utils import lock_for_kernels, unlock_for_kernels

logger = logging.getLogger("vllm." + __name__)

LOCKED_ROWS = 128 * 1024
AHEAD_ROWS = 8 * 1024  # locked past a request's last position when more are needed
_DRAFT_ROWS = 64  # more than a step's drafts reach past its last position
_WRITE_BYTES = 32 << 20


def _release(mapping: mmap.mmap, blocks: list[tuple[int, int]]) -> None:
    """Take back what ``lock`` did; ``mapping`` is only named so that it goes last."""
    for address, nbytes in blocks:
        unlock_for_kernels(address, nbytes)


class PositionTable:
    """``[positions, width]`` values as a CUDA tensor, of which the rows up to
    ``locked_rows`` can be read."""

    def __init__(
        self, values: torch.Tensor, directory: str, *, locked_rows: int = LOCKED_ROWS
    ) -> None:
        self.rows, width = values.shape
        self.row_bytes = width * values.element_size()
        nbytes = self.rows * self.row_bytes
        self._fd = os.open(directory, os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
        weakref.finalize(self, os.close, self._fd)
        self._blocks: list[tuple[int, int]] = []  # registered: address and size
        step = max(1, _WRITE_BYTES // self.row_bytes)
        for first in range(0, self.rows, step):
            piece = memoryview(values[first : first + step].cpu().contiguous().numpy()).cast("B")
            if os.pwrite(self._fd, piece, first * self.row_bytes) != piece.nbytes:
                raise OSError(f"cannot write a position table to {directory}")
        os.fdatasync(self._fd)  # a clean page can be dropped
        os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
        # Addresses for every row, memory only for those that ``lock`` fills. A read of another
        # row is an error of the GPU, not a row of zeros.
        self._map = mmap.mmap(-1, nbytes, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self._protect(0, -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE, 0)
        self._bytes = memoryview(self._map)
        self._base = np.frombuffer(self._map, dtype=np.uint8).ctypes.data
        # A registration outlives its mapping, and would then refuse the next one there.
        weakref.finalize(self, _release, self._map, self._blocks).atexit = False
        self._locked_bytes = self.locked_rows = 0
        self.lock(locked_rows)
        storage = torch._C._construct_storage_from_data_pointer(self._base, values.device, nbytes)
        self.tensor = torch.empty(0, dtype=values.dtype, device=values.device).set_(
            storage, 0, (self.rows, width), (width, 1)
        )

    def _protect(self, begin: int, end: int, access: int) -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        base = np.frombuffer(self._map, dtype=np.uint8).ctypes.data
        if libc.mprotect(ctypes.c_void_p(base + begin), ctypes.c_size_t(end - begin), access):
            raise OSError(ctypes.get_errno(), "mprotect of a position table")

    def lock(self, end: int) -> None:
        """Have the rows up to ``end`` in memory for good, or raise."""
        end = min(end, self.rows)
        if end <= self.locked_rows:
            return
        begin, nbytes = self._locked_bytes, self.rows * self.row_bytes
        stop = -(-end * self.row_bytes // mmap.PAGESIZE) * mmap.PAGESIZE
        self._protect(begin, stop, mmap.PROT_READ | mmap.PROT_WRITE)
        at, last = begin, min(stop, nbytes)
        while at < last:
            got = os.preadv(self._fd, [self._bytes[at:last]], at)
            if got <= 0:
                raise OSError("the file of a position table is too short")
            at += got
        os.posix_fadvise(self._fd, begin, last - begin, os.POSIX_FADV_DONTNEED)
        lock_for_kernels(self._base + begin, stop - begin)
        self._blocks.append((self._base + begin, stop - begin))
        self._locked_bytes = stop
        self.locked_rows = min(self.rows, stop // self.row_bytes)


def keep_in_file(rotary_emb: torch.nn.Module) -> None:
    """Move the table of ``rotary_emb``, which several layers share, out of GPU memory: where
    experts are read from the drive, the memory of its unused rows is worth more as their
    slots. Every rank has the whole table and locks the same rows, those of the step's batch.
    A sequence-parallel step reads the positions of its real rows only, never of padding."""
    from spark_ds41.cluster_features import get_expert_offload_config

    config = get_expert_offload_config()
    values = getattr(rotary_emb, "cos_sin_cache", None)
    if (
        not config.reads_into_slots
        or not isinstance(values, torch.Tensor)
        or not values.is_cuda
        or getattr(rotary_emb, "position_table", None) is not None
    ):
        return
    os.makedirs(config.cache_dir, exist_ok=True)
    try:
        table = PositionTable(values, config.cache_dir)
    except (OSError, RuntimeError) as error:
        logger.warning("The position table stays in GPU memory: %s", error)
        return
    rotary_emb.cos_sin_cache = table.tensor
    rotary_emb.position_table = table


class PositionLock:
    """Locks the rows of ``tables`` before the steps that use them."""

    def __init__(self, tables: Iterable[PositionTable]) -> None:
        self.tables = tuple(tables)
        self.locked_rows = min(t.locked_rows for t in self.tables)
        self._past_prompt: dict[str, int] = {}  # per request, a bound of its rows there

    def before_step(self, batch) -> None:
        """``batch`` is about to run: lock what it can use. A prompt's rows are all locked
        with its first chunk."""
        end = 0
        for i in range(batch.num_reqs):
            req_id, prompt = batch.req_ids[i], int(batch.prefill_len_np[i])
            past = self._past_prompt.get(req_id, 0)
            if batch.num_computed_prefill_tokens_np[i] >= prompt:
                past += int(batch.num_scheduled_tokens[i])
                self._past_prompt[req_id] = past
            end = max(end, prompt + past)
        if end + _DRAFT_ROWS <= self.locked_rows:
            return
        end += AHEAD_ROWS
        for table in self.tables:
            table.lock(end)
        self.locked_rows = end

    def drop(self, req_id: str) -> None:
        self._past_prompt.pop(req_id, None)
