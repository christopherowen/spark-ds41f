# SPDX-License-Identifier: Apache-2.0
"""One Spark's rotary position tables in files instead of GPU memory.

The cosines and sines of a million positions take 256 MiB, and there are two such tables. A
request uses the rows up to its own length. GB10's GPU reads pageable memory through the
host's page tables, so a table can lie in a file: its first ``LOCKED_ROWS`` rows stay in memory,
the others are in the page cache, which gives them up when memory is short, and are read ahead
for the requests that come near them. A row that is not there costs the GPU a fault of about a
millisecond and nothing else.
"""

from __future__ import annotations

import logging
import mmap
import os
import queue
import threading
import zlib
from collections.abc import Iterable

import numpy as np
import torch

from spark_ds41.worker.mem_utils import mlock_memory

logger = logging.getLogger("vllm." + __name__)

LOCKED_ROWS = 128 * 1024
AHEAD_ROWS = 8 * 1024  # read past a request's last position
_WRITE_BYTES = 32 << 20


class PositionTable:
    """``[positions, width]`` values as a CUDA tensor over a mapping of an unlinked file."""

    def __init__(
        self, values: torch.Tensor, directory: str, *, locked_rows: int = LOCKED_ROWS
    ) -> None:
        self.rows, width = values.shape
        self.row_bytes = width * values.element_size()
        nbytes = self.rows * self.row_bytes
        fd = os.open(directory, os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
        try:
            step = max(1, _WRITE_BYTES // self.row_bytes)
            for first in range(0, self.rows, step):
                piece = memoryview(values[first : first + step].cpu().contiguous().numpy()).cast("B")
                if os.pwrite(fd, piece, first * self.row_bytes) != piece.nbytes:
                    raise OSError(f"cannot write a position table to {directory}")
            os.fdatasync(fd)  # a clean page can be dropped
            self._map = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        self._bytes = memoryview(self._map)
        base = np.frombuffer(self._map, dtype=np.uint8).ctypes.data
        self.locked_rows = min(self.rows, locked_rows)
        if not mlock_memory(base, self.locked_rows * self.row_bytes):
            logger.warning("The first rows of a position table are not locked in memory")
        self.read(0, self.locked_rows)
        storage = torch._C._construct_storage_from_data_pointer(base, values.device, nbytes)
        self.tensor = torch.empty(0, dtype=values.dtype, device=values.device).set_(
            storage, 0, (self.rows, width), (width, 1)
        )

    def read(self, first: int, end: int) -> None:
        """Bring the rows from ``first`` to ``end`` into memory. The CPU's own loads mark
        the pages as used; without the mark the GPU's first load faults all the same."""
        begin = first * self.row_bytes // mmap.PAGESIZE * mmap.PAGESIZE
        stop = min(end, self.rows) * self.row_bytes
        if begin < stop:
            self._map.madvise(mmap.MADV_WILLNEED, begin, stop - begin)
            zlib.crc32(self._bytes[begin:stop])


def keep_in_file(rotary_emb: torch.nn.Module) -> None:
    """Move the table of ``rotary_emb``, which several layers share, to a file: on one Spark,
    where its memory is worth more as expert slots."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    from spark_ds41.cluster_features import get_expert_offload_config

    config = get_expert_offload_config()
    values = getattr(rotary_emb, "cos_sin_cache", None)
    if (
        not config.enabled
        or not config.cache_dir
        or get_tensor_model_parallel_world_size() != 1
        or not isinstance(values, torch.Tensor)
        or not values.is_cuda
        or getattr(rotary_emb, "position_table", None) is not None
    ):
        return
    os.makedirs(config.cache_dir, exist_ok=True)
    table = PositionTable(values, config.cache_dir)
    rotary_emb.cos_sin_cache = table.tensor
    rotary_emb.position_table = table


class PositionReader:
    """Reads the rows of ``tables`` ahead of the requests that need them."""

    def __init__(self, tables: Iterable[PositionTable]) -> None:
        self.tables = tuple(tables)
        self.locked_rows = min(t.locked_rows for t in self.tables)
        # Per request: a bound of its last position, and the end of what was read for it.
        self._requests: dict[str, list[int]] = {}
        self._wanted: queue.SimpleQueue[tuple[int, int]] = queue.SimpleQueue()
        threading.Thread(target=self._run, name="position-rows", daemon=True).start()

    def add(self, req_id: str, first: int, end: int) -> None:
        """A request whose prompt has ``end`` tokens, ``first`` of them from the cache."""
        self._requests[req_id] = [end, max(first, self.locked_rows)]
        self._extend(self._requests[req_id])

    def advance(self, req_id: str, rows: int) -> None:
        """A step of ``rows`` tokens past the prompt."""
        request = self._requests.get(req_id)
        if request is not None:
            request[0] += rows
            if request[0] + AHEAD_ROWS // 2 > request[1]:
                self._extend(request)

    def drop(self, req_id: str) -> None:
        self._requests.pop(req_id, None)

    def _extend(self, request: list[int]) -> None:
        end = request[0] + AHEAD_ROWS
        if end > request[1]:
            self._wanted.put((request[1], end))
            request[1] = end

    def _run(self) -> None:
        while True:
            first, end = self._wanted.get()
            for table in self.tables:
                table.read(first, end)
