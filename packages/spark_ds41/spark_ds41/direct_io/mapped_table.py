# SPDX-License-Identifier: Apache-2.0
"""The token table read by the GPU from a mapping of its checkpoint file.

GB10's GPU reads pageable memory through the host's page tables, so a kernel can take the
rows of a step's tokens straight from a read-only mapping of the file. Only rows that were
used take memory, in the page cache, and the kernel drops them when memory is short. A row
that is not there makes the GPU fault and wait for the drive; ``fetch`` reads the rows of a
prompt ahead on a thread of its own, so that happens only for tokens the engine generates
for the first time.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import queue
import threading

import numpy as np
import torch

from spark_ds41.direct_io.weight_transfer import FileTensorSource

logger = logging.getLogger("vllm." + __name__)

_PAGE = mmap.PAGESIZE
_MADV_WILLNEED = 3
_MADV_POPULATE_READ = 22
# The tokenizer numbers its tokens roughly by how often they occur.
COMMON_ROWS = 8192

_libc = ctypes.CDLL(None, use_errno=True)
_libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)


def page_runs(ids: np.ndarray, base: int, row_bytes: int) -> list[tuple[int, int]]:
    """The pages of the rows ``ids`` (sorted, distinct) of a table that starts at address
    ``base``, as (address, length), one run where rows touch the same or adjacent pages."""
    first = (base + ids.astype(np.int64) * row_bytes) // _PAGE
    last = (base + (ids.astype(np.int64) + 1) * row_bytes - 1) // _PAGE
    runs: list[tuple[int, int]] = []
    if not len(ids):
        return runs
    breaks = np.flatnonzero(first[1:] > last[:-1] + 1) + 1
    for begin, end in zip(np.r_[0, breaks], np.r_[breaks, len(ids)]):
        runs.append((int(first[begin]) * _PAGE, int(last[end - 1] + 1 - first[begin]) * _PAGE))
    return runs


class MappedTable:
    """A checkpoint table ``[rows, width]`` as a CUDA tensor over a mapping of its file."""

    def __init__(self, source: FileTensorSource, device: torch.device) -> None:
        rows, width = source.shape
        self.rows = rows
        self.row_bytes = width * source.dtype.itemsize
        start = source.offset // _PAGE * _PAGE
        length = source.offset - start + rows * self.row_bytes
        fd = os.open(source.path, os.O_RDONLY)
        try:
            if os.fstat(fd).st_size < start + length:
                raise ValueError(f"{source.path} ends inside the token table")
            self._map = mmap.mmap(fd, length, mmap.MAP_SHARED, mmap.PROT_READ, offset=start)
        finally:
            os.close(fd)
        # A fault reads the row's own pages, not the 128 KiB around them.
        self._map.madvise(mmap.MADV_RANDOM)
        self.base = (
            np.frombuffer(self._map, dtype=np.uint8).ctypes.data + source.offset - start
        )
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        storage = torch._C._construct_storage_from_data_pointer(
            self.base, device, rows * self.row_bytes
        )
        self.tensor = torch.empty(0, dtype=source.dtype, device=device).set_(
            storage, 0, (rows, width), (width, 1)
        )
        self._asked = np.zeros(rows, dtype=bool)
        self._queue: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        threading.Thread(target=self._reader, name="token-rows", daemon=True).start()
        self.fetch(np.arange(min(COMMON_ROWS, rows)))

    def fetch(self, ids: np.ndarray) -> None:
        """Read the rows of the token ids ``ids`` into memory. Returns at once."""
        wanted = np.zeros(self.rows, dtype=bool)
        wanted[ids[(ids >= 0) & (ids < self.rows)]] = True
        wanted &= ~self._asked
        new = np.flatnonzero(wanted)
        if len(new):
            self._asked |= wanted
            self._queue.put(new)

    def _reader(self) -> None:
        """After a failure the rows still come, each at the GPU's first use of it."""
        while True:
            runs = page_runs(self._queue.get(), self.base, self.row_bytes)
            # Start every read, then wait for each and enter its pages in the page table,
            # where the GPU looks for them. Neither has to succeed: a fault does the same.
            for advice in (_MADV_WILLNEED, _MADV_POPULATE_READ):
                for address, length in runs:
                    if _libc.madvise(address, length, advice):
                        error = os.strerror(ctypes.get_errno())
                        logger.warning("Token rows are not read ahead: madvise: %s", error)
                        return
