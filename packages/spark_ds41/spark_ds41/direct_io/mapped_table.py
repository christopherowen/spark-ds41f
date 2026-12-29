# SPDX-License-Identifier: Apache-2.0
"""The token table read by the GPU from a mapping of its checkpoint file.

GB10's GPU reads pageable memory through the host's page tables, so a kernel can take the
rows of a step's tokens straight from a read-only mapping of the file, as fast as from GPU
memory. The table then lies in the page cache, which the kernel takes back when memory is
short. A row that is not there makes the GPU fault and wait about a millisecond for the
drive, so a thread of its own reads the rows of every prompt ahead, and once the whole table.
"""

from __future__ import annotations

import logging
import mmap
import os
import queue
import threading
import zlib

import numpy as np
import torch

from spark_ds41.direct_io.weight_transfer import FileTensorSource

logger = logging.getLogger("vllm." + __name__)

_PAGE = mmap.PAGESIZE
_PIECE_ROWS = 512  # of the whole table, between two looks for a prompt


def row_runs(ids: np.ndarray, most: int = _PIECE_ROWS) -> list[tuple[int, int]]:
    """The sorted, distinct rows ``ids`` as (first, end) runs of at most ``most`` rows."""
    if not len(ids):
        return []
    breaks = np.flatnonzero(np.diff(ids) != 1) + 1
    return [
        (int(first), min(int(first) + most, int(ids[end - 1]) + 1))
        for begin, end in zip(np.r_[0, breaks], np.r_[breaks, len(ids)])
        for first in range(int(ids[begin]), int(ids[end - 1]) + 1, most)
    ]


class MappedTable:
    """A checkpoint table ``[rows, width]`` as a CUDA tensor over a mapping of its file."""

    def __init__(self, source: FileTensorSource, device: torch.device) -> None:
        self.rows, width = source.shape
        self.row_bytes = width * source.dtype.itemsize
        if source.offset % 16:  # the lookup loads 16 bytes at a time
            raise ValueError(f"the token table must start at a multiple of 16: {source}")
        start = source.offset // _PAGE * _PAGE
        self._first = source.offset - start
        length = self._first + self.rows * self.row_bytes
        fd = os.open(source.path, os.O_RDONLY)
        try:
            if os.fstat(fd).st_size < start + length:
                raise ValueError(f"{source.path} ends inside the token table")
            self._map = mmap.mmap(fd, length, mmap.MAP_SHARED, mmap.PROT_READ, offset=start)
        finally:
            os.close(fd)
        # A fault reads the row's own pages, not the 128 KiB around them.
        self._map.madvise(mmap.MADV_RANDOM)
        self._bytes = memoryview(self._map)
        base = np.frombuffer(self._map, dtype=np.uint8).ctypes.data + self._first
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        storage = torch._C._construct_storage_from_data_pointer(
            base, device, self.rows * self.row_bytes
        )
        self.tensor = torch.empty(0, dtype=source.dtype, device=device).set_(
            storage, 0, (self.rows, width), (width, 1)
        )
        self._prompts: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        threading.Thread(target=self._reader, name="token-rows", daemon=True).start()

    def fetch(self, ids: np.ndarray) -> None:
        """Have the rows of the token ids ``ids`` in memory soon. Returns at once."""
        wanted = np.zeros(self.rows, dtype=bool)
        wanted[ids[(ids >= 0) & (ids < self.rows)]] = True
        self._prompts.put(np.flatnonzero(wanted))

    def _reader(self) -> None:
        # The first prompt comes when the engine has all its memory: what is left is free.
        self._read(row_runs(self._prompts.get()))
        for first in range(0, self.rows, _PIECE_ROWS):
            while not self._prompts.empty():
                self._read(row_runs(self._prompts.get()))
            self._read([(first, min(first + _PIECE_ROWS, self.rows))])
        while True:
            self._read(row_runs(self._prompts.get()))

    def _read(self, runs: list[tuple[int, int]]) -> None:
        spans = [
            (self._first + first * self.row_bytes, self._first + end * self.row_bytes)
            for first, end in runs
        ]
        for begin, end in spans:  # start every read, then wait for each
            page = begin // _PAGE * _PAGE
            self._map.madvise(mmap.MADV_WILLNEED, page, end - page)
        for begin, end in spans:
            # The CPU's own loads mark the pages as used. Without the mark, as
            # MADV_POPULATE_READ leaves some, the GPU's first load faults all the same.
            zlib.crc32(self._bytes[begin:end])
