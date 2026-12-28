# SPDX-License-Identifier: Apache-2.0
"""One Spark's rotary position tables in files instead of GPU memory.

The cosines and sines of a million positions take 256 MiB, and there are two such tables. A
request uses the rows up to its own length. GB10's GPU reads pageable memory through the
host's page tables, so a table can lie in a file of which only the rows in use take memory.

The GPU must never meet a page that is not there: it would stop in the middle of a step until
the kernel has read it. So every row that a step can use is locked in memory before the step
is launched: the first ``LOCKED_ROWS`` from the start, more when a request comes near their
end. Rows once locked stay so, since a step may still be reading them when its request ends.
"""

from __future__ import annotations

import logging
import mmap
import os
import zlib
from collections.abc import Iterable

import numpy as np
import torch

from spark_ds41.worker.mem_utils import mlock_memory

logger = logging.getLogger("vllm." + __name__)

LOCKED_ROWS = 128 * 1024
AHEAD_ROWS = 8 * 1024  # locked past a request's last position when more are needed
_DRAFT_ROWS = 64  # more than a step's drafts reach past its last position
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
        self.locked_rows = 0
        base = np.frombuffer(self._map, dtype=np.uint8).ctypes.data
        if not self.lock(locked_rows):
            raise OSError("cannot lock the first rows of a position table in memory")
        storage = torch._C._construct_storage_from_data_pointer(base, values.device, nbytes)
        self.tensor = torch.empty(0, dtype=values.dtype, device=values.device).set_(
            storage, 0, (self.rows, width), (width, 1)
        )

    def lock(self, end: int) -> bool:
        """Have the rows up to ``end`` in memory for good. Returns with every page there."""
        end = min(end, self.rows)
        if end <= self.locked_rows:
            return True
        begin = self.locked_rows * self.row_bytes // mmap.PAGESIZE * mmap.PAGESIZE
        stop = end * self.row_bytes
        self._map.madvise(mmap.MADV_WILLNEED, begin, stop - begin)
        base = np.frombuffer(self._map, dtype=np.uint8).ctypes.data
        locked = mlock_memory(base + begin, stop - begin)
        # The CPU's own loads mark the pages as used. Without the mark the GPU's first load
        # of a page faults although the page is there.
        zlib.crc32(self._bytes[begin:stop])
        if locked:
            self.locked_rows = end
        return locked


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
    try:
        table = PositionTable(values, config.cache_dir)
    except OSError as error:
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
        if not all([table.lock(end) for table in self.tables]):
            logger.warning("Rows of a position table up to %d are not locked in memory", end)
        self.locked_rows = end

    def drop(self, req_id: str) -> None:
        self._past_prompt.pop(req_id, None)
