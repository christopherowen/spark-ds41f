# SPDX-License-Identifier: Apache-2.0
"""One block of GPU memory for the steps that run outside the graphs.

Such a step, mostly a prompt, asks PyTorch for some hundred buffers whose sizes go by its rows.
PyTorch gets a block from the driver for every size that fits none it has, and keeps it. So each
new length leaves another set of blocks: ten GiB after a hundred rising lengths of 50 to 4,090
tokens, where the largest step needs 0.55.

Here the largest step's memory is taken once, as one allocation. PyTorch splits it for every
shorter step and joins the parts when they are free. The block stays for the life of the engine:
nothing is mapped or unmapped while a kernel runs, and its pages are as large as the driver has.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# The block is larger than the most a step has in use at once, for the gaps between its buffers. A
# recorded step replayed at rising, falling and mixed lengths needs 1.15 times up to 4,095 rows
# and 1.3 times up to 18,432 (experiments/2026-12-29-memory-of-many-lengths).
SPARE = 1.3
# A small part of the block that stays in use, so that emptying the cache does not free the block.
_ANCHOR_BYTES = 2 << 20

_needs: dict[int, int] = {}
_anchor: torch.Tensor | None = None
_rows = 0  # the block is for steps of up to so many rows
_reserved = 0  # what PyTorch had from the driver with the block, without its blocks for small buffers
_beside = 0  # what it took since, last seen
_last_rows = 0


@contextmanager
def measured(rows: int) -> Iterator[None]:
    """Note the most memory that the step of ``rows`` rows run here has in use at once."""
    if not torch.cuda.is_available():
        yield
        return
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    yield
    _needs[rows] = max(0, torch.cuda.max_memory_allocated() - before)


def need(rows: int) -> int:
    """The most a step of ``rows`` rows has in use, from the two largest measured up to there.

    Every buffer of a step is as large as its rows or has a fixed size.
    """
    sizes = sorted(r for r in _needs if r <= rows)
    if not sizes:
        return 0
    last = sizes[-1]
    if last == rows or len(sizes) == 1:
        return _needs[last] * rows // last
    first = sizes[-2]
    return _needs[last] + max(0, _needs[last] - _needs[first]) * (rows - last) // (last - first)


def _from_driver() -> int:
    stats = torch._C._cuda_memoryStats(torch.cuda.current_device())
    return stats["reserved_bytes"]["large_pool"]["current"]


def _largest_free_blocks() -> str:
    """How many blocks of Linux's largest size are free, for the log."""
    try:
        lines = Path("/proc/buddyinfo").read_text().splitlines()
    except OSError:
        return "?"
    return ", ".join(line.split()[-1] for line in lines if "Normal" in line)


def take(rows: int, device: torch.device | str) -> int:
    """Take the block for steps of up to ``rows`` rows. Returns its size, 0 if there is none.

    There is none before a step was measured, and where PyTorch does not ask the driver for
    single blocks (``expandable_segments``, ``cudaMallocAsync``).
    """
    global _anchor, _rows, _reserved, _beside
    nbytes = int(need(rows) * SPARE)
    if _anchor is not None or not torch.cuda.is_available():
        return 0
    if nbytes == 0:
        logger.warning("[step_memory] no block for prompt steps: the start has measured none")
        return 0
    logger.info("[step_memory] measured, rows: MiB in use %s", {r: n >> 20 for r, n in sorted(_needs.items())})
    setting = torch._C._accelerator_getAllocatorSettings()
    if "expandable_segments:True" in setting or "cudaMallocAsync" in setting:
        return 0
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free_before = _largest_free_blocks()
    block = torch.empty(nbytes + _ANCHOR_BYTES, dtype=torch.uint8, device=device)
    start, end = block.data_ptr(), block.data_ptr() + block.nbytes
    del block
    # PyTorch takes the smallest gap that fits: fill those of other blocks until a part of this one comes.
    fill: list[torch.Tensor] = []
    while True:
        part = torch.empty(_ANCHOR_BYTES, dtype=torch.uint8, device=device)
        if start <= part.data_ptr() < end:
            break
        fill.append(part)
    del fill
    _anchor, _rows, _reserved, _beside = part, rows, _from_driver(), 0
    logger.info(
        "[step_memory] one block of %.0f MiB for the steps outside the graphs of up to %d rows, "
        "which need %.0f; free blocks of Linux's largest size: %s before, %s after",
        (nbytes + _ANCHOR_BYTES) / 2**20, rows, need(rows) / 2**20, free_before, _largest_free_blocks(),
    )
    return nbytes + _ANCHOR_BYTES


def beside(rows: int) -> bool:
    """Whether PyTorch holds other blocks beside this one. Call it before a prompt step of ``rows`` rows.

    A step that the block is for should not need any, so what it took is logged.
    """
    global _beside, _last_rows
    if _anchor is None:
        return False
    before, last = _beside, _last_rows
    _beside, _last_rows = max(0, _from_driver() - _reserved), rows
    if _beside > before and last <= _rows:
        logger.warning(
            "[step_memory] %.0f MiB more from the driver after a step of %d rows: "
            "the block for steps of up to %d rows did not do",
            (_beside - before) / 2**20, last, _rows,
        )
    return _beside > 0
