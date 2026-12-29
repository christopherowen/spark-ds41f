# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory that kernels read must be locked, or memory that CUDA allocated.

On GB10 a kernel reads registered host memory through the host's page tables. When Linux
ages such a page it clears the accessed bit, and the next read is a fault that can return
wrong words. Linux skips locked memory. Memory from ``cudaHostAlloc`` is not locked, but
its reads stayed right with the accessed bits cleared by hand
(experiments/2026-12-28-fix-gpu-host-reads).
"""

import ctypes
import mmap
import os
import re
from pathlib import Path

import pytest
import torch

import spark_ds41

PACKAGE = Path(spark_ds41.__file__).parent

# Staging rings that only ``cudaMemcpy`` reads and writes, plus ``lock_for_kernels`` which
# calls ``mlock`` before ``cudaHostRegister(..., cudaHostRegisterMapped)``.
ALLOWED_HOST_REGISTER = {
    "direct_io/_bounce.c",
    "kv_offload/_kv_uring.c",
    "worker/mem_utils.py",
}


def _safe_for_kernels(address: int, nbytes: int) -> bool:
    """Whether every page of the range is locked or mapped by CUDA, by /proc/self/smaps.

    ``cudaHostAlloc`` maps its memory itself: shared memory without a file, listed as
    ``/dev/zero (deleted)``, or a device file for write-combined and small buffers."""
    seen = 0
    overlap = 0
    by_cuda = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        head, _, rest = line.partition(" ")
        if not head.endswith(":"):
            start, stop = (int(part, 16) for part in head.split("-"))
            overlap = min(stop, address + nbytes) - max(start, address)
            by_cuda = rest.endswith(("/dev/zero (deleted)", "/dev/nvidiactl"))
        elif overlap > 0 and head == "VmFlags:":
            seen += overlap
            if not by_cuda and "lo" not in rest.split():
                return False
    assert seen == nbytes, "the range is not fully mapped"
    return True


def test_registered_memory_is_only_used_for_copies():
    call = re.compile(r"HostRegister\w*\s*\(")
    found = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*")
        if path.suffix in {".py", ".c", ".h"} and call.search(path.read_text())
    }
    assert found <= ALLOWED_HOST_REGISTER, (
        "take host memory that kernels read from worker.mem_utils.lock_for_kernels, "
        "sparknet.oneshot.host_memory, or cudaHostAlloc"
    )


def test_ordinary_memory_is_not_safe():
    mapping = mmap.mmap(-1, 1 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    anchor = ctypes.c_char.from_buffer(mapping)
    assert not _safe_for_kernels(ctypes.addressof(anchor), 1 << 20)
    del anchor
    mapping.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("nbytes", [4096, 3 << 20])
def test_buffers_that_kernels_read_are_safe(nbytes):
    from spark_ds41.engram_rows.rows import MappedHostAllocation
    from spark_ds41.expert_slots.cache import alloc_pinned_aligned
    from spark_ds41.worker.mem_utils import lock_for_kernels, unlock_for_kernels

    host, _ = alloc_pinned_aligned((nbytes,), torch.uint8)
    assert _safe_for_kernels(host.data_ptr(), nbytes)
    pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    assert _safe_for_kernels(pinned.data_ptr(), nbytes)
    page_size = os.sysconf("SC_PAGE_SIZE")
    aligned = ((nbytes + page_size - 1) // page_size) * page_size
    mapping = mmap.mmap(-1, aligned, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    anchor = ctypes.c_char.from_buffer(mapping)
    addr = ctypes.addressof(anchor)
    lock_for_kernels(addr, aligned)
    try:
        assert _safe_for_kernels(addr, aligned)
    finally:
        unlock_for_kernels(addr, aligned)
        del anchor
        mapping.close()
    for write_combined in (False, True):
        rows = MappedHostAllocation(
            (nbytes,), torch.uint8, torch.device("cuda"), write_combined=write_combined
        )
        assert _safe_for_kernels(rows.pointer, nbytes)
        rows.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_exchange_memory_of_several_sparks_is_locked():
    host_memory = pytest.importorskip("sparknet.oneshot.host_memory")
    memory = host_memory.LockedHostMemory(3 << 20, "a test")
    assert _safe_for_kernels(memory.address, 3 << 20)
    memory.close()
