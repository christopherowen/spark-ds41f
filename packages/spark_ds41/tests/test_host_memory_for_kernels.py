# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory that kernels read must never be aged by Linux.

On GB10 a kernel reads host memory that CUDA did not allocate through the host's page
tables. When Linux clears such a page's accessed bit, the next read is a fault that can
return wrong words, also in memory registered with ``cudaHostRegister``. Memory from
``cudaHostAlloc`` is not aged, and locked memory is skipped.
"""

import ctypes
import mmap
import re
from pathlib import Path

import pytest
import torch

import spark_ds41

PACKAGE = Path(spark_ds41.__file__).parent

# Staging rings that only ``cudaMemcpy`` reads and writes, never a kernel.
COPY_ONLY = {"direct_io/_bounce.c", "kv_offload/_kv_uring.c"}


def _aged(address: int, nbytes: int) -> bool:
    """Whether Linux may age any page of the range, by its flags in /proc/self/smaps."""
    seen = 0
    inside = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        head, _, rest = line.partition(" ")
        if not head.endswith(":"):
            start, stop = (int(part, 16) for part in head.split("-"))
            overlap = min(stop, address + nbytes) - max(start, address)
            inside = overlap > 0
            seen += max(0, overlap)
        elif inside and head == "VmFlags:":
            # lo: locked; io, pf: a driver's own pages
            if not {"lo", "io", "pf"} & set(rest.split()):
                return True
    assert seen == nbytes, "the range is not fully mapped"
    return False


def test_registered_memory_is_only_used_for_copies():
    call = re.compile(r"HostRegister\w*\s*\(")
    found = {
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*")
        if path.suffix in {".py", ".c", ".h"} and call.search(path.read_text())
    }
    assert found <= COPY_ONLY, (
        "take host memory that kernels read from sparknet.oneshot.host_memory, "
        "which locks it, or from cudaHostAlloc"
    )


def test_ordinary_memory_is_aged():
    mapping = mmap.mmap(-1, 1 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    anchor = ctypes.c_char.from_buffer(mapping)
    assert _aged(ctypes.addressof(anchor), 1 << 20)
    del anchor
    mapping.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("nbytes", [4096, 3 << 20])
def test_buffers_that_kernels_read_are_not_aged(nbytes):
    from spark_ds41.engram_rows.rows import MappedHostAllocation
    from spark_ds41.expert_slots.cache import alloc_pinned_aligned

    host, _ = alloc_pinned_aligned((nbytes,), torch.uint8)
    assert not _aged(host.data_ptr(), nbytes)
    pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    assert not _aged(pinned.data_ptr(), nbytes)
    for write_combined in (False, True):
        rows = MappedHostAllocation(
            (nbytes,), torch.uint8, torch.device("cuda"), write_combined=write_combined
        )
        assert not _aged(rows.pointer, nbytes)
        rows.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_exchange_memory_of_several_sparks_is_not_aged():
    host_memory = pytest.importorskip("sparknet.oneshot.host_memory")
    memory = host_memory.LockedHostMemory(3 << 20, "a test")
    assert not _aged(memory.address, 3 << 20)
    memory.close()
