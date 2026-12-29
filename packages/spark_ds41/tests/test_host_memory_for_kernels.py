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

# Staging rings and ``lock_for_kernels`` all call ``mlock`` before ``cudaHostRegister``
# and ``munlock`` after ``cudaHostUnregister``.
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
    for relative in ALLOWED_HOST_REGISTER:
        raw = (PACKAGE / relative).read_text()
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", raw, flags=re.S) if relative.endswith((".c", ".h")) else raw
        mlock_pos = re.search(r"\bmlock\s*\(", text)
        register_pos = re.search(r"HostRegister\w*\s*\(", text)
        munlock_pos = re.search(r"\bmunlock\s*\(", text)
        unregister_pos = re.search(r"HostUnregister\w*\s*\(", text)
        assert mlock_pos is not None, f"{relative} must call mlock before HostRegister"
        assert register_pos is not None, f"{relative} has no HostRegister call"
        assert munlock_pos is not None, f"{relative} must call munlock on release"
        assert unregister_pos is not None, f"{relative} has no HostUnregister call"
        if relative.endswith(".c"):
            # In C create/release helpers, mlock precedes cudaHostRegister in create
            # and munlock follows cudaHostUnregister in release.
            assert mlock_pos.start() < register_pos.start(), (
                f"{relative}: mlock must precede cudaHostRegister"
            )
            assert unregister_pos.start() < munlock_pos.start(), (
                f"{relative}: cudaHostUnregister must precede munlock"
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


def _vm_locked_kib() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmLck:"):
            return int(line.split()[1])
    return 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_bounce_rings_lock_registered_host_memory(tmp_path):
    import gc

    from spark_ds41.direct_io._native import load as load_direct_io
    from spark_ds41.kv_offload._native import load as load_kv_uring

    direct_mod = load_direct_io()
    before_kib = _vm_locked_kib()
    executor = direct_mod.batch_executor(0, 4)
    during_direct_kib = _vm_locked_kib()
    assert during_direct_kib - before_kib >= 16 * 1024
    del executor
    gc.collect()
    after_direct_kib = _vm_locked_kib()
    assert after_direct_kib == before_kib

    kv_mod = load_kv_uring()
    ring_root = Path(os.environ.get("DIRECT_IO_TEST_DIR", "/cache/direct-io-test"))
    base_dir = ring_root if ring_root.parent.is_dir() else tmp_path
    base_dir.mkdir(parents=True, exist_ok=True)
    ring_file = base_dir / f"kv-lock-test-{os.getpid()}.bin"
    try:
        cap = kv_mod.create(
            str(ring_file),
            8,
            200 * 1024,
            224 * 1024,
            1,
            0,
            4,
            1 << 20,
            8,
            2,
            1,
        )
        try:
            during_kv_kib = _vm_locked_kib()
            assert during_kv_kib - after_direct_kib >= 4 * 1024
        finally:
            kv_mod.close(cap)
        assert _vm_locked_kib() == after_direct_kib
    finally:
        ring_file.unlink(missing_ok=True)
