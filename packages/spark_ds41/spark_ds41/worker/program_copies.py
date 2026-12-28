# SPDX-License-Identifier: Apache-2.0
"""Moves the host's copies of loaded GPU programs out of memory.

Torch, cuBLAS and TileLang load GPU programs (ELF files for CUDA) whole, and the loader and
the CUDA driver each keep a copy of every one in ordinary memory, and the driver also the
image it made of it for the GPU: 1.1 GiB in an engine that is ready to serve. They are read
again only when a kernel starts for the first time. Here
their pages become a private mapping of an unlinked file with the same bytes, which the
kernel can drop and read again. A reader sees no difference, and a writer gets a page of its
own, as it would have. Nothing writes to a program once it is loaded, so call this when no
other thread is loading one.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import re
import struct
from collections.abc import Iterator

import numpy as np

_PAGE = mmap.PAGESIZE
_MAGIC = np.frombuffer(b"\x7fELF\x02\x01\x01\x41", dtype=np.uint64)[0]  # an ELF file for CUDA
_MACHINE_CUDA = 190
_PIECE = 64 << 20
_MIN_IMAGE = 1 << 20
_MADV_PAGEOUT = 21
_MAP_FIXED = 0x10


def _anonymous_runs(maps: str, pagemap: int) -> Iterator[tuple[int, int]]:
    """The runs of resident pages in this process's private writable memory without a file."""
    for match in re.finditer(
        r"^([0-9a-f]+)-([0-9a-f]+) rw-p \S+ 00:00 0 *(?:\[heap\])?$", maps, re.M
    ):
        start, end = int(match[1], 16), int(match[2], 16)
        entries = os.pread(pagemap, (end - start) // _PAGE * 8, start // _PAGE * 8)
        resident = np.frombuffer(entries, dtype=np.uint64) >> np.uint64(63) != 0
        edges = np.flatnonzero(np.diff(np.r_[False, resident, False]))
        for first, last in zip(edges[::2], edges[1::2]):
            yield start + int(first) * _PAGE, start + int(last) * _PAGE


def find_programs(memory: int) -> list[tuple[int, int]]:
    """(start, end) of every GPU program in this process's anonymous memory, given its
    open ``/proc/self/mem``."""
    found = []
    with open("/proc/self/maps") as f:
        maps = f.read()
    pagemap = os.open("/proc/self/pagemap", os.O_RDONLY)
    try:
        for start, end in _anonymous_runs(maps, pagemap):
            past = start  # the end of the last program: another may lie inside one
            for at in range(start, end, _PIECE):
                try:
                    words = np.frombuffer(
                        os.pread(memory, min(_PIECE, end - at), at), dtype=np.uint64
                    )
                except OSError:  # freed since
                    break
                for index in np.flatnonzero(words == _MAGIC):
                    program = at + int(index) * 8
                    if program < past or program + 64 > end:
                        continue
                    header = os.pread(memory, 64, program)
                    (machine,) = struct.unpack_from("<H", header, 18)
                    (sections,) = struct.unpack_from("<Q", header, 40)
                    entry, count = struct.unpack_from("<HH", header, 58)
                    past_it = program + sections + entry * count
                    if machine == _MACHINE_CUDA and entry == 64 and past_it <= end:
                        found.append((program, past_it))
                        past = past_it
    finally:
        os.close(pagemap)
    return found


def _large_allocations(memory: int) -> list[tuple[int, int]]:
    """(start, end) of malloc's mappings of a single large allocation: a page that starts
    with no previous size and a size of whole pages with the flag for "mapped"."""
    found = []
    with open("/proc/self/maps") as f:
        maps = f.read()
    pagemap = os.open("/proc/self/pagemap", os.O_RDONLY)
    try:
        for start, end in _anonymous_runs(maps, pagemap):
            for at in range(start, end, _PIECE):
                try:
                    data = os.pread(memory, min(_PIECE, end - at), at)
                except OSError:
                    break
                words = np.frombuffer(data, dtype=np.uint64).reshape(-1, _PAGE // 8)
                size = words[:, 1]
                whole = (words[:, 0] == 0) & (size % _PAGE == 2) & (size >= _MIN_IMAGE)
                for page in np.flatnonzero(whole & (size < 1 << 30)):
                    first = at + int(page) * _PAGE
                    found.append((first, first + int(size[page]) - 2))
    finally:
        os.close(pagemap)
    return found


def find_images(programs: list[tuple[int, int]], memory: int) -> list[tuple[int, int]]:
    """(start, end) of the driver's images of the large ``programs``: allocations a little
    larger than a program, with the program's bytes at other places."""
    large = {}  # one copy of each
    for start, end in programs:
        if end - start >= _MIN_IMAGE:
            large[end - start, os.pread(memory, 4096, (start + end) // 2)] = start
    found = []
    for start, end in _large_allocations(memory):
        try:
            data = os.pread(memory, end - start, start)
        except OSError:  # not an allocation, or freed since
            continue
        if len(data) != end - start or data[16:23] == b"\x7fELF\x02\x01\x01":
            continue
        step = len(data) // 9 // 16 * 16
        samples = [data[at : at + 64] for at in range(step, 9 * step, step)]
        samples = [sample for sample in samples if any(sample)]
        if len(samples) < 6:
            continue
        for (size, _), program_start in large.items():
            if not 0.8 * len(data) <= size <= len(data):
                continue
            program = os.pread(memory, size, program_start)
            if sum(sample in program for sample in samples) >= len(samples) - 1:
                found.append((start, end))
                break
    return found


def _batches(spans: list[tuple[int, int]]) -> Iterator[list[tuple[int, int]]]:
    batch, size = [], 0
    for start, end in spans:
        first, last = -(-start // _PAGE) * _PAGE, end // _PAGE * _PAGE
        if first < last:
            batch.append((first, last - first))
            size += last - first
        if size >= _PIECE:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def move_to_file(spans: list[tuple[int, int]], directory: str, memory: int) -> int:
    """Give the whole pages of ``spans`` a file in ``directory`` instead of memory.
    Returns their bytes."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = (
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long,
    )
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    moved = 0
    fd = os.open(directory, os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        for batch in _batches(spans):
            held = []
            offset = moved
            for address, size in batch:
                data = os.pread(memory, size, address)
                if len(data) != size or os.pwrite(fd, data, offset) != size:
                    raise OSError(f"cannot write {size} bytes of GPU programs to {directory}")
                held.append((address, size, offset, data))
                offset += size
            os.fdatasync(fd)  # a clean page can be dropped
            for address, size, offset, data in held:
                if os.pread(memory, size, address) != data:
                    continue  # still being written
                if (
                    libc.mmap(
                        address, size, mmap.PROT_READ | mmap.PROT_WRITE,
                        mmap.MAP_PRIVATE | _MAP_FIXED, fd, offset,
                    )
                    != address
                ):
                    raise OSError(ctypes.get_errno(), "cannot map the GPU programs' file")
                libc.madvise(address, size, _MADV_PAGEOUT)
            moved = offset + size
            os.posix_fadvise(fd, 0, moved, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return moved


def move_program_copies_to_file(directory: str) -> tuple[int, int]:
    """Move every GPU program's host copies and images to a file in ``directory``.
    Returns how many there were and their bytes."""
    memory = os.open("/proc/self/mem", os.O_RDONLY)
    try:
        spans = find_programs(memory)
        spans += find_images(spans, memory)
        return len(spans), move_to_file(spans, directory, memory)
    finally:
        os.close(memory)
