# SPDX-License-Identifier: Apache-2.0
"""Moves the host's copies of loaded GPU programs out of memory.

Torch, cuBLAS and TileLang load GPU programs (ELF files for CUDA) whole, and the loader and
the CUDA driver each keep a copy of every one in ordinary memory: 0.9 GiB in an engine that
is ready to serve. They are read again only when a kernel starts for the first time. Here
their pages become a private mapping of an unlinked file with the same bytes, which the
kernel can drop and read again. A reader sees no difference, and a writer gets a page of its
own, as it would have. But what is written while the pages change place is lost. Nothing writes
to a program once it is loaded, so call this when no other thread is loading one.

Only a program in an allocation with pages of its own is taken, and only the program's pages.
malloc unmaps such an allocation when it is freed, so what is there is in use. Elsewhere in
malloc's memory a program can be what a freed piece left behind, with somebody's data between its
bytes since. Until 2027-01-01 those were taken too: in 9 of 18 starts on one Spark somebody wrote
to such a page around its swap, and one start ended in an assertion of Python that cannot fail.
`MALLOC_MMAP_THRESHOLD_` in the cluster profile sets from which size on an allocation has pages of
its own. Without it malloc raises that size by itself, and most programs stay where they are.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import re
from collections.abc import Iterator

import numpy as np

_PAGE = mmap.PAGESIZE
_MAGIC = np.frombuffer(b"\x7fELF\x02\x01\x01\x41", dtype=np.uint64)[0]  # an ELF file for CUDA
_MACHINE_CUDA = 190
_PIECE = 64 << 20
_MADV_PAGEOUT = 21
_MREMAP_TO = 1 | 2  # MREMAP_MAYMOVE | MREMAP_FIXED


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


def find_programs() -> list[tuple[int, int]]:
    """(start, end) of every GPU program in this process's anonymous memory that has an
    allocation with pages of its own, alone or behind some tables of the driver."""
    found: list[tuple[int, int]] = []
    with open("/proc/self/maps") as f:
        maps = f.read()
    memory = os.open("/proc/self/mem", os.O_RDONLY)
    pagemap = os.open("/proc/self/pagemap", os.O_RDONLY)
    # Not from malloc, whose freed pieces would keep what they held.
    piece = mmap.mmap(-1, _PIECE)
    words = held = sizes = np.frombuffer(piece, dtype=np.uint64)
    try:
        for start, end in _anonymous_runs(maps, pagemap):
            past = start  # the end of the last program: another may lie inside one
            allocation = (0, 0)
            for at in range(start, end, _PIECE):
                size = min(_PIECE, end - at)
                try:
                    if os.preadv(memory, [memoryview(piece)[:size]], at) != size:
                        break
                except OSError:  # freed since
                    break
                held = words[: size // 8]
                # malloc gives a large allocation pages of its own: no previous size, then
                # its size with the flag for that.
                sizes = held[1 :: _PAGE // 8]
                own = np.flatnonzero((held[:: _PAGE // 8] == 0) & (sizes % _PAGE == 2))
                own = [(at + int(i) * _PAGE, at + int(i) * _PAGE + int(sizes[i]) - 2) for i in own]
                for index in np.flatnonzero(held == _MAGIC).tolist():
                    program = at + index * 8
                    if program < past or program + 64 > end:
                        continue
                    header = os.pread(memory, 64, program)
                    machine = int.from_bytes(header[18:20], "little")
                    sections = int.from_bytes(header[40:48], "little")
                    entry = int.from_bytes(header[58:60], "little")
                    count = int.from_bytes(header[60:62], "little")
                    program_end = program + sections + entry * count
                    if machine != _MACHINE_CUDA or entry != 64 or program_end > end:
                        continue
                    while own and own[0][0] < program:
                        allocation = own.pop(0)
                    past = program_end
                    first, last = allocation
                    if last >= program_end and last - first <= 1.25 * (program_end - program):
                        found.append((program, program_end))
    finally:
        del words, held, sizes
        piece.close()
        os.close(pagemap)
        os.close(memory)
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


def _libc() -> ctypes.PyDLL:
    # Keeps the other Python threads out between the comparison and the swap.
    libc = ctypes.PyDLL(None, use_errno=True)
    pointer, size, number = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    libc.mmap.restype = libc.mremap.restype = pointer
    libc.mmap.argtypes = (pointer, size, number, number, number, ctypes.c_long)
    libc.mremap.argtypes = (pointer, size, size, number, pointer)
    libc.munmap.argtypes = (pointer, size)
    libc.madvise.argtypes = (pointer, size, number)
    libc.memcmp.argtypes = (pointer, pointer, size)
    return libc


def _anonymous_bytes() -> int:
    with open("/proc/self/status") as f:
        return int(re.search(r"RssAnon:\s+(\d+) kB", f.read())[1]) << 10


def move_programs_to_file(directory: str) -> tuple[int, int, int]:
    """Give the whole pages of every GPU program in this process's memory a file in
    ``directory`` instead. Returns the number of programs, the bytes moved and by how much
    the process's anonymous memory fell."""
    before = _anonymous_bytes()
    programs = find_programs()
    libc = _libc()
    moved = offset = 0
    fd = os.open(directory, os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        for batch in _batches(programs):
            begin = offset
            for address, size in batch:
                if os.pwrite(fd, (ctypes.c_char * size).from_address(address), offset) != size:
                    raise OSError(f"cannot write {size} bytes of GPU programs to {directory}")
                offset += size
            os.fdatasync(fd)  # a clean page can be dropped
            at = begin
            for address, size in batch:
                file = libc.mmap(
                    None, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE, fd, at
                )
                if file == ctypes.c_void_p(-1).value:
                    raise OSError(ctypes.get_errno(), "cannot map the GPU programs' file")
                at += size
                if libc.memcmp(file, address, size) != 0:  # written to since
                    libc.munmap(file, size)
                    continue
                if libc.mremap(file, size, size, _MREMAP_TO, address) != address:
                    raise OSError(ctypes.get_errno(), "cannot map the GPU programs' file")
                libc.madvise(address, size, _MADV_PAGEOUT)
                moved += size
            os.posix_fadvise(fd, begin, offset - begin, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return len(programs), moved, before - _anonymous_bytes()
