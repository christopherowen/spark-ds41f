# SPDX-License-Identifier: Apache-2.0
"""DIAGNOSIS of 2027-01-01, over the package's program_copies.py: says in what kind of memory
each program lies and which of its pages change, and can wait between the comparison and the
swap of a program without pages of its own (PROGRAM_COPIES_WAIT_MS). The rest is the package's.

Moves the host's copies of loaded GPU programs out of memory.

Torch, cuBLAS and TileLang load GPU programs (ELF files for CUDA) whole, and the loader and
the CUDA driver each keep a copy of every one in ordinary memory: 0.9 GiB in an engine that
is ready to serve. They are read again only when a kernel starts for the first time. Here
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
import sys
import time
import zlib
from collections.abc import Iterator

import numpy as np

_PAGE = mmap.PAGESIZE
_MAGIC = np.frombuffer(b"\x7fELF\x02\x01\x01\x41", dtype=np.uint64)[0]  # an ELF file for CUDA
_MACHINE_CUDA = 190
_PIECE = 64 << 20
_MADV_PAGEOUT = 21
_MREMAP_TO = 1 | 2  # MREMAP_MAYMOVE | MREMAP_FIXED


KINDS: dict[int, str] = {}  # by the address of a range of whole pages
PROGRAMS: dict[tuple[int, int], tuple[int, int]] = {}
WAIT = float(os.environ.get("PROGRAM_COPIES_WAIT_MS", "0")) / 1000


def say(text: str) -> None:
    print("[program_copies]", text, file=sys.stderr, flush=True)


def kind_of(memory: int, span: tuple[int, int]) -> str:
    """own: an allocation with pages of its own. heap: a piece of malloc's heap in use, of
    exactly this program's size. free: the same, but given back. other: none of these."""
    program, end = PROGRAMS[span]
    if span != (program, end):
        return "own"
    word = lambda at: int.from_bytes(os.pread(memory, 8, at), "little")
    try:
        size = word(program - 8)
        if size & ~0xF != (end - program + 8 + 15) & ~0xF:
            return "other"
        return "heap" if word(program - 16 + (size & ~0xF) + 8) & 1 else "free"
    except OSError:
        return "other"


def look(programs: list[tuple[int, int]]) -> None:
    """Which pages that would be swapped change within 3 s?"""
    memory = os.open("/proc/self/mem", os.O_RDONLY)
    pages = []  # (address, kind, program's size)
    for span in programs:
        kind = kind_of(memory, span)
        program, end = PROGRAMS[span]
        first, last = -(-span[0] // _PAGE) * _PAGE, span[1] // _PAGE * _PAGE
        KINDS[first] = kind
        for at in range(first, last, _PAGE):
            inside = at >= program and at + _PAGE <= end
            pages.append((at, kind if inside else kind + ", its tables", end - program))
    os.close(memory)
    total: dict[str, int] = {}
    for _, kind, _ in pages:
        total[kind] = total.get(kind, 0) + 1
    say(f"{len(programs)} programs; whole pages of {_PAGE >> 10} KiB by kind: {total}")
    crc = lambda at: zlib.crc32((ctypes.c_char * _PAGE).from_address(at))
    before = [crc(at) for at, _, _ in pages]
    began = time.perf_counter()
    for wait in (0.0, 0.3, 3.0):
        time.sleep(max(0.0, began + wait - time.perf_counter()))
        changed = [page for page, old in zip(pages, before) if crc(page[0]) != old]
        by: dict[str, int] = {}
        for _, kind, _ in changed:
            by[kind] = by.get(kind, 0) + 1
        say(f"changed {wait} s later: {by} {[(hex(a), k, n) for a, k, n in changed[:6]]}")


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
    """(start, end) of every GPU program in this process's anonymous memory. For the
    driver's image of a large program, a large allocation with some tables before the
    program, these are the allocation's."""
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
                    first, last = allocation
                    if last < program_end or last - first > 1.25 * (program_end - program):
                        first, last = program, program_end
                    found.append((first, last))
                    PROGRAMS[first, last] = (program, program_end)
                    past = last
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


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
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
    look(programs)
    skipped = lost = 0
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
                    skipped += 1
                    say(f"written to since the copy: {hex(address)}, {size} bytes")
                    continue
                if WAIT and KINDS.get(address) != "own":
                    time.sleep(WAIT)
                    if libc.memcmp(file, address, size) != 0:
                        lost += 1
                        say(f"written to since the comparison, lost: {hex(address)}, {size} bytes")
                if libc.mremap(file, size, size, _MREMAP_TO, address) != address:
                    raise OSError(ctypes.get_errno(), "cannot map the GPU programs' file")
                libc.madvise(address, size, _MADV_PAGEOUT)
                moved += size
            os.posix_fadvise(fd, begin, offset - begin, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    say(f"waited {WAIT * 1000:.0f} ms per program; {skipped} skipped, {lost} writes lost")
    return len(programs), moved, before - _anonymous_bytes()
