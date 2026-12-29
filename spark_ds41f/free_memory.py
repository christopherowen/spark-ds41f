"""Hand a node's free memory out one half of the DRAM at a time.

`cluster start` sends this file to every node (`sudo -n python3 -`) after the old engine stopped and before the new
one starts, so it uses the standard library only and imports nothing from this package.

A DGX Spark's 128 GB are two halves of 64 GiB, one after the other in the physical address space. The GPU reads
memory that lies in one half faster than memory that mixes both (experiments/2026-12-27-page-kind-sort). On a node
that has been in use the free blocks of the two halves are shuffled, and so is a weight pool made of them.

The border between the halves lies on a 512 MiB boundary. Every free block the kernel can have (up to 32 MiB with
4 KiB pages, up to 512 MiB with 64 KiB pages) is therefore in one half: no block has to be split, only the order
in which the kernel hands blocks out matters. The kernel hands out the block that was freed last. So this takes the
free blocks as huge pages, the largest size first, reads their physical addresses, and gives them back in reverse
of the wanted order.
"""

import ctypes
import json
import mmap
import os
import signal
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HALF = 64 << 30
SIZES_KIB = (524288, 32768, 2048)
RESERVE = 4 << 30  # free memory that is left alone meanwhile
DEADLINE_SECONDS = int(os.environ.get("SPARK_FREE_MEMORY_DEADLINE_S", "50"))
HUGE_PAGES = "/sys/kernel/mm/hugepages/hugepages-{}kB/nr_hugepages"
MAP_HUGETLB, MAP_NORESERVE = 0x40000, 0x4000
MADV_DONTNEED, MADV_POPULATE_WRITE = 4, 23


class OrderTimeout(RuntimeError):
    """Ordering free memory reached its own deadline before the SSH caller timed out."""


def border_between_halves(iomem: str) -> int:
    """The address at which the upper half begins, from the text of /proc/iomem as root reads it."""
    ranges = [line.split(" : ")[0].split("-") for line in iomem.splitlines()
              if line.endswith(" : System RAM") and not line.startswith(" ")]
    first = min(int(low, 16) for low, _ in ranges) & ~((512 << 20) - 1)
    end = max(int(high, 16) for _, high in ranges) + 1
    if not 1.9 * HALF < end - first <= 2 * HALF:
        raise RuntimeError(f"RAM from {first:#x} to {end:#x} is not two halves of 64 GiB")
    return first + HALF


def wanted_order(blocks: list, border: int) -> list:
    """(address, bytes, ...) blocks: the half with more free memory first, each half by address."""
    upper = sum(block[1] for block in blocks if block[0] >= border)
    upper_first = 2 * upper > sum(block[1] for block in blocks)
    return sorted(blocks, key=lambda block: ((block[0] >= border) != upper_first, block[0]))


class HugePages:
    """Free blocks of one size, held as huge pages of this process."""

    def __init__(self, libc, kib: int, most_bytes: int) -> None:
        self.libc, self.path, self.bytes = libc, HUGE_PAGES.format(kib), kib << 10
        self.count = self.resize(max(0, most_bytes) // self.bytes)
        self.mapped_bytes = 0
        self.base = None

    def resize(self, count: int) -> int:
        with open(self.path, "w") as pool:
            pool.write(str(count))
        with open(self.path) as pool:
            return int(pool.read())

    def advise(self, page: int, pages: int, advice: int) -> None:
        if self.libc.madvise(self.base + page * self.bytes, pages * self.bytes, advice):
            raise OSError(ctypes.get_errno(), f"madvise {advice}")

    def addresses(self) -> list[int]:
        if not self.count:
            return []
        # Without MAP_NORESERVE a page given back stays reserved for this mapping and never leaves the pool.
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_HUGETLB | MAP_NORESERVE
        mapped = self.count * self.bytes
        self.base = self.libc.mmap(None, mapped, mmap.PROT_READ | mmap.PROT_WRITE,
                                   flags | (self.bytes.bit_length() - 1) << 26, -1, 0)
        if self.base in (None, ctypes.c_void_p(-1).value):
            self.base = None
            raise OSError(ctypes.get_errno(), "mmap of huge pages")
        self.mapped_bytes = mapped
        step = max(1, (512 << 20) // self.bytes)
        with ThreadPoolExecutor(max_workers=16) as workers:
            list(workers.map(lambda page: self.advise(page, min(step, self.count - page), MADV_POPULATE_WRITE),
                             range(0, self.count, step)))
        small, found = os.sysconf("SC_PAGESIZE"), []
        with open("/proc/self/pagemap", "rb", buffering=0) as pagemap:
            for page in range(self.count):
                (entry,) = struct.unpack("<Q", os.pread(pagemap.fileno(), 8, (self.base + page * self.bytes) // small * 8))
                frame = entry & ((1 << 55) - 1)
                if not entry >> 63 or not frame:
                    raise RuntimeError("the kernel does not show physical addresses")
                found.append(frame * small)
        return found

    def give_back(self, page: int) -> None:
        self.advise(page, 1, MADV_DONTNEED)
        self.count -= 1
        self.resize(self.count)

    def release(self) -> None:
        if self.base is not None and self.mapped_bytes:
            self.libc.munmap(self.base, self.mapped_bytes)
            self.base = None
            self.mapped_bytes = 0
        self.count = 0
        self.resize(0)


def free_bytes() -> int:
    with open("/proc/meminfo") as meminfo:
        return next(int(line.split()[1]) << 10 for line in meminfo if line.startswith("MemFree:"))


def order_free_memory() -> dict:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.restype = ctypes.c_int
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    with open("/proc/iomem") as iomem:
        border = border_between_halves(iomem.read())
    sizes = [kib for kib in SIZES_KIB if os.path.exists(HUGE_PAGES.format(kib))]
    for kib in sizes:
        with open(HUGE_PAGES.format(kib)) as pool:
            if int(pool.read()):
                raise RuntimeError(f"huge pages of {kib} KiB are in use")
    begin, held = time.monotonic(), []
    try:
        blocks = []
        for kib in sizes:
            held.append(HugePages(libc, kib, free_bytes() - RESERVE))
            blocks += [(address, held[-1].bytes, held[-1], page) for page, address in enumerate(held[-1].addresses())]
        ordered = wanted_order(blocks, border)
        for _, _, pages, page in reversed(ordered):
            pages.give_back(page)
        gib = [sum(size for address, size, *_ in blocks if (address >= border) == upper) / 2**30 for upper in (False, True)]
        return {"lower_gib": round(gib[0], 1), "upper_gib": round(gib[1], 1),
                "blocks": {str(pages.bytes >> 20): sum(b[2] is pages for b in blocks) for pages in held},
                "seconds": round(time.monotonic() - begin, 1)}
    finally:
        for pages in reversed(held):
            try:
                pages.release()
            except OSError:
                pass
        for kib in sizes:
            with open(HUGE_PAGES.format(kib), "w") as pool:
                pool.write("0")


def _raise_deadline(*_) -> None:
    raise OrderTimeout(f"ordering free memory exceeded {DEADLINE_SECONDS} s")


def main() -> int:
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):  # so that the huge pages are given back
        signal.signal(number, lambda *_: sys.exit(1))
    if hasattr(signal, "SIGALRM") and DEADLINE_SECONDS > 0:
        signal.signal(signal.SIGALRM, _raise_deadline)
        signal.alarm(DEADLINE_SECONDS)
    try:
        print(json.dumps(order_free_memory()))
    except (OSError, RuntimeError, StopIteration, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
