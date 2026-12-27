#!/usr/bin/env python3
"""Put the kernel's free memory in order: one half of the DRAM first, then the other.

A Spark's 128 GB are two halves of 64 GiB, one after the other in the physical address space. Reads that stay in
one half are faster than reads that mix both. The border lies on a 512 MiB boundary, so a free block of any size
the kernel has (4 KiB pages: up to 32 MiB; 64 KiB pages: up to 512 MiB) lies in one half: blocks need no
splitting, only the order in which the allocator hands them out matters.

This takes all free blocks as huge pages, the largest size first, reads their physical addresses and gives them
back one by one, last wanted first, because the allocator hands out the block that was freed last. The next large
allocation then fills one half before it starts on the other. Run as root, with no engine running.
"""
import argparse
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
SIZES_KIB = (524288, 32768, 2048)  # those the kernel has are used
MAP_HUGETLB, MAP_NORESERVE = 0x40000, 0x4000
MADV_DONTNEED, MADV_POPULATE_WRITE = 4, 23

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def pool(size_kib, count=None):
    path = f"/sys/kernel/mm/hugepages/hugepages-{size_kib}kB/nr_hugepages"
    if not os.path.exists(path):
        return 0
    if count is not None:
        with open(path, "w") as f:
            f.write(str(count))
    with open(path) as f:
        return int(f.read())


def free_blocks():
    """{block size in KiB: free blocks} of the Normal zone."""
    page = os.sysconf("SC_PAGESIZE") >> 10
    with open("/proc/buddyinfo") as f:
        counts = next(line for line in f if " Normal " in line).split("Normal")[1].split()
    return {page << order: int(n) for order, n in enumerate(counts)}


def ram_start():
    with open("/proc/iomem") as f:
        return min(int(line.split("-")[0], 16) for line in f if line.rstrip().endswith("System RAM")) & ~(HALF // 64 - 1)


def advise(address, length, advice):
    if libc.madvise(address, length, advice):
        raise OSError(ctypes.get_errno(), f"madvise({advice})")


class Held:
    """All free blocks of one huge page size."""

    def __init__(self, size_kib):
        self.kib, self.bytes = size_kib, size_kib << 10
        free = sum(n * kib for kib, n in free_blocks().items() if kib >= size_kib)
        self.count = pool(size_kib, free // size_kib)
        self.addresses = {}
        if not self.count:
            return
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_HUGETLB | MAP_NORESERVE | (self.bytes.bit_length() - 1) << 26
        self.base = libc.mmap(None, self.count * self.bytes, mmap.PROT_READ | mmap.PROT_WRITE, flags, -1, 0)
        if self.base in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap")
        step = max(1, (512 << 20) // self.bytes)
        with ThreadPoolExecutor(max_workers=16) as workers:
            list(workers.map(lambda i: advise(self.base + i * self.bytes, min(step, self.count - i) * self.bytes,
                                              MADV_POPULATE_WRITE), range(0, self.count, step)))
        page = os.sysconf("SC_PAGESIZE")
        with open("/proc/self/pagemap", "rb", buffering=0) as f:
            for i in range(self.count):
                (entry,) = struct.unpack("<Q", os.pread(f.fileno(), 8, (self.base + i * self.bytes) // page * 8))
                if not entry >> 63 or not entry & ((1 << 55) - 1):
                    raise RuntimeError("no physical addresses: run as root")
                self.addresses[i] = (entry & ((1 << 55) - 1)) * page

    def release(self, i):
        advise(self.base + i * self.bytes, self.bytes, MADV_DONTNEED)
        self.count -= 1
        pool(self.kib, self.count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", choices=("halves", "mixed"), default="halves",
                        help="mixed: give the blocks back in a scattered order, as a used node has them")
    args = parser.parse_args()
    sizes = [kib for kib in SIZES_KIB if os.path.exists(f"/sys/kernel/mm/hugepages/hugepages-{kib}kB")]
    if any(pool(kib) for kib in sizes):
        sys.exit("a huge page pool is in use")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    start = time.monotonic()
    border = ram_start() + HALF
    try:
        held = [Held(kib) for kib in sizes]
        took = time.monotonic()
        blocks = [(h.addresses[i], h, i) for h in held for i in h.addresses]
        amount = [sum(h.bytes for a, h, _ in blocks if (a >= border) == upper) for upper in (False, True)]
        first = amount[1] > amount[0]  # the half with more free memory is handed out first
        if args.order == "halves":
            blocks.sort(key=lambda b: ((b[0] >= border) != first, b[0]))
        else:
            blocks.sort(key=lambda b: (b[0] >> 21) * 0x9E3779B97F4A7C15 % 2**64)
        for _, h, i in reversed(blocks):
            h.release(i)
        print(json.dumps({"page_kib": os.sysconf("SC_PAGESIZE") >> 10, "order": args.order, "border": hex(border),
                          "blocks": {h.kib: len(h.addresses) for h in held},
                          "free_gib": {"lower": round(amount[0] / 2**30, 1), "upper": round(amount[1] / 2**30, 1)},
                          "first": "upper" if first else "lower", "took_s": round(took - start, 2),
                          "gave_back_s": round(time.monotonic() - took, 2)}))
    finally:
        for kib in sizes:
            pool(kib, 0)


if __name__ == "__main__":
    main()
