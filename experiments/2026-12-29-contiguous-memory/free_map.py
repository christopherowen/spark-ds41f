"""free_map.py KPAGEFLAGS[.gz] ...: a copy of /proc/kpageflags as GiB of free memory by memory half and size of aligned free block.

For 64 KiB pages: 8 bytes a page, blocks up to 512 MiB, the border between the halves at 0x1080000000.
"""
import gzip
import os
import sys

BORDER, TOP = 0x1080000000 >> 16, 13
IS_FREE = bytes(byte >> 2 & 1 for byte in range(256))  # KPF_BUDDY is bit 10


def free_pages(path: str) -> bytes:
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as file:
        return file.read()[1::8].translate(IS_FREE)


def count(free: bytes, low: int, high: int) -> list:
    """Free blocks per order between two pages: each free page counts once, in the largest aligned block it lies in."""
    found = [0] * (TOP + 1)

    def look(first: int, order: int) -> None:
        pages = free.count(1, first, first + (1 << order))
        if pages == 1 << order:
            found[order] += 1
        elif pages:
            look(first, order - 1)
            look(first + (1 << order - 1), order - 1)

    for first in range(low, high, 1 << TOP):
        look(first, TOP)
    return found


if __name__ == "__main__":
    print(f"{'':34s}{'free GiB':>9s}{'512 MiB':>9s}{'128-256':>9s}{'32-64':>9s}{'2-16':>9s}{'below 2':>9s}")
    for path in sys.argv[1:]:
        free = free_pages(path)
        for half, low, high in (("lower", 0, BORDER), ("upper", BORDER, len(free))):
            gib = [(blocks << order) / 16384 for order, blocks in enumerate(count(free, low, high))]
            sums = (sum(gib), gib[13], sum(gib[11:13]), sum(gib[9:11]), sum(gib[5:9]), sum(gib[:5]))
            print(f"{os.path.basename(os.path.dirname(path)):27s} {half}" + "".join(f"{value:9.2f}" for value in sums))
