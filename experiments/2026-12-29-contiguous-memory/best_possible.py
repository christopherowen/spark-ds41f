"""best_possible.py KPAGEFLAGS[.gz] ...: how much memory could lie in blocks of each size, and which pages stand in the way.

"free now" counts aligned blocks in which every page is free. "at best" counts blocks in which every page is free or can be moved
(page cache and programs' memory, locked or not; pages a driver has pinned look the same, so this is an upper limit): more than that no
compaction, no dropping of caches and no huge pages can give, only a restart. Then, for the blocks that stay broken: what lies in them.
"""
import gzip
import os
import sys

PAGE_GIB, SIZES = 1 / 16384, ((13, "512 MiB"), (12, "256 MiB"), (11, "128 MiB"), (9, "32 MiB"), (5, "2 MiB"))


def plane(data: bytes, byte: int, bits: int) -> int:
    """One bit per page (as a byte of a very long number): any of BITS set in byte BYTE of its flags."""
    return int.from_bytes(data[byte::8].translate(bytes(1 if value & bits else 0 for value in range(256))), "little")


for path in sys.argv[1:]:
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as file:
        data = file.read()
    pages = len(data) // 8
    every = int.from_bytes(b"\1" * pages, "little")
    absent = plane(data, 2, 0x90)                                   # no page there (20) or offline (23)
    free = plane(data, 1, 0x04)                                     # in the kernel's free lists (10)
    slab, tables = plane(data, 0, 0x80), plane(data, 3, 0x04)       # 7, 26
    moves = (plane(data, 0, 0x20) | plane(data, 1, 0x10) | plane(data, 2, 0x04)) & ~(slab | tables | free)  # LRU 5, anonymous 12, unevictable 18
    other = every & ~(absent | free | slab | tables | moves)
    kinds = {name: value.to_bytes(pages, "little") for name, value in
             (("free", free), ("good", free | moves), ("absent", absent), ("moves", moves), ("slab", slab), ("tables", tables), ("other", other))}
    print(f"{os.path.basename(os.path.dirname(path)) or path}: " + ", ".join(
        f"{name} {kinds[name].count(1) * PAGE_GIB:.2f} GiB" for name in ("free", "moves", "slab", "tables", "other")))
    print(f"  {'block':>8s}{'free now':>10s}{'at best':>9s}{'broken':>8s}  blocks broken by: slab, page tables, other kernel or driver pages; only one of them; pages of the three in these blocks")
    for order, name in SIZES:
        size, now, best, broken, by, alone, held = 1 << order, 0, 0, 0, [0, 0, 0], [0, 0, 0], 0
        for first in range(0, pages - size + 1, size):
            end = first + size
            if kinds["absent"].find(1, first, end) >= 0:
                continue
            if kinds["good"].find(0, first, end) < 0:
                best += 1
                now += kinds["free"].find(0, first, end) < 0
                continue
            broken += 1
            inside = [kinds[kind].count(1, first, end) for kind in ("slab", "tables", "other")]
            held += sum(inside)
            for i, count in enumerate(inside):
                by[i] += count > 0
                alone[i] += count > 0 and count == sum(inside)
        gib = size * PAGE_GIB
        print(f"  {name:>8s}{now * gib:10.1f}{best * gib:9.1f}{broken:8d}  {by}  {alone}  {held * PAGE_GIB:.2f} GiB")
