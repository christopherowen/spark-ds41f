"""Say what lies in every 512 MiB block of this node when nearly all of its memory is free.

    sudo -n python3 who_holds_blocks.py OUTPUT_DIR USER [HOURS]

Between two engines, once MemFree passes 105 GiB, it reads /proc/kpageflags (16 MB with 64 KiB pages) after 2, 6 and
12 seconds and writes one JSON line each: for every 512 MiB of physical memory that has RAM the pages that are free,
movable (page cache and programs' memory), slab, page tables, and `other`: taken by the kernel or a driver without a
mark, as the IOMMU's tables and network buffers are. It opens the files as root, then becomes USER for good.
"""

import array
import json
import os
import pwd
import sys
import time

PAGE = os.sysconf("SC_PAGE_SIZE")
BLOCK = (512 << 20) // PAGE
FREE_GIB = 105
# Bits of /proc/kpageflags, Documentation/admin-guide/mm/pagemap.rst
SLAB, LRU, BUDDY, ANON, NOPAGE, PGTABLE, OFFLINE = (1 << bit for bit in (7, 5, 10, 12, 20, 26, 23))
KINDS = ("free", "movable", "slab", "tables", "other")


def mem_free_gib(meminfo: int) -> float:
    text = os.pread(meminfo, 4096, 0).decode()
    return next(int(line.split()[1]) for line in text.splitlines() if line.startswith("MemFree:")) / 2**20


def look(flags_file: int, ranges: list) -> dict:
    blocks = {}
    for low, high in ranges:
        for first in range(low // PAGE // BLOCK * BLOCK, high // PAGE + 1, BLOCK):
            begin, end = max(first, low // PAGE), min(first + BLOCK, high // PAGE + 1)
            raw = os.pread(flags_file, 8 * (end - begin), 8 * begin)
            words = array.array("Q", raw)
            count = blocks.setdefault(first // BLOCK, dict.fromkeys(KINDS, 0))
            seen = {}
            for word in words:
                seen[word] = seen.get(word, 0) + 1
            for word, pages in seen.items():
                if word & (NOPAGE | OFFLINE):
                    continue
                kind = ("free" if word & BUDDY else "slab" if word & SLAB else "tables" if word & PGTABLE
                        else "movable" if word & (LRU | ANON) else "other")
                count[kind] += pages
    return blocks


def main() -> None:
    folder, user = sys.argv[1], pwd.getpwnam(sys.argv[2])
    until = time.time() + 3600 * float(sys.argv[3] if len(sys.argv) > 3 else 12)
    with open("/proc/iomem") as iomem:
        ranges = [tuple(int(end, 16) for end in line.split(" : ")[0].split("-")) for line in iomem
                  if line.endswith(": System RAM\n") and not line.startswith(" ")]
    flags_file, meminfo = os.open("/proc/kpageflags", os.O_RDONLY), os.open("/proc/meminfo", os.O_RDONLY)
    os.setgroups([])
    os.setgid(user.pw_gid)
    os.setuid(user.pw_uid)
    os.nice(19)
    os.sched_setaffinity(0, range(10, 15))
    with open(f"{folder}/who-pid", "w") as pid:
        pid.write(f"{os.getpid()}\n")
    armed = True
    with open(f"{folder}/who-holds-blocks.jsonl", "a", buffering=1) as log:
        while time.time() < until:
            free = mem_free_gib(meminfo)
            if free < FREE_GIB:
                armed = True
            elif armed:
                armed = False
                begin = time.monotonic()
                for after in (2, 6, 12):
                    time.sleep(max(0, begin + after - time.monotonic()))
                    start = time.monotonic()
                    blocks = look(flags_file, ranges)
                    log.write(json.dumps({"t": round(time.time(), 1), "after": after, "free_gib": round(mem_free_gib(meminfo), 1),
                                          "took_s": round(time.monotonic() - start, 2),
                                          "blocks": {number: list(count.values()) for number, count in blocks.items()}}) + "\n")
            time.sleep(1)


if __name__ == "__main__":
    main()
