"""Log the free blocks of this node every 30 seconds: one JSON line per reading.

    sudo -n python3 free_blocks_logger.py OUTPUT_DIR USER [HOURS [SECONDS]]      SECONDS between two readings

It opens /proc/pagetypeinfo as root (nobody else may), then becomes USER for good. It reads three files under /proc
and nothing else, starts no other process, runs at nice 19 on the efficiency cores that are kept free for the host,
and ends by itself after HOURS (24).

Each line: `t` (Unix time), `free` (blocks per order for each zone and page type, only rows that are not empty),
`types` (512 MiB blocks per page type) and `kib` (fields of /proc/meminfo).
"""

import json
import os
import pwd
import re
import sys
import time

FIELDS = ("MemFree", "MemAvailable", "Cached", "AnonPages", "Unevictable", "SUnreclaim", "SReclaimable", "PageTables",
          "SecPageTables", "GPUActive", "HugePages_Total", "Hugetlb")
FREE = re.compile(r"zone\s+(\w+), type\s+(\w+)\s+([\d ]+)")
KINDS = ("Unmovable", "Movable", "Reclaimable", "HighAtomic", "CMA", "Isolate")


def main() -> None:
    folder, user = sys.argv[1], pwd.getpwnam(sys.argv[2])
    end = time.time() + 3600 * float(sys.argv[3] if len(sys.argv) > 3 else 24)
    every = float(sys.argv[4] if len(sys.argv) > 4 else 30)
    files = [os.open(f"/proc/{name}", os.O_RDONLY) for name in ("pagetypeinfo", "meminfo")]
    os.setgroups([])
    os.setgid(user.pw_gid)
    os.setuid(user.pw_uid)
    os.nice(19)
    os.sched_setaffinity(0, range(10, 15))
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/pid", "w") as pid:
        pid.write(f"{os.getpid()}\n")
    with open(f"{folder}/free-blocks.jsonl", "a", buffering=1) as log:
        while time.time() < end:
            begin = time.monotonic()
            blocks, meminfo = (os.pread(file, 1 << 16, 0).decode() for file in files)
            free, types = {}, {}
            for line in blocks.splitlines():
                if found := FREE.search(line):
                    counts = [int(count) for count in found[3].split()]
                    if any(counts):
                        free[f"{found[1]}/{found[2]}"] = counts
                elif line.startswith("Node 0, zone"):
                    name, counts = line[len("Node 0, zone"):].split(None, 1)
                    types[name] = dict(zip(KINDS, (int(count) for count in counts.split())))
            values = dict(line.split(":", 1) for line in meminfo.splitlines())
            log.write(json.dumps({"t": round(time.time(), 1), "ms": round((time.monotonic() - begin) * 1e3, 2),
                                  "free": free, "types": types,
                                  "kib": {name: int(values[name].split()[0]) for name in FIELDS if name in values}}) + "\n")
            time.sleep(max(0, every - (time.monotonic() - begin)))


if __name__ == "__main__":
    main()
