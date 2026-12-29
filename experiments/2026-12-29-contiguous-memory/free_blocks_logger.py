"""Log the free blocks of this node every 30 seconds: one JSON line per reading.

    sudo -n python3 free_blocks_logger.py OUTPUT_DIR USER [HOURS [SECONDS]]      SECONDS between two readings

For a minute after free memory has changed by 1 GiB between two readings (an engine starts or stops) it reads four
times a second.

It opens /proc/pagetypeinfo as root (nobody else may), then becomes USER for good. It reads five files under /proc
and nothing else, starts no other process, runs at nice 19 on the efficiency cores that are kept free for the host,
and ends by itself after HOURS (24).

Each line: `t` (Unix time), `free` (blocks per order for each zone and page type, only rows that are not empty),
`types` (512 MiB blocks per page type), `kib` (fields of /proc/meminfo), `vm` (the counters of /proc/vmstat for pages
taken, freed, moved, reclaimed and compacted, as they stand) and `ticks` (processor time of the kernel's threads that
compact and reclaim, in 1/100 s, user and system together), `core` (the core each of them ran on last).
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
COUNTERS = ("pgalloc", "pgfree", "pgmigrate", "compact", "thp_fault", "thp_split", "thp_migration", "pgsteal", "pgscan",
            "kswapd", "pageoutrun", "drop_", "allocstall", "unevictable_pgs_", "pgfault", "pgmajfault")
THREADS = ("kcompactd0", "kswapd0")
KINDS = ("Unmovable", "Movable", "Reclaimable", "HighAtomic", "CMA", "Isolate")


def main() -> None:
    folder, user = sys.argv[1], pwd.getpwnam(sys.argv[2])
    end = time.time() + 3600 * float(sys.argv[3] if len(sys.argv) > 3 else 24)
    every = float(sys.argv[4] if len(sys.argv) > 4 else 30)
    files = [os.open(f"/proc/{name}", os.O_RDONLY) for name in ("pagetypeinfo", "meminfo", "vmstat")]
    threads = {}
    for process in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{process}/comm") as comm:
                if (name := comm.read().strip()) in THREADS:
                    threads[name] = os.open(f"/proc/{process}/stat", os.O_RDONLY)
        except OSError:
            pass  # it ended meanwhile
    os.setgroups([])
    os.setgid(user.pw_gid)
    os.setuid(user.pw_uid)
    os.nice(19)
    os.sched_setaffinity(0, range(10, 15))
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/pid", "w") as pid:
        pid.write(f"{os.getpid()}\n")
    with open(f"{folder}/free-blocks.jsonl", "a", buffering=1) as log:
        last_free, quick_until = 0, 0.0
        while time.time() < end:
            begin = time.monotonic()
            blocks, meminfo, vmstat = (os.pread(file, 1 << 16, 0).decode() for file in files)
            free, types = {}, {}
            for line in blocks.splitlines():
                if found := FREE.search(line):
                    counts = [int(count) for count in found[3].split()]
                    if any(counts):
                        free[f"{found[1]}/{found[2]}"] = counts
                elif line.startswith("Node 0, zone"):
                    name, counts = line[len("Node 0, zone"):].split(None, 1)
                    types[name] = dict(zip(KINDS, (int(count) for count in counts.split())))
            counters = {name: int(count) for name, count in (line.split() for line in vmstat.splitlines())
                        if name.startswith(COUNTERS)}
            stats = {name: os.pread(file, 4096, 0).decode().rsplit(")", 1)[1].split() for name, file in threads.items()}
            ticks = {name: int(stat[11]) + int(stat[12]) for name, stat in stats.items()}
            cores = {name: int(stat[36]) for name, stat in stats.items()}
            values = dict(line.split(":", 1) for line in meminfo.splitlines())
            log.write(json.dumps({"t": round(time.time(), 2), "ms": round((time.monotonic() - begin) * 1e3, 2),
                                  "free": free, "types": types,
                                  "kib": {name: int(values[name].split()[0]) for name in FIELDS if name in values},
                                  "vm": counters, "ticks": ticks, "core": cores}) + "\n")
            now_free = int(values["MemFree"].split()[0])
            if abs(now_free - last_free) >= 1 << 20:
                quick_until = begin + 60
            last_free = now_free
            time.sleep(max(0, (min(every, 0.25) if begin < quick_until else every) - (time.monotonic() - begin)))


if __name__ == "__main__":
    main()
