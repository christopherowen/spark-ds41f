#!/usr/bin/env python3
"""How much free memory lies on the per-CPU lists while an engine serves: watch.py OUT.jsonl MINUTES [SECONDS]

One reading of /proc/meminfo and /proc/zoneinfo every SECONDS (2), under a millisecond each. No CUDA, no setting changed.
Lists of less than 1 MiB are added up under "rest". Bytes are MiB.
"""

import json
import os
import re
import sys
import time

LIST = re.compile(r"cpu: (\d+)\s+count:\s+(\d+)")
page = os.sysconf("SC_PAGE_SIZE")
end = time.monotonic() + float(sys.argv[2]) * 60
step = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
with open(sys.argv[1], "a") as out:
    while time.monotonic() < end:
        with open("/proc/meminfo") as f:
            memory = {line.split(":")[0]: int(line.split()[1]) >> 10 for line in f}
        cpus = {}
        with open("/proc/zoneinfo") as f:
            for cpu, count in LIST.findall(f.read()):
                cpus[cpu] = cpus.get(cpu, 0) + int(count) * page / 2**20
        row = {"t": time.strftime("%H:%M:%S", time.gmtime()), "free": memory["MemFree"], "available": memory["MemAvailable"], "lists": round(sum(cpus.values())),
               "cpus": {c: round(v) for c, v in cpus.items() if v >= 1}, "rest": round(sum(v for v in cpus.values() if v < 1), 1)}
        out.write(json.dumps(row) + "\n")
        out.flush()
        time.sleep(step)
