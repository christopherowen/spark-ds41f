#!/usr/bin/env python3
"""locked.py CONTAINER: the host memory that the container's processes hold locked, on this node, as root: VmLck (mlock), VmPin (pinned for the network card and the
drive) and every locked mapping of 1 MiB or more. CUDA's own registration is not listed by Linux; the engine does not start if it fails for memory that kernels read.
Exit status 1 if nothing is locked."""
import collections, re, subprocess, sys

pids = [int(p) for p in subprocess.run(["docker", "top", sys.argv[1], "-eo", "pid"], capture_output=True, text=True, check=True).stdout.split()[1:]]
locked = pinned = 0
sizes = collections.Counter()
for pid in pids:
    try:
        status, maps = open(f"/proc/{pid}/status").read(), open(f"/proc/{pid}/smaps").read()
    except (FileNotFoundError, ProcessLookupError):
        continue
    for name, value in re.findall(r"^(VmLck|VmPin):\s+(\d+) kB", status, re.M):
        if name == "VmLck":
            locked += int(value) << 10
        else:
            pinned += int(value) << 10
    for size, flags in re.findall(r"^Size:\s+(\d+) kB$.*?^VmFlags: ([^\n]*)$", maps, re.M | re.S):
        if "lo" in flags.split():
            sizes[int(size) << 10] += 1
print(f"{len(pids)} processes, {locked} bytes locked, {pinned} bytes pinned; {sum(sizes.values())} locked mappings:",
      ", ".join(f"{n} x {s}" for s, n in sorted(sizes.items(), reverse=True) if s >= 1 << 20) or "none of 1 MiB or more")
sys.exit(locked == 0)
