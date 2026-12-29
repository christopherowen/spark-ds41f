"""usage: age.py PID SECONDS OUT.txt   (as root on the node, beside `bpftrace gpu_ranges.bt`)

Takes the mark "used lately" from every page of a serving engine that is not locked or pinned, again and again, as the kernel does by
itself when memory is short (MADV_COLD). Whatever the GPU reads through the process's ordinary page tables then makes it fault, and
gpu_ranges.bt tells the addresses. Prints the process's memory areas, so that an address can be named."""
import ctypes
import os
import re
import sys
import time

pid, seconds = int(sys.argv[1]), float(sys.argv[2])
libc = ctypes.CDLL(None, use_errno=True)
PIDFD_OPEN, PROCESS_MADVISE, MADV_COLD = 434, 440, 20
pidfd = libc.syscall(PIDFD_OPEN, pid, 0)
assert pidfd >= 0, os.strerror(ctypes.get_errno())


class Vec(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]


def areas():
    with open(f"/proc/{pid}/maps") as f:
        for line in f:
            m = re.match(r"([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ (\S+) \S+ *(.*)", line)
            yield int(m[1], 16), int(m[2], 16), m[3], m[5]


with open(sys.argv[3], "w") as out:
    for start, end, mode, name in areas():
        out.write(f"{start:x} {end:x} {mode} {name}\n")
end_time, rounds = time.time() + seconds, 0
while time.time() < end_time:
    marked = refused = 0
    for start, end, mode, name in areas():
        if "r" not in mode or "nvidia" in name or name.startswith("[v"):
            continue
        vec = Vec(start, end - start)
        done = libc.syscall(PROCESS_MADVISE, pidfd, ctypes.byref(vec), ctypes.c_ulong(1), MADV_COLD, 0)
        if done > 0:
            marked += done
        else:
            refused += end - start
    rounds += 1
    if rounds in (1, 10):
        print(f"{time.strftime('%T', time.gmtime())} marked {marked / 2**30:.2f} GiB of address space, refused {refused / 2**30:.2f}", flush=True)
    time.sleep(1)
print("rounds", rounds)
