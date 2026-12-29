#!/usr/bin/env python3
"""guard.py MOST_GIB FLOOR_GIB -- COMMAND...: run a command that takes GPU memory without taking the node down.
sudo guard.py --container NAME FLOOR_GIB LIMIT_GIB: watch a container that somebody else starts, until it ends.

A container's memory limit is not enough: spark-0011 went down under one of 114 GiB, by GPU memory, and the kernel's
out-of-memory killer did not step in. So this starts the command only if the node can give it MOST_GIB and keep
FLOOR_GIB, looks at MemAvailable every 10 ms while it runs, and kills it, with all it started, below FLOOR_GIB. Its own
memory is locked, so it goes on when nothing is left. A single large allocation cannot be interrupted: MOST_GIB has to
be what the command really takes. Inside a container it is the first process, and the container ends with it.
Prints the lowest MemAvailable. Exit status 86: refused, 87: killed.

The second form waits up to five minutes for the container, gives it a hard limit of LIMIT_GIB for its own (not GPU) memory,
without swap, and kills its first process, which ends all of it, below FLOOR_GIB. LIMIT_GIB 0 leaves its limits as they are.
"""
import ctypes, os, signal, subprocess, sys, time


def available_gib(file=open("/proc/meminfo", "rb", buffering=0)):
    text = os.pread(file.fileno(), 4096, 0)
    return int(text[text.index(b"MemAvailable:") + 13:].split(None, 1)[0]) / 2**20


def inspect(name):
    found = subprocess.run(["docker", "inspect", "-f", "{{.State.Pid}}", name], capture_output=True, text=True)
    return int(found.stdout) if found.returncode == 0 else 0


def watch_container(name, floor, limit):
    deadline = time.monotonic() + 300
    while not (pid := inspect(name)):
        if time.monotonic() > deadline:
            sys.exit("guard: the container did not start")
        time.sleep(0.1)
    if limit:
        limited = subprocess.run(["docker", "update", f"--memory={limit}g", f"--memory-swap={limit}g", name], capture_output=True, text=True)
        print(f"guard: watching {name}, limit {limit} GiB {'set' if limited.returncode == 0 else limited.stderr.strip()}", flush=True)
        if limited.returncode:
            os.kill(pid, signal.SIGKILL)
            sys.exit(1)
    else:
        print(f"guard: watching {name}", flush=True)
    lowest = available_gib()
    while os.path.exists(f"/proc/{pid}"):
        now = available_gib()
        lowest = min(lowest, now)
        if now < floor:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                break
            print(f"guard: killed {name}, {now:.2f} GiB available", flush=True)
            sys.exit(87)
        time.sleep(0.01)
    print(f"guard: lowest {lowest:.2f} GiB available", flush=True)


if ctypes.CDLL(None, use_errno=True).mlockall(3):
    print("guard: its memory is not locked", flush=True)
if sys.argv[1] == "--container":
    watch_container(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    sys.exit()
most, floor, command = float(sys.argv[1]), float(sys.argv[2]), sys.argv[4:]
assert sys.argv[3] == "--" and command, __doc__
if available_gib() - most < floor:
    print(f"guard: refused, {available_gib():.1f} GiB available, {most:.0f} wanted and {floor:.0f} to keep", flush=True)
    sys.exit(86)
process = subprocess.Popen(command, start_new_session=True)
for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(number, lambda *_: os.killpg(process.pid, signal.SIGKILL))
lowest, killed = available_gib(), False
while process.poll() is None:
    now = available_gib()
    lowest = min(lowest, now)
    if now < floor:
        os.killpg(process.pid, signal.SIGKILL)
        killed = True
    time.sleep(0.01)
print(f"guard: lowest {lowest:.1f} GiB available" + (f", killed below {floor:.0f}" if killed else ""), flush=True)
sys.exit(87 if killed else process.returncode if process.returncode >= 0 else 128 - process.returncode)
