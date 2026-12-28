#!/usr/bin/env python3
"""Where GPU memory goes when it is given back: lists.py OUT.json [sizes,decay,prompts]

Standard library and libcuda only. A child process takes and frees memory with the calls that
``expert_slots/cache.py`` makes; this process never opens CUDA and reads the kernel's counters. For
every step it splits what a free should have returned into

    free     MemFree went up
    lists    pages on the per-CPU lists of /proc/zoneinfo: free for the kernel, but in neither MemFree nor MemAvailable
    missing  the rest: kept by the driver, by CUDA or by us

Changes no setting. Stops before MemAvailable falls below FLOOR.
"""

import ctypes
import json
import multiprocessing
import os
import re
import sys
import time

MIB = 1 << 20
FLOOR = 12 << 30
GRANULE = 2 * MIB
PAGE = os.sysconf("SC_PAGE_SIZE")
CPUS = sorted(os.sched_getaffinity(0))
# About what one Spark moves between its last 526 expert slots and the buffers of a long prompt.
SLOT_TAILS = [5940 * MIB, 2970 * MIB]
PROMPT_TAILS = [282 * MIB, 562 * MIB, 336 * MIB, 336 * MIB] + [640 * MIB] * 10


def meminfo():
    values = {}
    with open("/proc/meminfo") as f:
        for line in f:
            name, value = line.split(":")
            values[name] = int(value.split()[0]) * 1024
    return values


PAGESET = re.compile(r"cpu: (\d+)\s+count:\s+(\d+)\s+high:\s+(\d+)\s+batch:\s+(\d+)(?:\s+high_min:\s+(\d+)\s+high_max:\s+(\d+))?")


def lists():
    """Bytes on each CPU's lists, over all zones."""
    count = dict.fromkeys(CPUS, 0)
    with open("/proc/zoneinfo") as f:
        for cpu, pages, *_ in PAGESET.findall(f.read()):
            count[int(cpu)] = count.get(int(cpu), 0) + int(pages) * PAGE
    return count


def now():
    m, on = meminfo(), lists()
    return {"free": m["MemFree"], "available": m["MemAvailable"], "lists": sum(on.values()), "by_cpu": on}


class Memory:
    """The child's side: one address range per block, one handle in it, as ``_MappedDeviceArray`` does it."""

    class Prop(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("handle_types", ctypes.c_int), ("location_type", ctypes.c_int),
                    ("location_id", ctypes.c_int), ("security", ctypes.c_void_p), ("compression", ctypes.c_ubyte),
                    ("rdma", ctypes.c_ubyte), ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]

    class Access(ctypes.Structure):
        _fields_ = [("location_type", ctypes.c_int), ("location_id", ctypes.c_int), ("flags", ctypes.c_int)]

    def __init__(self):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        device, context = ctypes.c_int(), ctypes.c_void_p()
        self.call("cuDeviceGet", ctypes.byref(device), 0)
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(context), device)
        self.call("cuCtxSetCurrent", context)
        self.blocks = {}

    def call(self, name, *args):
        error = getattr(self.cuda, name)(*args)
        if error:
            raise RuntimeError(f"{name}: CUDA error {error}")

    def info(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        return free.value

    def take(self, name, nbytes, kind):
        if meminfo()["MemAvailable"] - nbytes < FLOOR:
            raise RuntimeError(f"{nbytes / 2**30:.1f} GiB would leave less than {FLOOR >> 30} GiB available")
        address, size = ctypes.c_uint64(), ctypes.c_size_t(nbytes)
        if kind == "malloc":
            self.call("cuMemAlloc_v2", ctypes.byref(address), size)
            self.blocks[name] = (kind, address, None, size)
            return
        handle, prop, access = ctypes.c_uint64(), self.Prop(type=1, location_type=1), self.Access(1, 0, 3)
        none = ctypes.c_uint64(0)
        self.call("cuMemAddressReserve", ctypes.byref(address), size, ctypes.c_size_t(GRANULE), none, none)
        self.call("cuMemCreate", ctypes.byref(handle), size, ctypes.byref(prop), none)
        self.call("cuMemMap", address, size, ctypes.c_size_t(0), handle, none)
        self.call("cuMemSetAccess", address, size, ctypes.byref(access), ctypes.c_size_t(1))
        self.blocks[name] = (kind, address, handle, size)

    def give(self, name):
        kind, address, handle, size = self.blocks.pop(name)
        if kind == "malloc":
            self.call("cuMemFree_v2", address)
            return
        self.call("cuMemUnmap", address, size)
        self.call("cuMemRelease", handle)
        self.call("cuMemAddressFree", address, size)


def child(pipe):
    try:
        memory = Memory()
        pipe.send(("ready", None))
        while True:
            what, *args = pipe.recv()
            answer = None
            if what == "end":
                return
            if what == "cpu":
                os.sched_setaffinity(0, args[0])
            elif what == "take":
                memory.take(*args)
            elif what == "give":
                memory.give(*args)
            elif what == "info":
                answer = memory.info()
            elif what == "spin":  # as busy as an engine's main thread
                end = time.monotonic() + args[0]
                while time.monotonic() < end:
                    pass
            pipe.send(("ok", answer))
    except Exception as error:  # the parent reports it and ends the run
        pipe.send(("error", repr(error)))


class Child:
    def __init__(self):
        context = multiprocessing.get_context("spawn")
        self.pipe, other = context.Pipe()
        self.process = context.Process(target=child, args=(other,), daemon=True)
        self.process.start()
        self.wait()

    def wait(self):
        if not self.pipe.poll(300):
            raise RuntimeError("no answer from the child")
        what, answer = self.pipe.recv()
        if what == "error":
            raise RuntimeError(answer)
        return answer

    def do(self, *command):
        self.pipe.send(command)
        return self.wait()

    def end(self):
        self.pipe.send(("end",))
        self.process.join(60)


def mib(nbytes):
    return round(nbytes / MIB, 1)


def split(before, after, nbytes):
    """What a free of ``nbytes`` returned, in MiB."""
    free, on = after["free"] - before["free"], after["lists"] - before["lists"]
    return {"size": mib(nbytes), "free": mib(free), "lists": mib(on), "missing": mib(nbytes - free - on),
            "pages": nbytes // PAGE, "free_pages": free // PAGE, "list_pages": on // PAGE, "missing_pages": (nbytes - free - on) // PAGE,
            "available": mib(after["available"] - before["available"])}


def sizes(out):
    """Take and free blocks of growing size on one CPU, then the same size again."""
    print("\nWhat a free returns, MiB. 'after 1.5 s' is read once the kernel has added up its counters")
    print(f"{'call':>7} {'size':>7} | {'MemFree':>8} {'lists':>7} {'missing':>8} {'MemAvail':>8} {'CUDA free':>9} | after 1.5 s: "
          f"{'MemFree':>8} {'lists':>7} | pages {'given':>7} {'MemFree':>8} {'lists':>7} {'missing':>8}")
    c = Child()
    c.do("cpu", {CPUS[-1]})
    for kind, size in [("map", s) for s in (2, 16, 64, 282, 640, 2048, 8192, 640, 282)] + [("malloc", 640), ("malloc", 8192)]:
        nbytes = size * MIB
        c.do("take", "x", nbytes, kind)
        time.sleep(1.5)
        before, info = now(), c.do("info")
        c.do("give", "x")
        after, info_after = now(), c.do("info")
        time.sleep(1.5)
        row = split(before, after, nbytes) | {"call": kind, "cuda": mib(info_after - info), "later": split(before, now(), nbytes)}
        out.append(row)
        later = row["later"]
        print(f"{kind:>7} {size:7} | {row['free']:8} {row['lists']:7} {row['missing']:8} {row['available']:8} {row['cuda']:9} |              "
              f"{later['free']:8} {later['lists']:7} |       {later['pages']:7} {later['free_pages']:8} {later['list_pages']:7} {later['missing_pages']:8}", flush=True)
    c.end()


def decay(out, seconds=100):
    """How long the pages stay: one CPU idle after the free, one busy, one whose process has ended."""
    cpus = {"idle": CPUS[-2], "busy": CPUS[-3], "ended": CPUS[-4]}
    start = now()
    children = {}
    for name, cpu in cpus.items():
        children[name] = c = Child()
        c.do("cpu", {cpu})
        for _ in range(2):  # the first time raises the list's limit, the second free fills it
            c.do("take", "x", 8192 * MIB, "map")
            c.do("give", "x")
    children["ended"].end()
    children["busy"].pipe.send(("spin", seconds + 5))
    print("\nSeconds after the free, MiB on the CPU's lists: " + ", ".join(f"{n} (cpu {c})" for n, c in cpus.items()))
    begin = time.monotonic()
    for at in [0, 1, 2, 5, 10, 20, 30, 45, 60, 80, seconds]:
        time.sleep(max(0, begin + at - time.monotonic()))
        state = now()
        row = {"s": at} | {n: mib(state["by_cpu"][c]) for n, c in cpus.items()} | {
            "all_lists": mib(state["lists"]), "free_since_start": mib(state["free"] - start["free"])}
        out.append(row)
        print(f"{at:5} s  " + "  ".join(f"{n} {row[n]:7}" for n in cpus) + f"  all {row['all_lists']:7}  MemFree against the start {row['free_since_start']:8}", flush=True)
    children["busy"].wait()
    children["busy"].end()
    children["idle"].end()


def prompts(out, cycles=len(CPUS)):
    """Long prompts, one after another: the last slots give their memory to the prompt's buffers and get it back."""
    total = sum(SLOT_TAILS)
    for where in ("one CPU", "another CPU each time", "where the scheduler puts it", "another CPU between free and take"):
        c = Child()
        c.do("cpu", {CPUS[-5]} if where == "one CPU" else set(CPUS))
        for i, n in enumerate(SLOT_TAILS):
            c.do("take", f"slots{i}", n, "map")
        time.sleep(1.5)
        start = now()
        print(f"\n{cycles} long prompts, {where}. GiB against the state before them; all memory is back in the slots each time")
        for k in range(1, cycles + 1):
            if where.endswith("each time"):
                c.do("cpu", {CPUS[k % len(CPUS)]})
            for i in range(len(SLOT_TAILS)):
                c.do("give", f"slots{i}")
            if where.endswith("free and take"):
                c.do("cpu", {CPUS[(2 * k) % len(CPUS)]})
            for i, n in enumerate(PROMPT_TAILS):
                c.do("take", f"prompt{i}", n, "map")
            during = now()
            if not where.startswith("one"):
                c.do("spin", 0.3)
            if where.endswith("each time"):  # the memory comes back four steps later, wherever the thread is then
                c.do("cpu", {CPUS[(k + 7) % len(CPUS)]})
            for i in range(len(PROMPT_TAILS)):
                c.do("give", f"prompt{i}")
            between = now()  # the engine's check reads MemAvailable about here
            if where.endswith("free and take"):
                c.do("cpu", {CPUS[(2 * k + 1) % len(CPUS)]})
            for i, n in enumerate(SLOT_TAILS):
                c.do("take", f"slots{i}", n, "map")
            after = now()
            gib = {f"{name}_{key}": round((state[key] - start[key]) / 2**30, 3)
                   for name, state in (("during", during), ("between", between), ("after", after)) for key in ("free", "available", "lists")}
            gib["lost"] = round(-(after["free"] + after["lists"] - start["free"] - start["lists"]) / 2**30, 3)
            out.append({"where": where, "prompt": k} | gib)
            if k in (1, 2, 3, 5, 10, 15, cycles):
                print(f"{k:4}  after it: MemAvailable {gib['after_available']:+.2f}, on lists {gib['after_lists']:+.2f}, lost {gib['lost']:+.3f}"
                      f" | slots free: MemAvailable {gib['between_available']:+.2f} of {total / 2**30:.2f}, on lists {gib['between_lists']:+.2f}", flush=True)
        c.end()
        time.sleep(1.5)
        end = now()
        print(f"      process ended: {(end['free'] - start['free']) / 2**30:+.2f} GiB MemFree, {(end['lists'] - start['lists']) / 2**30:+.2f} on lists, of {total / 2**30:.2f} it had")
        out.append({"where": where, "ended_free": end["free"] - start["free"], "ended_lists": end["lists"] - start["lists"]})


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as error:
        return f"unreadable: {error.strerror}"


if __name__ == "__main__":
    wanted = (sys.argv[2] if len(sys.argv) > 2 else "sizes,decay,prompts").split(",")
    with open("/proc/zoneinfo") as f:
        zoneinfo = f.read()
    zones = []
    for text in zoneinfo.split("Node ")[1:]:
        found = PAGESET.search(text)
        managed = re.search(r"managed\s+(\d+)", text)
        if found and managed and int(managed[1]):
            _, _, _, batch, low, high = found.groups()
            zones.append({"zone": text.split("\n")[0].split()[-1], "managed_gib": round(int(managed[1]) * PAGE / 2**30, 1), "batch_pages": int(batch),
                          "least_mib": mib(int(low or 0) * PAGE), "most_mib": mib(int(high or 0) * PAGE)})
    result = {
        "node": os.uname().nodename, "kernel": os.uname().release, "page_kib": PAGE >> 10, "cpus": len(CPUS),
        "driver": read("/sys/module/nvidia/version"),
        "driver_pools": [line for line in read("/proc/driver/nvidia/params").splitlines() if "Pool" in line],
        "settings": {name: read(f"/proc/sys/vm/{name}") for name in
                     ("min_free_kbytes", "watermark_scale_factor", "watermark_boost_factor", "percpu_pagelist_high_fraction", "stat_interval")},
        "zones": zones, "start": now(),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "start"}, indent=1))
    try:
        for name in wanted:
            result[name] = []
            {"sizes": sizes, "decay": decay, "prompts": prompts}[name](result[name])
    finally:
        result["end"] = now()
        with open(sys.argv[1], "w") as f:
            json.dump(result, f, indent=1)
