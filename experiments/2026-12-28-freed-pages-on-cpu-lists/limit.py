#!/usr/bin/env python3
"""What a limit on the per-CPU page lists hides and costs: limit.py OUT.json [worst]

Measures the node as it is set now and changes nothing; limits.sh sets the limit. Uses the child process of
lists.py, which takes and frees GPU memory with the calls that ``expert_slots/cache.py`` makes.

    moves    20 long prompts on one CPU, and 20 with the thread moved to another CPU between freeing and taking:
             the time of each step, and what MemAvailable does not see after it
    busy     the same moves while 8 processes take and free ordinary memory page by page on other CPUs, and how
             much those get done with and without the moves: all of them use the kernel's shared lists and their lock
             (a list grows only on a CPU that has taken memory, so here most CPUs that free keep little)
    rest     what stays on the lists of all CPUs, 0 to 60 s after every CPU has freed 1 GiB

With `worst` only this: 20 long prompts in which the thread frees on the CPU where it took the memory, and takes on the next one.
"""

import json
import mmap
import multiprocessing
import os
import statistics
import sys
import time

from lists import CPUS, MIB, PAGE, PAGESET, PROMPT_TAILS, SLOT_TAILS, Child, now, read

WORKERS, WORKER_BYTES = 8, 256 * MIB


def limits():
    """high_min and high_max of the Normal zone, in MiB."""
    with open("/proc/zoneinfo") as f:
        found = PAGESET.search(f.read().split("Normal", 1)[1])
    return {"least_mib": int(found[5]) * PAGE / MIB, "most_mib": int(found[6]) * PAGE / MIB}


def moves(cycles, changes_cpu):
    c, rows = Child(), []
    cpus = CPUS if changes_cpu else CPUS[-1:]  # the workers of `busy` run on the first ones
    c.do("cpu", {cpus[0]})
    for i, n in enumerate(SLOT_TAILS):
        c.do("take", f"slots{i}", n, "map")
    time.sleep(1.5)
    start = now()

    def step(what, blocks, name):
        begin = time.perf_counter()
        for i, n in enumerate(blocks):
            c.do(what, f"{name}{i}", *((n, "map") if what == "take" else ()))
        return 1e3 * (time.perf_counter() - begin)

    for k in range(cycles):
        if changes_cpu:
            c.do("cpu", {cpus[2 * k % len(cpus)]})
        row = {"slots_free_ms": step("give", SLOT_TAILS, "slots")}
        row["hidden_mib"] = (now()["lists"] - start["lists"]) / MIB
        if changes_cpu:
            c.do("cpu", {cpus[(2 * k + 1) % len(cpus)]})
        row["prompt_take_ms"] = step("take", PROMPT_TAILS, "prompt")
        row["prompt_free_ms"] = step("give", PROMPT_TAILS, "prompt")
        row["slots_take_ms"] = step("take", SLOT_TAILS, "slots")
        state = now()
        row["unseen_after_mib"] = (start["available"] - state["available"]) / MIB
        row["lists_after_mib"] = (state["lists"] - start["lists"]) / MIB
        rows.append(row)
    c.end()
    return rows


def worker(cpu, stop, done):
    os.sched_setaffinity(0, {cpu})
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_POPULATE", 0x8000)
    while not stop.is_set():
        mmap.mmap(-1, WORKER_BYTES, flags=flags).close()
        done.value += WORKER_BYTES


def busy():
    context = multiprocessing.get_context("spawn")
    stop, done = context.Event(), [context.Value("Q", 0, lock=False) for _ in range(WORKERS)]
    workers = [context.Process(target=worker, args=(CPUS[i], stop, done[i]), daemon=True) for i in range(WORKERS)]
    for w in workers:
        w.start()
    time.sleep(1.5)

    def rate(run):
        before, begin = sum(d.value for d in done), time.perf_counter()
        result = run()
        return result, (sum(d.value for d in done) - before) / 2**30 / (time.perf_counter() - begin)

    try:
        _, alone = rate(lambda: time.sleep(4))
        rows, beside = rate(lambda: moves(8, False))
    finally:
        stop.set()
        for w in workers:
            w.join(30)
    return {"rows": rows, "workers_alone_gib_s": alone, "workers_beside_gib_s": beside}


def rest():
    c = Child()
    for _ in range(2):  # the first round raises the limit of each list, the second fills it
        for cpu in CPUS:
            c.do("cpu", {cpu})
            c.do("take", "x", 1024 * MIB, "map")
            c.do("give", "x")
    c.end()
    begin, out = time.monotonic(), []
    for at in (0, 10, 30, 60):
        time.sleep(max(0, begin + at - time.monotonic()))
        out.append({"s": at, "all_lists_mib": now()["lists"] / MIB})
    return out


def worst(cycles=20):
    c, out, cpu = Child(), [], 0

    def next_cpu():
        nonlocal cpu
        cpu += 1
        c.do("cpu", {CPUS[cpu % len(CPUS)]})

    next_cpu()
    for i, n in enumerate(SLOT_TAILS):
        c.do("take", f"slots{i}", n, "map")
    time.sleep(1.5)
    start = now()
    for _ in range(cycles):
        for i in range(len(SLOT_TAILS)):
            c.do("give", f"slots{i}")
        next_cpu()
        for i, n in enumerate(PROMPT_TAILS):
            c.do("take", f"prompt{i}", n, "map")
        for i in range(len(PROMPT_TAILS)):
            c.do("give", f"prompt{i}")
        next_cpu()
        for i, n in enumerate(SLOT_TAILS):
            c.do("take", f"slots{i}", n, "map")
        state = now()
        out.append({"unseen_mib": (start["available"] - state["available"]) / MIB, "lists_mib": (state["lists"] - start["lists"]) / MIB})
    c.end()
    return out


if __name__ == "__main__":
    result = {"node": os.uname().nodename, "kernel": os.uname().release, "page_kib": PAGE >> 10, "driver": read("/sys/module/nvidia/version"),
              "fraction": int(read("/proc/sys/vm/percpu_pagelist_high_fraction")), **limits()}
    print(f"fraction {result['fraction']}: a list rests at {result['least_mib']:.1f} MiB or less and may grow to {result['most_mib']:.1f}")
    if sys.argv[2:] == ["worst"]:
        rows = result["worst"] = worst()
        print("MemAvailable too low after prompt 1, 2, 5, 10, 20: " + ", ".join(f"{rows[k - 1]['unseen_mib']:.0f}" for k in (1, 2, 5, 10, 20))
              + f" MiB, at most {max(r['unseen_mib'] for r in rows):.0f}; more on the lists at most {max(r['lists_mib'] for r in rows):.0f}")
        with open(sys.argv[1], "w") as f:
            json.dump(result, f, indent=1)
        sys.exit()
    result["one_cpu"], result["other_cpu"] = moves(20, False), moves(20, True)
    result["busy"], result["rest"] = busy(), rest()
    names = ("slots_free_ms", "prompt_take_ms", "prompt_free_ms", "slots_take_ms", "hidden_mib", "unseen_after_mib", "lists_after_mib")
    print("medians".rjust(22) + "".join(f"{n:>18}" for n in names) + "   worst unseen_after_mib")
    for name, rows in (("one CPU", result["one_cpu"]), ("another CPU", result["other_cpu"]), ("beside 8 workers", result["busy"]["rows"])):
        print(name.rjust(22) + "".join(f"{statistics.median(r[n] for r in rows):18.1f}" for n in names) + f"   {max(r['unseen_after_mib'] for r in rows):.0f}")
    print(f"workers: {result['busy']['workers_alone_gib_s']:.1f} GiB/s alone, {result['busy']['workers_beside_gib_s']:.1f} beside the moves")
    print("on all lists: " + ", ".join(f"{r['all_lists_mib']:.0f} MiB after {r['s']} s" for r in result["rest"]), flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=1)
