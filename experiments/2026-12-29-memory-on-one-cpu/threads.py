#!/usr/bin/env python3
"""On which CPUs the threads of a running engine may run: threads.py CONTAINER

Reads /proc only. The last number is the CPU a thread was on last. Threads that may run on one CPU with the main thread are marked.
"""
import os, subprocess, sys

group = subprocess.run(["docker", "top", sys.argv[1], "-eo", "pid"], capture_output=True, text=True, check=True).stdout.split()[1:]
for pid in group:
    try:
        name = open(f"/proc/{pid}/comm").read().strip()
        if "EngineCor" not in name and "Worker" not in name:  # Linux keeps 15 characters
            continue
        rows = []
        for tid in sorted(os.listdir(f"/proc/{pid}/task"), key=int):
            status = dict(line.split(":", 1) for line in open(f"/proc/{pid}/task/{tid}/status") if ":" in line)
            last = open(f"/proc/{pid}/task/{tid}/stat").read().rsplit(")", 1)[1].split()[36]
            rows.append((tid, status["Name"].strip(), status["Cpus_allowed_list"].strip(), last))
        main = next(row for row in rows if row[0] == pid)
        print(f"{name} pid {pid}: {len(rows)} threads, the main thread may run on CPU {main[2]}")
        for tid, comm, cpus, last in rows:
            print(f"  {comm:16} {cpus:14} {last:>3}{'  with the main thread' if tid != pid and cpus == main[2] else ''}")
    except (OSError, StopIteration, KeyError) as error:
        print(pid, error)
