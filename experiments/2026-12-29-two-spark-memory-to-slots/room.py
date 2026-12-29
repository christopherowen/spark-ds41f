#!/usr/bin/env python3
"""room.py BASE_BOOT_DIR MORE_SLOTS: is there room for that many more slots? Takes the lowest MemAvailable of a `base` boot on each node, from the engine's
first line of output to the end of its last request, and by calculation what the change frees (2.0 GiB) and what the slots take. Exit status 1 if less than
2.6 GiB would stay on a node."""
import calendar, json, os, re, sys, time

d, more = sys.argv[1], int(sys.argv[2])
FREES, SLOT, FLOOR = 2.0, 8925184 / 2**30, 2.6
end = max(r["last"] for f in ("client.json", "after.json") if os.path.exists(f"{d}/{f}") for g in json.load(open(f"{d}/{f}"))["groups"] for r in g["requests"])
fits = True
for node in ("head", "peer"):
    stamp = next(m[0] for l in open(f"{d}/{node}.log", errors="replace") if (m := re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", l)))
    begun = calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%S"))
    rows = [l.split() for l in open(f"{d}/{node}.samples") if not l.startswith("gpu")]
    least = min(int(r[2]) for r in rows if len(r) == 3 and begun <= float(r[0]) <= end) / 1048576
    stays = least + FREES - more * SLOT
    fits &= stays >= FLOOR
    print(f"{node}: lowest {least:.2f} GiB; with {more} more slots {stays:.2f} by calculation; room for {max(0, int((least + FREES - FLOOR) / SLOT))} slots")
sys.exit(not fits)
