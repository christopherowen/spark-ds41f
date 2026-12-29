#!/usr/bin/env python3
"""ownhold.py HOLDER END(hh:mm UTC) WHY: take this node with ~/spark-hold.json, only if no hold is there and no container runs; refresh it every 60 s; remove it at END, or as soon as ~/own-hold-end exists.
Never touches a hold that names somebody else. Starts and stops nothing else."""
import json, os, socket, subprocess, sys, time
from datetime import datetime, timezone
holder, end, why = sys.argv[1], sys.argv[2], sys.argv[3]
path, stop = os.path.expanduser("~/spark-hold.json"), os.path.expanduser("~/own-hold-end")
now = lambda: datetime.now(timezone.utc)
stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
h, m = map(int, end.split(":")); until = now().replace(hour=h, minute=m, second=0, microsecond=0)
assert until > now(), "END has passed"
if subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, check=True).stdout.strip():
    sys.exit("a container runs, no hold taken")
data = {"holder": holder, "since": stamp(now()), "expected_end": stamp(until), "heartbeat": stamp(now()), "nodes": [socket.gethostname()], "why": why,
        "rule": "one engine or test run on this node: no other work here", "at_the_end": "this file goes away by itself; start nothing: the owner does not want release 1221 running again (2026-12-28)"}
try:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)   # fails if a hold is there
except FileExistsError:
    sys.exit("held by " + str(json.load(open(path)).get("holder")))
with os.fdopen(fd, "w") as f:
    json.dump(data, f, indent=2)
if os.path.exists(stop):
    os.unlink(stop)
print(stamp(now()), "held until", stamp(until), flush=True)
mine = lambda: os.path.exists(path) and json.load(open(path)).get("holder") == holder and json.load(open(path)).get("since") == data["since"]
while now() < until and not os.path.exists(stop):
    if not mine():
        sys.exit(stamp(now()) + " the hold is not ours any more, left as it is")
    data["heartbeat"] = stamp(now()); tmp = path + ".own"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    for _ in range(30):
        if os.path.exists(stop) or now() >= until:
            break
        time.sleep(2)
if mine():
    os.unlink(path)
print(stamp(now()), "hold removed", flush=True)
