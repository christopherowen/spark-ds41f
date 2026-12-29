#!/usr/bin/env python3
"""hold.py take END|beat|check|release, on each of dgx1 and dgx2: this window's ~/spark-hold.json.

take: only if there is no hold and no request file of somebody else, whatever nodes it names.   beat: a new heartbeat.
check: exit status 1 if the hold is not ours, 2 if somebody else asks for dgx1 or dgx2.   release: removes the hold if it is ours."""
import json, os, socket, sys, time

HOLDER = "two-spark-slots-and-pairs"
HOLD, REQUEST = os.path.expanduser("~/spark-hold.json"), os.path.expanduser("~/spark-request.json")
node, now, what = socket.gethostname(), time.strftime("%FT%TZ", time.gmtime()), sys.argv[1]


def read(path):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return None


hold, request = read(HOLD), read(REQUEST)
others = bool(request) and request.get("who") != HOLDER
wanted = others and bool({"dgx1", "dgx2"} & set(request.get("nodes") or ["dgx1"]))
if what == "take":
    if hold or others:
        sys.exit(f"{node}: held by {hold['holder']}" if hold else f"{node}: {request.get('who')} asks for {request.get('nodes')}")
    with open(HOLD, "x") as f:
        json.dump(dict(holder=HOLDER, nodes=["dgx1", "dgx2"], since=now, expected_end=sys.argv[2], heartbeat=now,
                       rule="timed boots of two Sparks: no other GPU, container, copy or test on dgx1 and dgx2", at_the_end="remove this file and start nothing"), f, indent=2)
    print(f"{node}: taken at {now}")
    sys.exit()
if not hold or hold.get("holder") != HOLDER:
    sys.exit(f"{node}: the hold is not ours: {hold and hold.get('holder')}")
if what == "beat":
    with open(HOLD + ".new", "w") as f:
        json.dump(dict(hold, heartbeat=now), f, indent=2)
    os.replace(HOLD + ".new", HOLD)
elif what == "release":
    os.remove(HOLD)
    print(f"{node}: released at {now}")
elif what == "check":
    if wanted:
        print(f"{node}: {request.get('who')} asks for it")
        sys.exit(2)
else:
    sys.exit(__doc__)
