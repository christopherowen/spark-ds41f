"""Refresh the lab window's heartbeat, as scripts/lab.py's runner does; exit 3 if the hold is not this window's."""
import datetime
import fcntl
import json
import os
import pathlib
import sys

home = pathlib.Path.home()
hold_path, lock_path = home / "spark-hold.json", home / "spark-hold.lock"
with lock_path.open("a+", encoding="utf-8") as handle:
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    try:
        hold = json.loads(hold_path.read_text())
        if (not str(hold.get("holder", "")).startswith("spark-lab")
                or hold.get("window") != os.environ["WINDOW"] or hold.get("closing")):
            sys.exit(3)
        hold["heartbeat"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        hold["current"] = "nan-origin: 1209 poison hunt (driven by hand)"
        tmp = hold_path.with_name(hold_path.name + ".beat.tmp")
        tmp.write_text(json.dumps(hold, indent=2) + "\n")
        os.replace(tmp, hold_path)
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
