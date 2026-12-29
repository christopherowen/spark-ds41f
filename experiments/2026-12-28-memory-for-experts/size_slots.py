"""usage: size_slots.py OUTDIR   After base-1 (base-64k) and sizing (change-64k): writes slots-64k.local.json with as many slots
as leave no less memory available than base-1 had, on short and on long prompts, and enough for the start."""
import calendar, json, sys, time
from pathlib import Path

SLOT, SPARE, START = 0.0169, 0.1, 3.3  # GiB: a slot, the spread between boots, the least while starting (the guard stops at 3)
out, here = Path(sys.argv[1]), Path(__file__).parent
low = {arm: {name: min(g["available_gib"] for g in json.loads((out / arm / "client.json").read_text())["groups"] if g["name"] == name)
             for name in ("mid", "longer")} for arm in ("base-1", "sizing")}
# From the engine's first line of output: before that the launcher takes nearly all free memory for a moment to join small free
# pieces, which leaves about 4.5 GiB however many slots follow, and no memory guard runs yet.
seconds = lambda stamp: calendar.timegm(time.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S"))
begun = seconds((out / "sizing/engine.log").open().readline())
ready = seconds(json.loads((out / "sizing/client.json").read_text())["started"])
start = round(min(int(kib) for at, kib in map(str.split, (out / "sizing/available.txt").open()) if begun <= int(at) <= ready) / 2**20, 2)
freed = min(low["sizing"][name] - low["base-1"][name] for name in ("mid", "longer")) - SPARE
more = int(min(freed, start - START) / SLOT)
print(f"lowest GiB {low}, {start} while starting: {more} more slots")
if more <= 0:
    sys.exit("no room for more slots")
profile = json.loads((here / "change-64k.json").read_text())
profile["notes"] = f"change-64k with {more} more slots, made by size_slots.py."
profile["set"]["expert_offload"] = {"global_slots": 5640 + more, "prefill_memory_slots": 526 + min(37, more)}
(here / "slots-64k.local.json").write_text(json.dumps(profile, indent=2) + "\n")
