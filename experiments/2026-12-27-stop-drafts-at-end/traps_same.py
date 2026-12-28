"""traps.py runs of two builds against each other: usage traps_same.py OLD.json OLD_ARM NEW.json NEW_ARM"""
import json, sys


def answers(path, arm):
    out = {}
    for row in json.load(open(path)):
        if row["arm"] == int(arm):
            out.setdefault(row["case"], row["answers"])
    return out


old, new = answers(*sys.argv[1:3]), answers(*sys.argv[3:5])
assert old.keys() == new.keys(), old.keys() ^ new.keys()
what = lambda q: tuple(q[x] for x in ("out", "reason", "stop", "sha"))
for name, chosen in (("cases", [c for c in old if not c.startswith("turn")]), ("turns", [c for c in old if c.startswith("turn")])):
    first = sum(what(old[c][0]) == what(new[c][0]) if name == "turns" else [*map(what, old[c])] == [*map(what, new[c])] for c in chosen)
    print(f"{name}: {len(chosen)}, the same answer in {first}")
    if name == "turns":
        moved = [c for c in chosen if old[c][1]["cached"] != new[c][1]["cached"]]
        differ = [c for c in chosen if what(old[c][1]) != what(new[c][1])]
        print("  next turn: cached tokens differ in", len(moved), "|", ", ".join(f"{new[c][1]['cached'] - old[c][1]['cached']:+d}" for c in moved))
        print("  next turn: answers differ in", differ, "| of them with the same cached tokens:", [c for c in differ if c not in moved])
