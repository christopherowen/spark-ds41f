"""summary.py FOLDER...: one line for each kernel, setting and cache state from the pairs-*.json of the folders.

`faster %` is plain over changed: above zero, the build without the constant marking is the faster one. The spread is that of the ten blocks.
"""
import collections, glob, json, os, statistics, sys

for folder in sys.argv[1:]:
    print(f"== {folder}")
    newest = max(glob.glob(f"{folder}/pairs-*.json"), key=os.path.getsize)
    data = json.load(open(newest))
    settings = collections.defaultdict(collections.Counter)
    for config in data["configs"].values():
        for name, result in config["settings"].items():
            settings[config["name"], name]["same machine code" if result == "same machine code" else "changed" if "instructions" in result else result] += 1
    rows, bytes_ = collections.defaultdict(list), collections.defaultdict(lambda: [0, 0])
    for case in data["cases"]:
        name = case["case"][0]
        for setting, differs in case["differs"].items():
            bytes_[name, setting][0] += case["compared"]
            bytes_[name, setting][1] += case["columns"][setting] if "columns" in case else differs
        if case.get("note") or case.get("not_repeated"):
            print("  note", name, case["case"][2], case.get("note"), "outputs not repeated:", case.get("not_repeated"), "columns:", case.get("columns"))
        for setting, times in case["time"].items():
            for state, t in times.items():
                rows[name, setting, state].append((t["faster_pct"], t["spread_pct"], t["plain_us"], t["with_us"], case["case"][2]))
    for key, found in sorted(settings.items()):
        print("  code", *key, dict(found), "launches compared, different:", bytes_[key])
    for (name, setting, state), times in sorted(rows.items()):
        slower = [t for t in times if t[1][1] < 0]
        faster = [t for t in times if t[1][0] > 0]
        print(f"  time {name} | {setting} | {state} | {len(times)} cases, {min(t[2] for t in times):.1f} to {max(t[2] for t in times):.1f} us |"
              f" median {statistics.median(t[0] for t in times):+.2f}%, {min(t[0] for t in times):+.2f} to {max(t[0] for t in times):+.2f} |"
              f" slower {len(slower)}, faster {len(faster)}")
        for pct, spread, before, after, shape in slower:
            print(f"      SLOWER {pct:+.2f}% {spread} {before} -> {after} us {json.dumps(shape)[:150]}")
