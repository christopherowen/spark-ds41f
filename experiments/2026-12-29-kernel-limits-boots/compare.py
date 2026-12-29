"""usage: compare.py WITH.json WITHOUT.json   Two boots of client.py, or of memory-for-experts' client, with the same prompts, request by request.
The prompts repeat within a boot. `spread` is how far a prompt's repeats lie apart in one boot, in per cent of their mean (mean over both boots). `gain` is the
mean over the requests of how much faster `with` is, with its standard error. A gain counts only if it is larger than the spread and twice its error."""
import json, sys
from collections import defaultdict
from statistics import mean, stdev

boots = [json.load(open(p))["groups"] for p in sys.argv[1:3]]
groups = [[g for g in b if g["name"] != "warm"] for b in boots]
assert [g["name"] for g in groups[0]][:len(groups[1])] == [g["name"] for g in groups[1]][:len(groups[0])], "the boots ran other groups"
rows, repeats, same, other = defaultdict(list), defaultdict(lambda: defaultdict(list)), 0, []
for i, (a, b) in enumerate(zip(*groups)):
    for k, (x, y) in enumerate(zip(a["requests"], b["requests"])):
        if x.get("error") or y.get("error"):
            other.append(f"{a['name']} #{i}.{k}: ERROR {x.get('error') or y.get('error')}"); continue
        if (x["sha"], x["out"], x["prompt"]) == (y["sha"], y["out"], y["prompt"]):
            same += 1
        else:
            p, q = x.get("text", ""), y.get("text", "")  # the older client keeps only the hashes
            at = next((n for n, (u, v) in enumerate(zip(p, q)) if u != v), min(len(p), len(q)))
            other.append(f"{a['name']} #{i}.{k}: other text from character {at} of {len(q)}, prompt {x['prompt']} and {y['prompt']}, cached {x.get('cached')} and {y.get('cached')}")
    first = [max(r["first"] for r in g["requests"]) - min(r["t0"] for r in g["requests"]) for g in (a, b)]
    size = a["requests"][0]["prompt"]
    label = f"{round(size, -2 if size > 300 else -1)} tokens" if a["name"].startswith("long") else a["name"].replace("eight", "one")
    if a["name"].startswith("chat"):
        label = f"turn {a['name'][-1]}, {size - (a['requests'][0]['cached'] or 0)} new tokens" if a["name"][-1] != "1" else "first turns"
    key = json.dumps(sorted(r["sha"] for r in b["requests"])) + str(size)
    for what, values in (("first token, ms", [1000 * v for v in first]), ("decode, tok/s", [g["tps"] for g in (a, b)])):
        if what.startswith("decode") and a["name"].startswith(("long", "chat")):
            continue
        rows[what, label].append(values)
        for n, v in enumerate(values):
            repeats[what, label][key, n].append(v)
print(f"answers: {same} the same, {len(other)} not"); print(*other, sep="\n")
print(f"{'':16}{'':34}{'n':>3} {'with':>9} {'without':>9} {'gain %':>7} {'+-':>5} {'spread %':>8}")
for (what, label), pairs in rows.items():
    gains = [100 * (y / x - 1 if what.startswith("first") else x / y - 1) for x, y in pairs]
    apart = [100 * (max(v) - min(v)) / mean(v) for v in repeats[what, label].values() if len(v) > 1]
    error = stdev(gains) / len(gains) ** .5 if len(gains) > 1 else float("nan")
    print(f"{what:16}{label:34}{len(pairs):3} {mean(x for x, _ in pairs):9.1f} {mean(y for _, y in pairs):9.1f} {mean(gains):+7.1f} {error:5.1f} {mean(apart) if apart else float('nan'):8.1f}")
