"""usage: compare_boots.py BOOTS_DIR BASE OTHER   Boots of two profiles (folders N-PROFILE with client.json): decode, first token, answers."""
import glob, json, statistics, sys

root, base, other = sys.argv[1:4]
boots = {arm: [json.load(open(p))["groups"] for p in sorted(glob.glob(f"{root}/[0-9]*-{arm}/client.json"))] for arm in (base, other)}
print({arm: len(b) for arm, b in boots.items()})
fields = [k for k, v in boots[base][0][0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
names = [g["name"] for g in boots[base][0]]
for name in dict.fromkeys(names):
    for field in fields:
        values = {arm: [statistics.mean(g[field] for g in groups if g["name"] == name and g.get(field) is not None) for groups in boots[arm]] for arm in boots}
        a, b = (statistics.mean(values[arm]) for arm in (base, other))
        if a:
            print(f"{name:24s} {field:16s} {base} {' '.join(f'{v:9.3f}' for v in values[base])}   {other} {' '.join(f'{v:9.3f}' for v in values[other])}   {100 * (b / a - 1):+.2f}%")
answers = {arm: [[r["sha"] for g in groups for r in g["requests"]] for groups in boots[arm]] for arm in boots}
want = answers[base][0]
for arm in boots:
    for i, got in enumerate(answers[arm]):
        print(arm, i + 1, f"{sum(x == y for x, y in zip(want, got))} of {len(want)} answers as in the first {base} boot")
