"""Compare the per-step input id checksums of every TP rank (idsum arm). idsumcmp.py FILE..."""
import json, sys
ranks = {}
for f in sys.argv[1:]:
    ranks[f] = [json.loads(l) for l in open(f)]
names = sorted(ranks)
n = min(len(v) for v in ranks.values())
print("lines per rank:", {k.split('/')[-1]: len(v) for k, v in ranks.items()})
bad = []
for i in range(n):
    rows = [tuple(ranks[k][i][1:5]) for k in names]
    if len(set(rows)) > 1:
        bad.append(i)
print(f"steps compared: {n}; steps whose verified ids or positions differ between ranks: {len(bad)}")
for i in bad[:10]:
    print("  ", i, [ranks[k][i] for k in names])
multi = sum(1 for i in range(n) if ranks[names[0]][i][2] > ranks[names[0]][i][1])
print(f"steps with draft rows (tokens > requests): {multi}")
