"""ab.py's runs, arm against arm 0 on the same prompt and round: usage ab_report.py OUT.json..."""
import json, statistics as st, sys
from collections import defaultdict


def spread(xs):
    if len(xs) < 2:
        return f"{xs[0]:+.3f}" if xs else "-"
    half = 1.96 * st.stdev(xs) / len(xs) ** 0.5
    return f"{st.mean(xs):+.3f} ± {half:.3f} (median {st.median(xs):+.3f}, lower in {sum(x < 0 for x in xs)}/{len(xs)})"


def said(calls):
    """A tool call's text, however the stream cut it into pieces."""
    out, at, decode = "", 0, json.JSONDecoder().raw_decode
    while at < len(calls):
        piece, at = decode(calls, at)
        out += "".join((f or {}).get("name", "") + (f or {}).get("arguments", "") for f in piece)
    return out


runs, shas, base = [], defaultdict(set), {}
for boot, path in enumerate(sys.argv[1:]):
    seen = defaultdict(int)
    for row in json.load(open(path)):
        assert not any("error" in q for q in row["requests"]), row
        if row["measured"]:
            nth = seen[row["name"], row["key"], row["arm"]]
            seen[row["name"], row["key"], row["arm"]] += 1
            runs.append((boot, nth, row))
            shas[row["name"], row["key"]].add(tuple((q["out"], q["text"], said(q["calls"])) for q in row["requests"]))
            if row["arm"] == 0:
                base[boot, nth, row["name"], row["key"]] = row
print("prompts:", len(shas), "| with one and the same answer in every run:", sum(len(v) == 1 for v in shas.values()))
for key, v in shas.items():
    if len(v) > 1:
        print("  differs:", key, v)

end = lambda r, i=0: r["requests"][i]["ended"] - r["requests"][i]["sent"]
first = lambda r, i=0: r["requests"][i]["first"] - r["requests"][i]["sent"]
names = list(dict.fromkeys(r["name"] for _, _, r in runs))
for name in names + ["one stream"]:
    here = [(b, n, r) for b, n, r in runs if (r["name"] == name if name != "one stream" else not r["name"].startswith("c4"))]
    zero = [r for _, _, r in here if r["arm"] == 0]
    print(f"\n{name}: {len(zero)} runs an arm; arm 0 ends after {st.mean(end(r) for r in zero):.3f} s, reads {st.mean(r['disk_gb'] for r in zero):.2f} GB")
    for arm in (1, 2, 3):
        pairs = [(r, base[b, n, r["name"], r["key"]]) for b, n, r in here if r["arm"] == arm and (b, n, r["name"], r["key"]) in base]
        if not pairs:
            continue
        if name.startswith("c4"):
            print(f"  arm {arm}: all four ended, s   ", spread([p["wall"] - q["wall"] for p, q in pairs]))
        else:
            print(f"  arm {arm}: first answer ended, s", spread([end(p) - end(q) for p, q in pairs]))
        if name.startswith("turns"):
            print(f"  arm {arm}: next turn's first, s ", spread([first(p, 1) - first(q, 1) for p, q in pairs]))
            print(f"  arm {arm}: next turn ended, s   ", spread([end(p, 1) - end(q, 1) for p, q in pairs]))
            print(f"  arm {arm}: cached tokens differ in", sum(p["requests"][1]["cached"] != q["requests"][1]["cached"] for p, q in pairs), "of", len(pairs))
        print(f"  arm {arm}: read from the SSD, GB", spread([p["disk_gb"] - q["disk_gb"] for p, q in pairs]))
