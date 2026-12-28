"""usage: compare.py RUNS_DIR NAME...    Tokens per second, first-token times and answers of several boots, the first as reference."""
import json, re, sys
from collections import defaultdict
from pathlib import Path

root, names = Path(sys.argv[1]), sys.argv[2:]
runs = {n: [g for g in json.load(open(root / n / "client.json"))["groups"] if g["name"] != "warm"] for n in names}


def rate(groups):
    """Tokens after the first of every request over the time they took; four at once count as one stretch."""
    out = sum(sum(r["out"] - 1 for r in g["requests"]) for g in groups)
    return out / sum(max(r["last"] for r in g["requests"]) - min(r["first"] for r in g["requests"]) for g in groups)


rows = defaultdict(dict)
for n, groups in runs.items():
    pick = lambda *names: [g for g in groups if g["name"] in names]
    for label, chosen in (("one request, prose and code", pick("straight-prose", "straight-code")), ("  prose", pick("straight-prose")), ("  code", pick("straight-code")),
                          ("four requests", pick("four-prose", "four-code"))):
        if chosen:
            rows[label + ", tok/s"][n] = rate(chosen)
            if label[0] != " ":
                rows[label + ", GB read a 1,000 tokens"][n] = 1000 * sum(g["gb_decode"] for g in chosen) / sum(r["out"] for g in chosen for r in g["requests"])
                rows[label + ", steps"][n] = sum(v for g in chosen for k, v in g["counters"].items() if re.search("spec_decode_num_drafts_total", k))
    for label, name in (("first token, 400 to 3,500 tokens, s", "mid"), ("first token, 30,000 tokens, s", "long"), ("first token, short prompts, s", "straight-prose")):
        chosen = pick(name)
        if chosen:
            rows[label][n] = sum(g["ttft"] for g in chosen) / len(chosen)
    rows["lowest free memory, GiB"][n] = min(g["available_gib"] for g in groups)
    mine, ref = ([r["sha"] for g in runs[k] for r in g["requests"]] for k in (n, names[0]))
    rows["answers as in " + names[0]][n] = sum(a == b for a, b in zip(mine, ref)) / 1
width = max(map(len, rows))
print(" " * width, *(f"{n:>12}" for n in names))
for label, values in rows.items():
    ref = values.get(names[0])
    print(f"{label:{width}}", *(f"{values[n]:12.3f}" if n in values else " " * 12 for n in names), "|", *(f"{100 * (values[n] / ref - 1):+6.2f}%" for n in names[1:] if ref and n in values))
print("requests in each:", {n: sum(len(g["requests"]) for g in runs[n]) for n in names})
