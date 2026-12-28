"""`fastest.py RESULT.jsonl...`: for each case, the arm that beats the engine's choice in every block, cold and (if timed) warm, by the most."""
import json, sys

for path in sys.argv[1:]:
    print(path)
    for line in open(path):
        row = json.loads(line)
        arms, control = row.pop("arms"), None
        control = arms.pop("control", {})
        states = [s for s in ("cold", "served", "warm") if any(s in a for a in arms.values())]
        wins = {n: a for n, a in arms.items() if a["same_bytes"] and all(a[s]["spread_pct"][0] > max(0, control[s]["spread_pct"][1]) for s in states if s in a)}
        wrong = [n for n, a in arms.items() if not a["same_bytes"]]
        label = " ".join(f"{k}={v}" for k, v in row.items() if k != "sources")
        if wins:
            best = max(wins, key=lambda n: min(wins[n][s]["faster_pct"] for s in states))
            text = f"{best}: " + ", ".join(f"{s} {wins[best][s]['base_us']:.0f} > {wins[best][s]['with_us']:.0f} us ({wins[best][s]['faster_pct']:+.1f}%)" for s in states)
        else:
            text = "the engine's choice"
        print(f"  {label:78s} {text}" + (f"  DIFFERENT BYTES: {wrong}" if wrong else ""))
