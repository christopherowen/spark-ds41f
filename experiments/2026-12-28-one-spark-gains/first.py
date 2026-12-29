"""usage: first.py BOOTDIR   The speed of each request of the first group after a start, and the most page faults of the node within
half a second from that group's start to its end (available.txt: time, MemAvailable, page faults since the node's start)."""
import calendar, json, sys, time

client = json.load(open(f"{sys.argv[1]}/client.json"))
warm = [g for g in client["groups"] if g["name"] == "warm"]
print("first requests, tok/s:", [round((r["out"] - 1) / (r["last"] - r["first"]), 2) for g in warm for r in g["requests"]], end="; ")
began = calendar.timegm(time.strptime(client["started"], "%Y-%m-%dT%H:%M:%SZ"))
length = max(r["last"] for g in warm for r in g["requests"]) - min(r["t0"] for g in warm for r in g["requests"])
rows = [line.split() for line in open(f"{sys.argv[1]}/available.txt")]
rows = [(int(r[0]), int(r[2])) for r in rows if len(r) == 3 and began - 2 <= int(r[0]) <= began + length + 5]
steps = [b[1] - a[1] for a, b in zip(rows, rows[1:])]
print(f"page faults: {sum(steps)} in all, at most {max(steps, default=0)} in half a second")
