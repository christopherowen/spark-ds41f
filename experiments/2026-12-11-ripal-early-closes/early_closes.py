"""Tally RIPAL submissions that close early, per task, and match them against sink rejections.

usage: early_closes.py [--sink LOG ...] RESULT.json ...

An early close is a final submit_result whose text has fewer than 90% of the fixture's 256 words.
--sink names engine logs (rank 0) whose "Sink: request chatcmpl-..." lines say which requests had
a draft-zero row rejected and redrawn; the stream's usage.sink_rejection is read too.
"""
import argparse, collections, json, re

ap = argparse.ArgumentParser()
ap.add_argument("--sink", action="append", default=[])
ap.add_argument("results", nargs="+")
a = ap.parse_args()

sink_ids = set()
for p in a.sink:
    sink_ids |= set(re.findall(r"Sink: request (chatcmpl-[0-9a-f]+)", open(p, errors="replace").read()))

tasks = collections.Counter()
early = collections.defaultdict(list)
by_level = collections.Counter()
by_level_total = collections.Counter()
sinked = []  # (file, level, lane, task, words)
for path in a.results:
    d = json.load(open(path))
    for lvl, run in d["runs"].items():
        for li, lane in enumerate(run["lanes"]):
            evs = lane["telemetry"]["run"]
            sink_tasks = set()
            for e in evs:
                if e["type"] != "stream_chunk":
                    continue
                try:
                    c = json.loads(e["data"])
                except Exception:
                    continue
                u = (c.get("usage") or {}).get("sink_rejection") or {}
                if c.get("id") in sink_ids or any(u.values()):
                    sink_tasks.add(e.get("task"))
            for ts in [e for e in evs if e["type"] == "task_start"]:
                t = ts["task"]
                last = None
                for e in evs:
                    if e.get("task") == t and e["type"] == "messages":
                        for x in e["messages"]:
                            for tc in x.get("tool_calls") or []:
                                if tc["function"]["name"] == "submit_result":
                                    try:
                                        last = json.loads(tc["function"]["arguments"]).get("text", "")
                                    except Exception:
                                        last = ""
                n = len((last or "").split())
                key = (lvl, li + 1, t, ts["fixture"]["transformation"])
                tasks[key] += 1
                by_level_total[lvl] += 1
                if n < 0.9 * 256:
                    early[key].append(n)
                    by_level[lvl] += 1
                if t in sink_tasks:
                    sinked.append((path.split("/")[-1], lvl, li + 1, t, n))

n_early = sum(len(v) for v in early.values())
print(f"runs {len(a.results)}, tasks {sum(tasks.values())}, early closes {n_early}")
print("by level:", {k: f"{by_level[k]}/{by_level_total[k]}" for k in sorted(by_level_total)})
rule = collections.Counter()
rule_total = collections.Counter()
for k, v in tasks.items():
    rule_total[k[3]] += v
for k, v in early.items():
    rule[k[3]] += len(v)
print("by rule:", {k: f"{rule[k]}/{rule_total[k]}" for k in sorted(rule_total)})
for k in sorted(early, key=lambda k: -len(early[k])):
    print(k, f"{len(early[k])}/{tasks[k]}", "words at close:", sorted(early[k]))
print(f"tasks with a sink rejection: {len(sinked)}; of them early closes: "
      f"{sum(1 for s in sinked if s[4] < 0.9 * 256)}")
for s in sinked:
    print("  sink:", s)
