#!/usr/bin/env python3
"""steps.py RUNS_DIR BOOT...: one request, prose and code: what a step of each arm checks, brings, costs and reads, and how often the last draft
checked was right. The first boot's arm is the reference: what an extra row brings a second, against the average rate. The timed groups
`straight-prose` and `straight-code`; the last draft from journal.json, which is not timed."""
import json, sys

EXPERT = 17.846272e6  # bytes of an expert on the drive; the few other reads count in
runs, boots = sys.argv[1], sys.argv[2:]
arms = {}
for b in boots:
    arms.setdefault(b.rsplit("-", 1)[0], []).append(b)


def numbers(names, kind):
    t = dict(steps=0, tokens=0, checked=0, right=0, seconds=0, bytes=0, last=0, lastright=0)
    for b in names:
        for g in json.load(open(f"{runs}/{b}/client.json"))["groups"]:
            if g["name"] != f"straight-{kind}":
                continue
            count = lambda what: sum(v for k, v in g["counters"].items() if f"num_{what}_total" in k)
            r = g["requests"][0]
            t["tokens"] += r["out"] - 1; t["checked"] += count("draft_tokens"); t["right"] += count("accepted_tokens")
            t["steps"] += r["out"] - 1 - count("accepted_tokens"); t["seconds"] += r["last"] - r["first"]; t["bytes"] += 1e9 * g["gb_decode"]
        try:
            for g in json.load(open(f"{runs}/{b}/journal.json")):
                if g["kind"] == kind:
                    checked = [s for s in g["steps"] if s[0]]
                    t["last"] += len(checked); t["lastright"] += sum(k == a for k, a in checked)
        except FileNotFoundError:
            pass
    return t


print(f"{'':16s}{'steps':>7s}{'rows':>7s}{'tokens':>8s}{'ms':>8s}{'missing':>9s}{'a row':>7s}{'tok/s':>8s}{'last right':>12s}{'of':>6s}   (a step)")
for kind in ("prose", "code"):
    whole = {}
    for a, names in arms.items():
        for who, t in [(b, numbers([b], kind)) for b in names] + [(a, numbers(names, kind))]:
            n = t["steps"]; rows, miss = 1 + t["checked"] / n, t["bytes"] / EXPERT / n
            whole[who] = (rows, t["tokens"] / n, 1e3 * t["seconds"] / n, miss)
            print(f"{kind} {who:10s}{n:7.0f}{rows:7.2f}{t['tokens'] / n:8.3f}{1e3 * t['seconds'] / n:8.1f}{miss:9.1f}{miss / rows:7.1f}{t['tokens'] / t['seconds']:8.2f}"
                  f"{t['lastright'] / max(1, t['last']):12.2f}{t['last']:6d}")
    first, *others = arms
    # the same answers whole, a boot: what the added drafts read more, and how many steps they save
    whole_answers = {}
    for a, names in arms.items():
        t = numbers(names, kind)
        whole_answers[a] = [x / len(names) for x in (t["checked"], t["bytes"] / EXPERT, t["steps"], t["seconds"])]
    for a in others:
        rows, tokens, ms, miss = (x - y for x, y in zip(whole[a], whole[first]))
        if rows and ms:
            print(f"{kind}: {a} against {first}: {rows:+.2f} rows, {tokens:+.3f} tokens, {ms:+.1f} ms, {miss:+.1f} missing a step: {1e3 * tokens / ms:.1f} tokens for each second added, "
                  f"{1e3 * whole[first][1] / whole[first][2]:.1f} on average")
        drafts, experts, steps, seconds = (x - y for x, y in zip(whole_answers[a], whole_answers[first]))
        if drafts:
            print(f"{kind}: over the whole answers {drafts:+.0f} drafts checked, {experts:+.0f} experts read, {steps:+.0f} steps, {seconds:+.1f} s: for each added draft "
                  f"{experts / drafts:.1f} experts and {-steps / drafts:.2f} steps saved")
