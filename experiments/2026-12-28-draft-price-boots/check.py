#!/usr/bin/env python3
"""check.py RUNS_DIR BOOT...: the rules that README.md set before the boots. A boot's arm is its name up to the last dash."""
import json, sys

runs, boots = sys.argv[1], sys.argv[2:]
data = {b: json.load(open(f"{runs}/{b}/client.json"))["groups"] for b in boots}
arm = {a: [b for b in boots if b.rsplit("-", 1)[0] == a] for a in ("without", "with")}
if not arm["with"]:  # four boots: both changes together against the stack
    arm["with"] = [b for b in boots if b.startswith("held-")]
    print("no boots of `with`: rules 1 to 5 read `held` in its place")
count = lambda g, kind: sum(v for k, v in g["counters"].items() if f"num_{kind}_total" in k)
one = [i for i, g in enumerate(data[boots[0]]) if len(g["requests"]) == 1]
named = lambda b, *names: [g for g in data[b] if g["name"] in names]
speed = lambda gs: (sum(r["out"] - 1 for g in gs for r in g["requests"])
                    / sum(max(r["last"] for r in g["requests"]) - min(r["first"] for r in g["requests"]) for g in gs))
first = lambda gs: sum(r["first"] - r["t0"] for g in gs for r in g["requests"]) / sum(len(g["requests"]) for g in gs)
say = lambda ok, text: print("PASS" if ok else "FAIL", text)

for a in arm:  # 1: one request's drafts do not depend on the clock
    drafts = [[count(data[b][i], "draft_tokens") for i in one] for b in arm[a]]
    differ = [i for i, d in enumerate(zip(*drafts)) if len(set(d)) > 1]
    text = f"1. {a}: drafts of {len(one)} single requests, differing between its boots: {len(differ)} {[tuple(int(d[i]) for d in drafts) for i in differ]}"
    say(not differ, text) if a == "with" else print("    ", text)
for title, names in (("prose", ["straight-prose"]), ("code", ["straight-code"]), ("both", ["straight-prose", "straight-code"])):  # 2
    w, o = ([speed(named(b, *names)) for b in arm[a]] for a in ("with", "without"))
    say(min(w) >= max(o), f"2. one request, {title}: with {', '.join(f'{x:.2f}' for x in w)} against the faster without {max(o):.2f} tok/s")
for name in ("four-prose", "four-code"):
    w, o = ([speed(named(b, name)) for b in arm[a]] for a in ("with", "without"))
    say(sum(w) / len(w) >= min(o), f"2. {name}: with {', '.join(f'{x:.2f}' for x in w)} against without {', '.join(f'{x:.2f}' for x in o)} tok/s")
for name in ("copy-four", "copy-two", "copy-one"):  # 3
    w, o = ([speed(named(b, name)) for b in arm[a]] for a in ("with", "without"))
    d = [sum(count(g, "draft_tokens") for g in named(b, name)) / max(1, sum(count(g, "drafts") for g in named(b, name))) for a in ("with", "without") for b in arm[a]]
    say(min(w) >= max(o) and (name != "copy-four" or min(d[: len(w)]) >= 13),
        f"3. {name}: with {', '.join(f'{x:.2f}' for x in w)} against without {', '.join(f'{x:.2f}' for x in o)} tok/s; drafts a request and step {', '.join(f'{x:.1f}' for x in d)}")
for title, names in (("one", ["straight-prose", "straight-code"]), ("four", ["four-prose", "four-code"]), ("four copies", ["copy-four"])):  # 4
    w, o = ([first(named(b, *names)) for b in arm[a]] for a in ("with", "without"))
    say(sum(w) / len(w) <= max(o) + 0.02, f"4. first token, {title}: with {', '.join(f'{x:.3f}' for x in w)}, without {', '.join(f'{x:.3f}' for x in o)} s")
sha = {b: [r["sha"] for g in data[b] for r in g["requests"]] for b in boots}  # 5
for b in boots[1:]:
    same = sum(x == y for x, y in zip(sha[boots[0]], sha[b]))
    say(same == len(sha[b]), f"5. {b}: {same} of {len(sha[b])} answers as in {boots[0]}")

# The arm `held`: the experts of the step before stay. Against `with`, which has the same price.
arm = {a: [b for b in boots if b.rsplit("-", 1)[0] == a] for a in ("with", "held")}
if all(arm.values()):
    pair = lambda f, *names: ([f(named(b, *names)) for b in arm["held"]], [f(named(b, *names)) for b in arm["with"]])
    text = lambda v, form=".2f": ", ".join(f"{x:{form}}" for x in v)
    for name in ("copy-two", "copy-four", "mix-four", "eight"):  # 6
        h, w = pair(speed, name)
        say(min(h) > max(w), f"6. {name}: held {text(h)} against with {text(w)} tok/s ({100 * (sum(h) * len(w) / sum(w) / len(h) - 1):+.1f}%)")
    for name in ("straight-prose", "straight-code", "four-prose", "four-code", "copy-one"):  # 7
        h, w = pair(speed, name)
        say(sum(h) / len(h) >= min(w), f"7. {name}: held {text(h)} against with {text(w)} tok/s")
    for title, names in (("one", ["straight-prose", "straight-code"]), ("four", ["four-prose", "four-code"]), ("copies", ["copy-one", "copy-two", "copy-four"]), ("eight", ["eight"])):  # 8
        h, w = pair(first, *names)
        say(sum(h) / len(h) <= max(w) + 0.02, f"8. first token, {title}: held {text(h, '.3f')} against with {text(w, '.3f')} s")
