"""The arms inside one boot: 0 as it was, 1 drafts cut at the end token, 2 also the whole step after the
end, 3 that step but for the end token's own row, whose experts the next turn's prompt reads again.

usage: ab.py URL OUT.json [ROUNDS]         (on the serving node)
       ab.py URL OUT.json 0 ARM ARM ...

The first form runs each prompt under every arm in turn (the short groups once unmeasured before
that); the arms' order reverses every round and shifts from prompt to prompt. What a prompt needs
from the SSD is then mostly there already. The second runs the whole list of prompts under one arm,
then under the next, so that each prompt comes back only after all the others, as a new one would.
The request names its arm (vllm_xargs), which the temporary switch reads.
"""
import json, sys, time
from functools import partial

import answers as a

ARMS = (0, 1, 2)
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
rows = []


def one(name, key, arm, position, round_, run, measured=True):
    time.sleep(0.4)
    d0, c0, t0 = a.disk(), a.counters(), time.perf_counter()
    try:
        out = run(partial(a.ask, vllm_xargs={"cut_stops": arm}))
    except Exception as x:
        out = [dict(error=repr(x)[:300])]
    wall = time.perf_counter() - t0
    time.sleep(0.4)  # the step after the end is part of the arm
    c1 = a.counters()
    rows.append(dict(name=name, key=key, arm=arm, position=position, round=round_, measured=measured, wall=wall,
                     disk_gb=(a.disk() - d0) / 1e9, requests=out,
                     counters={k: v - c0.get(k, 0) for k, v in c1.items() if v != c0.get(k, 0)}))
    json.dump(rows, open(a.OUT, "w"))
    print(time.strftime("%T"), name, key, "arm", arm, "" if measured else "(unmeasured)", "wall %.3f" % wall, "GB %.2f" % rows[-1]["disk_gb"],
          [(round(o["first"] - o["sent"], 3), round(o["ended"] - o["sent"], 3), o["out"], o["cached"], o["sha"], o["reason"])
           if "error" not in o else o["error"] for o in out], flush=True)


def turns(pair, ask, pause=0):
    key = a.salt()
    first = ask(a.user(pair[0]), key)
    time.sleep(pause)
    follow = a.user(pair[0]) + [dict(role="assistant", content=first["text"])] + a.user(pair[1])
    return [first, ask(follow, key)]


work = [("short", p, lambda ask, p=p: [ask(a.user(p), a.salt())]) for p in a.SHORT]
work += [("medium", p, lambda ask, p=p: [ask(a.user(p), a.salt())]) for p in a.MEDIUM]
work += [("tools", p, lambda ask, p=p: [ask(a.user(p), a.salt(), tools=a.TOOLS)]) for p in a.CALLS]
work += [("think", p, lambda ask, p=p: [ask(a.user(p), a.salt(), think=True)]) for p in a.THINK]
work += [("turns", p[0], lambda ask, p=p: turns(p, ask)) for p in a.TURNS]
# The next turn a second later: the step after the end is over, what is left is the cache it finds.
work += [("turns-later", p[0], lambda ask, p=p: turns(p, ask, 1)) for p in a.TURNS]
for name, prompts in (("c4-short", a.SHORT[:4]), ("c4-medium", a.MEDIUM[:4])):
    work.append((name, name, lambda ask, prompts=prompts: a.together([lambda p=p: ask(a.user(p), a.salt()) for p in prompts])))
long_work = [("long", p, lambda ask, p=p: [ask(a.user(p), a.salt())]) for p in a.LONG]

one("warm", "warm", 0, 0, -1, work[12][2], False)
for place, arm in enumerate(int(x) for x in sys.argv[4:]):
    for name, key, run in work:
        one(name, key[:40], arm, place, place, run)
for r in range(ROUNDS):
    for i, (name, key, run) in enumerate(work + (long_work if r == 0 else [])):
        order = ARMS[i % 3:] + ARMS[:i % 3]
        order = order[::-1] if r % 2 else order
        if name in ("short", "tools", "turns", "turns-later"):
            one(name, key[:40], order[0], -1, r, run, False)
        for k, arm in enumerate(order):
            one(name, key[:40], arm, k, r, run)
print("done", time.strftime("%T"))
