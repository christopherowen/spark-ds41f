"""What must not change: the same requests under the arms, answers compared token for token.

usage: traps.py URL OUT.json [ARM ARM ...]   (on the serving node; default 0 2 0 2)

ignore_eos, min_tokens, stop token ids and stop strings alone and beside each other in a batch,
sampled answers with a seed, and next turns whose first answer ends at every place around a block's
edge, against the same turn with nothing cached.
"""
import json, sys, time
from functools import partial

import answers as a

ARMS = [int(x) for x in sys.argv[3:]] or [0, 2, 0, 2]
STORY = "Write two sentences about a river."
OK = "Reply with the word ok."
cases = {
    "plain": (STORY, {}),
    "ignore_eos": (OK, dict(ignore_eos=True, limit=120)),
    "ignore_eos and a stop id": (OK, dict(ignore_eos=True, limit=120, stop_token_ids=[1])),
    "min_tokens": (OK, dict(min_tokens=60, limit=120)),
    "stop ids": (STORY, dict(stop_token_ids=[16, 14, 11])),
    "twelve stop ids": (STORY, dict(stop_token_ids=[100000 + i for i in range(11)] + [16])),
    "stop string": (STORY, dict(stop=["river"])),
    "stop string and ignore_eos": (OK, dict(stop=["zebra"], ignore_eos=True, limit=60)),
    "sampled": (STORY, dict(temperature=0.8, seed=11)),
    "sampled again": ("Write a haiku about rain.", dict(temperature=1.0, top_p=0.95, seed=5)),
}
seen, log = {}, []


def note(case, arm, got):
    kept = [dict(out=o["out"], reason=o["reason"], stop=o["stop"], cached=o["cached"], sha=o["sha"], text=o["text"][-60:]) for o in got]
    log.append(dict(case=case, arm=arm, answers=kept))
    key = json.dumps([[k[x] for x in ("out", "reason", "stop", "cached", "sha")] for k in kept])
    seen.setdefault(case, {}).setdefault(key, []).append(arm)
    json.dump(log, open(a.OUT, "w"))


def ask(prompt, salt, arm, **options):
    messages = a.user(prompt) if isinstance(prompt, str) else prompt
    return a.ask(messages, salt, vllm_xargs={"cut_stops": arm}, **options)


for arm in ARMS:
    for case, (prompt, options) in cases.items():
        note(case, arm, [ask(prompt, a.salt(), arm, **options)])
    batch = [cases[c] for c in ("ignore_eos", "plain", "min_tokens", "stop ids")]
    note("a batch of them", arm, a.together([partial(ask, p, a.salt(), arm, **o) for p, o in batch]))

fill = lambda n: "Remember these words:" + " apple" * n + "\n\nReply with the word ok."
probe = ask(fill(100), a.salt(), 0)
fixed = probe["prompt"] - 100 + probe["out"]
print("one word is one token:", ask(fill(110), a.salt(), 0)["prompt"] - probe["prompt"] == 10, "| an answer of", probe["out"])
for edge in (256, 512):
    for off in range(-4, 5):
        n = edge + off - fixed
        for arm in ARMS:
            salt = a.salt()
            one = ask(fill(n), salt, arm)
            follow = a.user(fill(n)) + [dict(role="assistant", content=one["text"])] + a.user("How many different words were there to remember?")
            note(f"turn at {edge}{off:+d}", arm, [one, ask(follow, salt, arm)])
        cold = ask(follow, a.salt(), 0)
        same = {q["sha"] for r in log if r["case"] == f"turn at {edge}{off:+d}" for q in r["answers"][1:]} == {cold["sha"]}
        print(f"turn at {edge}{off:+d}: tokens at the end", one["prompt"] + one["out"], "| the turn's answer is the one without a cache:", same, flush=True)
for case, kinds in seen.items():
    print("SAME   " if len(kinds) == 1 else "DIFFERS", case, "|", *(f"arms {arms}: {key[:150]}" for key, arms in kinds.items()))
print("done", time.strftime("%T"))
