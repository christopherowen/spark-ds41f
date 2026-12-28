"""Is it only where the cache ends that can change the next turn's answer, or also how the last answer ended?

usage: cache_place.py URL OUT.json [ARM ...]     (on the serving node; default 0 3)

The same next turn after a first answer that ended by its end token, and after one stopped by max_tokens
just before it: there no end token was ever sampled, so nothing was cut. Two runs whose turn found the same
number of cached tokens must give the same answer, whatever the arm and however the first answer ended.
"""
import json, sys, time
from collections import defaultdict

import answers as a

ARMS = [int(x) for x in sys.argv[3:]] or [0, 3]
fill = lambda n: "Remember these words:" + " apple" * n + "\n\nReply with the word ok."
QUESTION = "How many different words were there to remember?"


def ask(messages, salt, arm, **options):
    return a.ask(messages, salt, vllm_xargs={"cut_stops": arm}, **options)


probe = ask(a.user(fill(100)), a.salt(), 0)
fixed = probe["prompt"] - 100 + probe["out"]
log, compared, wrong = [], 0, 0
for edge in (256, 512):
    for off in range(-4, 5):
        n, by_cached = edge + off - fixed, defaultdict(list)
        follow = a.user(fill(n)) + [dict(role="assistant", content=probe["text"])] + a.user(QUESTION)
        for arm in ARMS:
            for ending, options in (("end token", {}), ("max_tokens", dict(limit=1)), ("end token", {})):
                salt = a.salt()
                one = ask(a.user(fill(n)), salt, arm, **options)
                assert one["text"] == probe["text"], one
                two = ask(follow, salt, arm)
                by_cached[two["cached"]].append((arm, ending, two["sha"]))
                log.append(dict(tokens=edge + off, arm=arm, ending=ending, reason=one["reason"], cached=two["cached"], sha=two["sha"], text=two["text"]))
        cold = ask(follow, a.salt(), 0)
        log.append(dict(tokens=edge + off, arm=0, ending="nothing cached", cached=cold["cached"], sha=cold["sha"], text=cold["text"]))
        bad = [c for c, runs in by_cached.items() if len({s for *_, s in runs}) > 1]
        both = [c for c, runs in by_cached.items() if len({(x, e) for x, e, _ in runs}) > 1]
        compared, wrong = compared + len(both), wrong + len(bad)
        print(edge + off, "WRONG" if bad else "ok", "| cold", cold["sha"][:4], "|", "; ".join(
            f"{c} cached: " + ", ".join(f"arm {x} {e} {s[:4]}" for x, e, s in runs) for c, runs in sorted(by_cached.items())), flush=True)
        json.dump(log, open(a.OUT, "w"))
print("same cached count reached in more than one way:", compared, "| with different answers:", wrong)
print("done", time.strftime("%T"))
