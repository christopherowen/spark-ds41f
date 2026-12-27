#!/usr/bin/env python3
"""Score replies.py's output: right.py REPLIES.jsonl BASELINE

Exact-JSON requests answered right, and whether each arm's greedy replies are BASELINE's where neither flagged a row."""
import collections, json, re, sys

rows = [json.loads(l) for l in open(sys.argv[1])]
flat = lambda t: "".join(t.replace("|", "", 1).split()).replace("```json", "").replace("```", "")
arms = {a: {(r["name"], r["temperature"]): r for r in rows if r["arm"] == a} for a in dict.fromkeys(r["arm"] for r in rows)}
base = arms[sys.argv[2]]
for arm, replies in arms.items():
    score = collections.Counter()
    for (name, _), r in replies.items():
        if name.startswith("far/") and name.split("/")[2] == "json":
            score["long", flat(r["text"]).startswith('{"ok":true}')] += 1
        want = re.search(r'/(?:Output|Return exactly) (\{.*?\})\.?/False$', name)
        if want:
            score["short", flat(want[1]) in flat(r["text"])] += 1
    calm = [k for k in base if k[1] == 0 and not any(base[k]["sink"].values()) and not any(replies[k]["sink"].values())]
    print(f"{arm}: long prompts {score['long', True]} of {score['long', True] + score['long', False]} right, short chats {score['short', True]} of "
          f"{score['short', True] + score['short', False]}; greedy with nothing flagged, the same as {sys.argv[2]}: {sum(base[k]['text'] == replies[k]['text'] for k in calm)} of {len(calm)}")
