#!/usr/bin/env python3
"""speed.py URL OUT.json TEXTS: first token and decode speed of a served engine, for two servers in front of the same engine. About three minutes.

Requests of a group start together, through a barrier, when the engine is idle. Every prompt is new to the cache. `spread` is how far apart the first tokens of a
group are: a request that misses the first step shows there. TEXTS is a folder of Markdown files."""

import glob
import http.client
import json
import os
import statistics
import sys
import threading
import time
import urllib.parse

URL, OUT, TEXTS = sys.argv[1:4]
MODEL = "deepseek-v4.1-flash"
SOURCE = "\n\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{TEXTS}/**/*.md", recursive=True)))
GROUPS = [  # streams, characters of each prompt, tokens of each answer, repeats
    (1, 0, 400, 4), (8, 0, 400, 4), (1, 4_000, 16, 6), (8, 4_000, 16, 6), (8, 30_000, 16, 4), (1, 130_000, 16, 4), (4, 130_000, 16, 2)]
if os.environ.get("SHORT"):
    GROUPS = GROUPS[:2]  # decode with one and eight streams, three minutes on two Sparks
SALT = f"{int(time.time()) % 1_000_000:06d}"  # on three and four Sparks the cache of prompts is on the drive and outlives the engine
count = 0


def prompt(size):
    """A question nobody asked before, after `size` characters of our own documents."""
    global count
    count += 1
    start = count * 104_729 % max(1, len(SOURCE) - size)
    salt = f" {SALT}" if size else ""  # the short ones are the same in every run: what the model writes sets the decode speed
    return f"Run {count}{salt}.\n{SOURCE[start:start + size]}\n\nRun {count}: write a story about a lighthouse keeper who finds message number {count} in a bottle."


def one(body, barrier, results, k):
    host = urllib.parse.urlsplit(URL)
    connection = http.client.HTTPConnection(host.hostname, host.port, timeout=600)
    connection.connect()
    barrier.wait()
    start, first, last, usage = time.monotonic(), None, None, None
    connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    for line in connection.getresponse():
        if not line.startswith(b"data:") or b"[DONE]" in line:
            continue
        event = json.loads(line[5:])
        usage = event.get("usage") or usage
        delta = (event.get("choices") or [{}])[0].get("delta") or {}
        if any(delta.get(key) for key in ("content", "reasoning")):
            last = time.monotonic()
            first = first or last
    results[k] = dict(start=start, first=first, last=last, prompt=usage["prompt_tokens"], out=usage["completion_tokens"])


def group(streams, size, tokens):
    bodies = [json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt(size)}], "max_tokens": tokens, "temperature": 0, "ignore_eos": True,
                          "stream": True, "stream_options": {"include_usage": True}}).encode() for _ in range(streams)]
    barrier, results = threading.Barrier(streams), [None] * streams
    threads = [threading.Thread(target=one, args=(body, barrier, results, k)) for k, body in enumerate(bodies)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    firsts = sorted(r["first"] - r["start"] for r in results)
    return dict(prompt=statistics.mean(r["prompt"] for r in results), first=statistics.mean(firsts), earliest=firsts[0], spread=firsts[-1] - firsts[0],
                decode=sum(r["out"] - 1 for r in results) / (max(r["last"] for r in results) - min(r["first"] for r in results)))


group(1, 0, 64), group(8, 4_000, 16)  # not counted
out = []
for streams, size, tokens, repeats in GROUPS:
    runs = []
    for _ in range(repeats):
        runs.append(group(streams, size, tokens))
        time.sleep(0.5)
    mid = {key: statistics.median(r[key] for r in runs) for key in runs[0]}
    out.append(dict(streams=streams, characters=size, tokens=tokens, runs=runs, median=mid))
    json.dump(out, open(OUT, "w"), indent=1)
    speed = f", {mid['decode']:7.2f} tok/s" if tokens > 100 else ""
    print(f"{streams} x {mid['prompt']:6.0f} tokens: first token {mid['first'] * 1000:7.1f} ms, spread {mid['spread'] * 1000:6.1f} ms{speed}", flush=True)
