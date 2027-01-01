#!/usr/bin/env python3
"""bursts.py URL TEXTS [GROUPS]: how often do eight requests that start together at an idle engine share its first step? About two minutes on one Spark.

Each of the eight has a text of its own of 4,000 characters, which the server renders anew every time but the engine has in its cache after the first round. So a step is short, and only the last
question is new. A group is split when its first tokens are further apart than one step or come much later than the other groups'. TEXTS is a folder of Markdown files."""

import glob
import http.client
import json
import statistics
import sys
import threading
import time
import urllib.parse

N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
URL = urllib.parse.urlsplit(sys.argv[1])
SOURCE = "\n\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{sys.argv[2]}/**/*.md", recursive=True)))
SALT = f"{int(time.time()) % 1_000_000:06d}"
TEXTS = [f"Text {k} {SALT}.\n{SOURCE[k * 104_729 % (len(SOURCE) - 4000):][:4000]}" for k in range(1, 9)]


def one(body, barrier, results, k):
    connection = http.client.HTTPConnection(URL.hostname, URL.port, timeout=600)
    connection.connect()
    barrier.wait()
    start = time.monotonic()
    connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    first = None
    for line in connection.getresponse():
        if line.startswith(b"data:") and b"[DONE]" not in line and first is None:
            delta = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}
            if any(delta.get(key) for key in ("content", "reasoning")):
                first = time.monotonic() - start
    results[k] = first


def group(number):
    bodies = [json.dumps({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": f"{text}\n\nRound {number}: which word comes first?"}], "max_tokens": 2, "temperature": 0,
                          "ignore_eos": True, "stream": True}).encode() for text in TEXTS]
    barrier, results = threading.Barrier(8), [None] * 8
    threads = [threading.Thread(target=one, args=(body, barrier, results, k)) for k, body in enumerate(bodies)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return min(results), max(results)


group(0), group(1)
runs = []
for number in range(2, N + 2):
    time.sleep(0.5)  # idle again
    runs.append(group(number))
usual = statistics.median(last for _, last in runs)
split = [f"{first:.2f} to {last:.2f}" for first, last in runs if last > 1.3 * usual or last - first > 0.1]
print(f"bursts: {len(split)} of {len(runs)} groups split; last first token {usual:.3f} s in the median; the split ones, s: {', '.join(split) or 'none'}", flush=True)
