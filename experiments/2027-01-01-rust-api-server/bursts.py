#!/usr/bin/env python3
"""bursts.py TEXTS URL: how often do eight requests that start together at an idle engine share its first step? About five minutes on one Spark.

Each request of each group has a new text of 4,000 characters, about 1,180 tokens. In a split group one request has the first step to itself, and the others wait for it: on one Spark 21 s instead
of 12.6 to the first token. That happened in 5 of 30 groups of speed.py with the Rust server before 0077. With texts that the engine has in its cache (the first version of this script) it never
showed. TEXTS is a folder of Markdown files."""

import glob
import http.client
import json
import statistics
import sys
import threading
import time
import urllib.parse

N = 18
URL = urllib.parse.urlsplit(sys.argv[2])
SOURCE = "\n\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{sys.argv[1]}/**/*.md", recursive=True)))
assert len(SOURCE) > 100_000, f"{sys.argv[1]} has only {len(SOURCE)} characters of Markdown: the prompts would be short or alike"
SALT = f"{int(time.time()) % 1_000_000:06d}"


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
    bodies = []
    for k in range(8):
        at = (number * 8 + k) * 104_729 % (len(SOURCE) - 4000)
        content = f"Text {number}-{k} {SALT}.\n{SOURCE[at:at + 4000]}\n\nWhich word comes first?"
        bodies.append(json.dumps({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": content}], "max_tokens": 2, "temperature": 0, "ignore_eos": True, "stream": True}).encode())
    barrier, results = threading.Barrier(8), [None] * 8
    threads = [threading.Thread(target=one, args=(body, barrier, results, k)) for k, body in enumerate(bodies)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return min(results), max(results)


group(0)
runs = []
for number in range(1, N + 1):
    time.sleep(2.5 if number % 2 else 0.5)  # idle again, or perhaps still saving the last prompts
    runs.append(group(number))
usual = statistics.median(last for _, last in runs)
split = [f"{first:.2f} to {last:.2f}" for first, last in runs if last > 1.3 * usual or last - first > 0.1]
print(f"bursts: {len(split)} of {len(runs)} groups split; last first token {usual:.3f} s in the median; all, s: {' '.join(f'{last:.2f}' for _, last in runs)}; split: {', '.join(split) or 'none'}", flush=True)
