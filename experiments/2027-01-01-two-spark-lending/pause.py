#!/usr/bin/env python3
"""pause.py URL: where does decoding stand still after a long prompt? For prompts of four sizes, five of
each, alone: the first token, the time of the next 31 tokens and of 200, and the longest gaps between two
pieces of the answer with their place in it. Run in the repository's top folder; about 3 minutes."""
import json
import pathlib
import statistics
import sys
import time
import urllib.request

url = sys.argv[1]
text = "\n".join(p.read_text(errors="replace") for p in sorted(pathlib.Path("docs").rglob("*.md")))
assert len(text) > 400_000, f"only {len(text)} characters of prompts here"
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]


def ask(prompt, tokens=200):
    body = {"model": model, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    request = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began, times, usage = time.perf_counter(), [], None
    with urllib.request.urlopen(request, timeout=300) as answer:
        for line in answer:
            if line.startswith(b"data: {"):
                piece = json.loads(line[6:])
                usage = piece.get("usage") or usage
                if piece["choices"]:
                    times.append((time.perf_counter() - began, usage["completion_tokens"]))
    return usage["prompt_tokens"], times


ask("Warm up: " + text[:3000])
place = 0
for size in (300, 4000, 16000, 40000):
    first, early, late, gaps = [], [], [], []
    for k in range(5):
        place = (place + 611_953) % (len(text) - 5 * size)
        prompt_tokens, times = ask(f"Part {size}-{k}. Go on with this text:\n" + text[place : place + 4 * size])
        start = times[0][0]
        first.append(start)
        early.append(next(t for t, n in times if n >= 32) - start)
        late.append(times[-1][0] - start)
        steps = [(b[0] - a[0], i + 1) for i, (a, b) in enumerate(zip(times, times[1:]))]
        gaps.append(max(steps))
        usual = statistics.median(g for g, _ in steps)
    print(f"{size}: first token {statistics.mean(first):.3f} s, next 31 tokens {statistics.mean(early):.3f} s, "
          f"all 200 {statistics.mean(late):.3f} s; a step {usual * 1000:.0f} ms; longest gaps "
          + " ".join(f"{g * 1000:.0f}@{i}" for g, i in gaps), flush=True)
