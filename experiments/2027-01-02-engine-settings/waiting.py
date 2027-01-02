#!/usr/bin/env python3
"""waiting.py URL OUT.json TEXTS: more requests at once than the engine has seats, half of them go on with a conversation that it has in its cache. About five minutes on one Spark.

24 conversations of about 6,000 tokens, 12 of them asked once before. Then all 24 come within a second, in a mixed order, 48 tokens each: when does each get its first token, and when is
the last answer over? Three times, with new texts. Then the same with eight that arrive every two seconds, so that one without a cached beginning could be passed again and again."""
import glob, hashlib, json, random, statistics, sys, threading, time, urllib.request

URL, OUT, TEXTS = sys.argv[1:4]
SOURCE = "\n\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{TEXTS}/**/*.md", recursive=True)))
assert len(SOURCE) > 300_000
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["id"]
SALT = f"{int(time.time()) % 1_000_000:06d}"
out = []


def ask(text, tokens, got, i, wait=0.0):
    time.sleep(wait)
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began, first, usage = time.perf_counter(), None, None
    with urllib.request.urlopen(request, timeout=900) as answer:
        for line in answer:
            if line.startswith(b"data: {"):
                piece = json.loads(line[6:]); usage = piece.get("usage") or usage
                delta = (piece.get("choices") or [{}])[0].get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning")):
                    first = time.perf_counter() - began
    got[i] = dict(first=first, last=time.perf_counter() - began, cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, prompt=usage["prompt_tokens"])


def together(jobs):
    got = [None] * len(jobs)
    threads = [threading.Thread(target=ask, args=(t, n, got, i, w)) for i, (t, n, w) in enumerate(jobs)]
    began = time.perf_counter(); [t.start() for t in threads]; [t.join() for t in threads]
    return got, time.perf_counter() - began


def text(k):
    at = k * 104_729 % (len(SOURCE) - 21_000)
    return f"Conversation {SALT}-{k}.\n{SOURCE[at:at + 21_000]}"


for turn, (count, gap) in enumerate([(24, 0.04)] * 3 + [(32, 1.0)] * 2):
    texts = [text(100 * turn + k) for k in range(count)]
    known = random.Random(turn).sample(range(count), count // 2)
    for i in range(0, len(known), 4):
        together([(texts[k] + "\n\nWhat is this about?", 4, 0) for k in known[i:i + 4]])
    time.sleep(3)
    got, took = together([(t + f"\n\nWhat is this about?{' In one sentence, please.' if k in known else ''}", 48, gap * k) for k, t in enumerate(texts)])
    warm, cold = [g for g in got if g["cached"] > 1000], [g for g in got if g["cached"] <= 1000]
    line = lambda name, g: f"{name} {len(g)}: first token mean {statistics.mean(x['first'] for x in g):6.2f} s, the last {max(x['first'] for x in g):6.2f}" if g else f"{name} 0"
    out.append(dict(count=count, gap=gap, took=took, runs=got)); json.dump(out, open(OUT, "w"))
    print(f"{count} requests, one every {gap} s: all over after {took:6.1f} s; {line('all', got)}; {line('with a cached beginning', warm)}; {line('new', cold)}", flush=True)
