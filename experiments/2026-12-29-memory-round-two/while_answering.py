#!/usr/bin/env python3
"""Prompts of 1,500 to 4,000 tokens that come while an answer runs: while_answering.py URL TEXTS OUT.json

Such a prompt's step borrows memory from the last expert slots on the arm `new`. An answer that runs beside it then loses those
experts and may have to read them again, and the GPU stops when the memory goes and when it comes back. This is the case where that costs
something. One answer of 700 tokens at temperature 0 streams; four prompts follow it, each 1.5 s after the last one's first token. Then the
same answer alone. Keeps the arrival time of every piece, the first-token times, the lowest MemAvailable and a hash of every answer.
"""
import glob, hashlib, json, sys, threading, time, urllib.request, uuid

url, texts, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
text = "\n\n".join(open(f).read() for f in sorted(glob.glob(texts + "/docs/*.md")))
model = json.load(urllib.request.urlopen(url + "/v1/models", timeout=30))["data"][0]["id"]
ASK = "Write a complete Python implementation of a B-tree with insert, delete and range scan, with type hints and tests."


def available():
    return next(int(line.split()[1]) / 2**20 for line in open("/proc/meminfo") if line.startswith("MemAvailable"))


def ask(words, tokens, row):
    body = {"model": model, "messages": [{"role": "user", "content": words}], "temperature": 0, "max_tokens": tokens, "stream": True,
            "stream_options": {"include_usage": True}, "cache_salt": uuid.uuid4().hex}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    begin, answer, usage = time.perf_counter(), "", {}
    row["at"], row["pieces"] = begin, []
    with urllib.request.urlopen(request, timeout=300) as reply:
        for raw in reply:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                part = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                if part:
                    row["pieces"].append(time.perf_counter() - begin)
                    answer += part
    row.update(prompt_tokens=usage.get("prompt_tokens"), out=usage.get("completion_tokens"), first_s=row["pieces"][0], sha=hashlib.sha256(answer.encode()).hexdigest()[:12])


def summary(name, row):
    p = row["pieces"]
    gaps = sorted((b - a for a, b in zip(p, p[1:])), reverse=True)
    row["tok_s"] = (row["out"] - 1) / (p[-1] - p[0])
    print(f"{name}: {row['out']} tokens, first {row['first_s']:.2f} s, {row['tok_s']:.2f} tok/s, longest gaps {[round(g, 2) for g in gaps[:6]]} s, {row['sha']}", flush=True)


low, stop = [available()], threading.Event()
def watch():
    while not stop.wait(0.1):
        low[0] = min(low[0], available())
threading.Thread(target=watch, daemon=True).start()
result = {}
for turn in (1, 2):
    running, prompts = {}, []
    answer = threading.Thread(target=ask, args=(ASK, 700, running)); answer.start()
    while not running.get("pieces"):
        time.sleep(0.05)
    for i, chars in enumerate((5_600, 9_500, 13_200, 15_000)):  # about 1,500, 2,500, 3,500 and 4,000 tokens
        time.sleep(1.5)
        if not answer.is_alive():
            break
        row = {}; ask(text[i * 20_000 : i * 20_000 + chars] + "\n\nSummarise the text above.", 24, row); prompts.append(row)
        print(f"  prompt of {row['prompt_tokens']} tokens beside it: first token {row['first_s']:.2f} s, {row['sha']}", flush=True)
    answer.join(); summary(f"turn {turn}, with prompts beside it", running)
    result[f"beside-{turn}"] = {"running": running, "prompts": prompts}
alone = {}; ask(ASK, 700, alone); summary("alone", alone); result["alone"] = alone
stop.set(); result["lowest_available_gib"] = round(low[0], 2); print("lowest available", result["lowest_available_gib"], "GiB")
json.dump(result, open(out, "w"), indent=1)
