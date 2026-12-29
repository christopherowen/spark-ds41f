#!/usr/bin/env python3
"""Prompts that make the slots and the prompt buffers exchange memory: client.py URL OUT.json

Temperature 0, one after the other, each new to the engine. Long prompts take the memory of the last slots; steps of 1,024 to
4,095 tokens empty PyTorch's cache; the short ones let the slots have their memory back. A negative size is in tokens: the
last ones are prompts just under 4,096 tokens right after one of 30,000. Keeps a hash of every answer.
"""
import glob, hashlib, json, sys, time, urllib.request, uuid

url, out = sys.argv[1].rstrip("/"), sys.argv[2]
text = "\n\n".join(open(f).read() for f in sorted(glob.glob("docs/*.md")))
ask_for = [("short", 0, 160), ("20K", 80_000, 48), ("2K", 8_000, 48), ("short", 0, 160), ("3K", 12_000, 48), ("short", 0, 160),
           ("30K", -30_000, 48), ("4K", -4_040, 48), ("2K", -2_000, 48), ("short", 0, 160), ("30K", -30_001, 48), ("4K", -4_041, 48), ("short", 0, 160)]
model = json.load(urllib.request.urlopen(url + "/v1/models", timeout=30))["data"][0]["id"]


def available():
    return next(int(line.split()[1]) / 2**20 for line in open("/proc/meminfo") if line.startswith("MemAvailable"))


def messages(chars):
    words = (text[:chars] + "\n\nSummarise the text above.") if chars else "Explain how tides form and why some coasts have two high tides a day."
    return [{"role": "user", "content": words}]


def chars_for(tokens):
    """The most text that keeps the prompt at or below this many tokens."""
    low, high = 0, min(len(text), tokens * 8)
    while high - low > 4:
        middle = (low + high) // 2
        body = json.dumps({"model": model, "messages": messages(middle)}).encode()
        request = urllib.request.Request(url + "/tokenize", body, {"Content-Type": "application/json"})
        low, high = (middle, high) if json.load(urllib.request.urlopen(request, timeout=60))["count"] <= tokens else (low, middle)
    return low


ask_for = [(name, chars if chars >= 0 else chars_for(-chars), tokens) for name, chars, tokens in ask_for]
rows = []
for i, (name, chars, tokens) in enumerate(ask_for):
    body = {"model": model, "messages": messages(chars), "temperature": 0, "max_tokens": tokens, "stream": True,
            "stream_options": {"include_usage": True}, "cache_salt": uuid.uuid4().hex}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, answer, usage = time.perf_counter(), None, "", {}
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
                first = first or (time.perf_counter() if part else None)
                answer += part
    end = time.perf_counter()
    done = usage.get("completion_tokens", 0)
    rows.append({"at": time.strftime("%H:%M:%S", time.gmtime(time.time() - (end - start))), "prompt": name, "tokens": usage.get("prompt_tokens"), "first_s": round((first or end) - start, 3), "out": done,
                 "tok_s": round((done - 1) / (end - first), 2) if first and end > first and done > 1 else None,
                 "available_gib": round(available(), 2), "sha": hashlib.sha256(answer.encode()).hexdigest()[:12]})
    print(rows[-1], flush=True)
json.dump(rows, open(out, "w"), indent=1)
print("done", len(rows))
