#!/usr/bin/env python3
"""after.py URL OUT.json SOURCE_DIR: what client.py of ../2026-12-29-two-spark-window does not send, right after it. About six minutes, temperature 0.

  ultra, lite, weightless   the three other names of the model: two questions each, 256 tokens. An `ultra` batch runs other graphs with the change.
  tokenize                  three texts of about a million tokens to /tokenize: the memory they leave in the API server is missing in the next step
  full                      a prompt of about 1,047,000 tokens, 64 tokens of answer
  rising                    ten prompts of 366 to 4,050 tokens, which left the least memory on one Spark
  138000, 40000             two long prompts after all that

OUT has the form of client.json, so that memory.py finds each request's lowest available memory on both nodes."""
import glob, hashlib, json, os, sys, time, urllib.request, uuid

URL, OUT, SOURCE = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
NAMES = [m["id"] for m in json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"]]
QUESTIONS = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
             "Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests."]
result = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[])


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1200)


def note(name, r):
    result["groups"].append(dict(name=name, counters={}, requests=[r]))
    json.dump(result, open(OUT, "w"), indent=1)
    rate = f", then {(r['out'] - 1) / (r['last'] - r['first']):.2f} tok/s" if r["last"] > r["first"] else ""
    print(f"{name}: {r['prompt']} tokens, first token {r['first'] - r['start']:.3f} s{rate}, {r['sha']}", flush=True)


def chat(name, text, n, model=NAMES[0]):
    time.sleep(1)
    body = dict(model=model, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, stream=True, ignore_eos=True, cache_salt=uuid.uuid4().hex,
                stream_options={"include_usage": True}, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    start = time.time(); first = last = None; answer, usage = "", {}
    with post("/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                piece = (c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content") or ""
                if piece:
                    last = time.time(); first = first or last; answer += piece
    if first is None:
        raise SystemExit(f"an empty answer in {name}")
    note(name, dict(start=start, first=first, last=last, prompt=usage["prompt_tokens"], out=usage["completion_tokens"], sha=hashlib.sha256(answer.encode()).hexdigest()[:12]))


def count(text):
    start = time.time(); tokens = json.loads(post("/tokenize", dict(model=NAMES[0], prompt=text)).read())["count"]; end = time.time()
    return tokens, dict(start=start, first=end, last=end, prompt=tokens, out=0, sha="")


print("names:", NAMES)
for part in ("ultra", "lite", "weightless"):
    model = next((n for n in NAMES if n.endswith(part)), None)
    if model is None:
        raise SystemExit(f"the engine does not serve {part}")
    for q in QUESTIONS:
        chat(part, q, 256, model)

repository = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ask = "Say in a few sentences what this text is about.\n\n"
source = "".join(open(p, errors="replace").read() for p in sorted(glob.glob(repository + "/experiments/2026-1[01]*/README.md"))) * 3
text = source[:3_400_000]
for _ in range(5):
    tokens, r = count(ask + text); note("tokenize", r)
    if 1_046_700 <= tokens <= 1_047_000 and sum(g["name"] == "tokenize" for g in result["groups"]) >= 3:
        break
    text = source[:int(len(text) * 1_046_900 / tokens)]
chat("full", ask + text, 64)

files = sorted(os.path.join(d, f) for d, _, fs in os.walk(SOURCE) for f in fs if f.endswith((".py", ".md", ".c")))
code = "".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
for i, size in enumerate((366, 700, 1010, 1500, 2000, 2500, 2955, 3020, 3600, 4050)):
    chat("rising", ask + code[i * 30000:][:int(size * 3.6)], 32)
for i, size in enumerate((138000, 40000)):
    chat(str(size), ask + code[400000 + i * 600000:][:int(size * 3.6)], 32)
print("ok")
