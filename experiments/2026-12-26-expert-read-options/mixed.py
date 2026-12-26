"""A long prompt that arrives while two chats decode: the chats' pauses, the prompt's first token, the lowest free memory.
usage: mixed.py URL OUT.json   (on the serving node; Sonar's checkout on PYTHONPATH for source_text)"""
import json, sys, threading, time, urllib.request, uuid
from sonar.matrix import source_text
URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["id"]
def ask(path, body):
    req = urllib.request.Request(URL + path, json.dumps(dict(body, model=MODEL, stream=True, temperature=0, cache_salt=uuid.uuid4().hex, stream_options={"include_usage": True})).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); times = []; usage = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                e = json.loads(line[6:]); usage = e.get("usage") or usage
                if e.get("choices"): times.append(time.perf_counter())
    return dict(t0=t0, times=times, prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"))
def chat(text): return ask("/v1/chat/completions", dict(messages=[dict(role="user", content=text)], max_tokens=700, ignore_eos=True, chat_template_kwargs=dict(thinking=False)))
CHATS = ["Describe the history of the printing press and its effects, in detail.", "Explain how a compiler turns source code into machine code, step by step."]
low, stop = [10**9], threading.Event()
def memory():
    while not stop.wait(0.2): low[0] = min(low[0], int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]))
threading.Thread(target=memory, daemon=True).start()
out = {}
def run(name, call, *args):
    try: out[name] = call(*args)
    except Exception as x: out[name] = dict(error=repr(x)[:300])
threads = [threading.Thread(target=run, args=(f"chat{i}", chat, c)) for i, c in enumerate(CHATS)]
[t.start() for t in threads]; time.sleep(8)
prompt = source_text(int(65536 * 0.97), 9000) + "\n\nReply with the word ok."
run("prompt", ask, "/v1/completions", dict(prompt=prompt, max_tokens=8)); [t.join() for t in threads]; stop.set()
p = out["prompt"]; report = dict(lowest_mem_gib=round(low[0] / 2**20, 2), errors={k: v["error"] for k, v in out.items() if "error" in v})
if "error" not in p:
    report["prompt"] = dict(tokens=p["prompt"], first_token_s=round(p["times"][0] - p["t0"], 2))
    for name in ("chat0", "chat1"):
        if "error" in out[name]: continue
        t = out[name]["times"]; during = [(b - a) for a, b in zip(t, t[1:]) if p["t0"] < b < p["times"][0]]; other = sorted((b - a) for a, b in zip(t, t[1:]) if not p["t0"] < b < p["times"][0])
        report[name] = dict(tokens=out[name]["out"], pauses_beside_prompt=len(during), longest_s=round(max(during, default=0), 2), mean_s=round(sum(during) / max(1, len(during)), 3), median_alone_s=round(other[len(other) // 2], 3) if other else None)
json.dump(dict(report=report, raw=out), open(OUT, "w")); print(json.dumps(report))
