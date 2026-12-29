#!/usr/bin/env python3
"""Does the free memory sink with prompts of rising length on two Sparks?   two_nodes.py URL OUT.json [OTHER_NODE]

Runs on the serving node, from a folder with docs/. OTHER_NODE is the second node's name for ssh; without it only this node is read, and only this
node's memory stops the run. One stream, temperature 0, 4 tokens out, every prompt new to the engine:

  empty    6,000 tokens: after a step of more than 4,096 rows the engine empties PyTorch's cache, so this is the level to compare with
  rising   40 lengths from 50 to 4,095 tokens
  empty    6,000 tokens again: what comes back here was PyTorch's cache, what does not was something else
  scores   300, 560 and 800 tokens with prompt_logprobs, then "empty" once more

Each answer is noted with the clock time and, for each node, the available memory and the same plus the pages on the CPUs' lists. No further prompt is
sent once a node has less than STOP_GIB (2.75) available or after LIMIT_S (225) seconds; the rising lengths end 55 seconds before that.
It starts, stops and changes nothing.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request, uuid

URL, OUT, OTHERS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3:4]
LIMIT_S, STOP_GIB = float(os.environ.get("LIMIT_S", 225)), float(os.environ.get("STOP_GIB", 2.75))
LOOP = "while read go; do cat /proc/meminfo; grep -h count: /proc/zoneinfo; echo page $(getconf PAGESIZE); echo END; done"
start = lambda command: subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
shells = {"here": start(["bash", "-c", LOOP])}
for node in OTHERS:
    shells[node] = start(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", node, LOOP])
began = time.time()


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(dict(body, model=MODEL)).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def memory():
    got = {}
    for node, shell in shells.items():
        shell.stdin.write("go\n"); shell.stdin.flush()
        available = lists = 0
        while (line := shell.stdout.readline().split()) != ["END"]:
            assert line, f"no answer from {node}"
            if line[0] == "MemAvailable:": available = int(line[1]) / 2**20
            elif line[0] == "count:": lists += int(line[1])
            elif line[0] == "page": lists *= int(line[1]) / 2**30
        got[node] = dict(available_gib=round(available, 3), sum_gib=round(available + lists, 3))
    return got


MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]
text = "\n".join(open(os.path.join(d, f), errors="replace").read() for d, _, fs in sorted(os.walk("docs")) for f in sorted(fs) if f.endswith(".md"))
ids = []
for at in range(0, min(len(text), 900_000), 100_000):
    ids += post("/tokenize", dict(prompt=text[at : at + 100_000], add_special_tokens=False))["tokens"]
cursor = 0
result = dict(started=time.strftime("%FT%TZ", time.gmtime()), tokens_of_text=len(ids), before=memory(), requests=[], stopped=None)


def send(group, n, limit_s=LIMIT_S, **more):
    """One prompt. False if no other may follow."""
    global cursor
    if cursor + n > len(ids):
        cursor = 0  # the text again; the salt keeps the prompt new
    part = ids[cursor : cursor + n]; cursor += n
    at, t0 = time.time(), time.perf_counter()
    r = post("/v1/completions", dict(prompt=part, max_tokens=4, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex, **more))
    whole = round(time.perf_counter() - t0, 2)
    time.sleep(0.4)
    row = dict(group=group, prompt=n, sent=at, answered=at + whole, whole_s=whole, sha=hashlib.sha256(r["choices"][0]["text"].encode()).hexdigest()[:12], memory=memory())
    result["requests"].append(row); json.dump(result, open(OUT, "w"), indent=1); print(row, flush=True)
    low = min(m["available_gib"] for m in row["memory"].values())
    if low < STOP_GIB:
        result["stopped"] = f"{low} GiB available after {n} tokens ({group})"
        return False
    return time.time() - began < limit_s


def main():
    if not send("empty", 6000): return
    for n in [*range(50, 4096, 104), 4095]:
        if not send("rising", n, LIMIT_S - 55): break
    if result["stopped"] or not send("empty", 6000): return
    for n in (300, 560, 800):
        if not send("scores", n, prompt_logprobs=1): return
    send("empty", 6000)


main()
rows = result["requests"]
result["summary"] = []
for node in shells:
    level = [r["memory"][node]["sum_gib"] for r in rows]
    rising = [i for i, r in enumerate(rows) if r["group"] == "rising"]
    line = f"{node}, available memory plus the CPUs' lists: {level[0]:.2f} GiB after emptying the cache"
    if rising:
        line += f", {level[rising[-1]]:.2f} after {len(rising)} rising lengths up to {rows[rising[-1]]['prompt']} tokens"
        if len(rows) > rising[-1] + 1: line += f", {level[rising[-1] + 1]:.2f} after emptying it again"
    if rows[-1]["group"] == "empty" and len(rows) > 2 and rows[-2]["group"] == "scores": line += f"; {level[-2]:.2f} after the prompt scores, {level[-1]:.2f} after emptying"
    result["summary"].append(line); print(line)
json.dump(result, open(OUT, "w"), indent=1)
print(result["stopped"] or "ended as planned")
