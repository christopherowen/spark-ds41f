#!/usr/bin/env python3
"""Where does the BOS collapse happen? Read-only requests to a served DeepSeek-V4.1-Flash-1214.

sweep   the next-token distribution after a fixed reply prefix, with the filler between BOS and the
        prefix grown so the prefix's last token sits at a chosen distance from BOS
edge    the public recipe that is flat up to the edge, with ten words and with spaces in front of BOS
answer  the edge test's flat points with the answer left to the engine, and with a space for the BOS
scan    the same distribution at positions stepped through whole texts, ordinary and repetitive
repeat  chat replies to long repetitive messages; the server's Sink: log lines give the sunk rows
live    chat replies at chosen prompt lengths; the server's Sink: log lines give the sunk rows
ttft    first streamed token with and without the hold (max_tokens 1 commits at once)

A request with max_tokens 1 shows the raw distribution: the detector replaces sampled tokens only,
and a prompt row's flag replaces nothing. "Flat" is judged against the BOS-only prior measured in the
same run, not against a list of tokens.
"""
import argparse, concurrent.futures as cf, glob, json, math, os, random, sys, time, urllib.request

BOS, USER, ASSISTANT, THINK_END, SYSTEM = 0, 128803, 128804, 128822, 128799
MODEL = "deepseek-v4.1-flash"


def post(base, path, body, timeout=900):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tok(base, text):
    return post(base, "/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False})["tokens"]


def top(base, ids, n=20):
    c = post(base, "/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                       "logprobs": n, "return_tokens_as_token_ids": True})
    assert c["usage"]["prompt_tokens"] == len(ids), (c["usage"], len(ids))
    lp = c["choices"][0]["logprobs"]["top_logprobs"][0]
    return sorted(((k, v) for k, v in lp.items()), key=lambda kv: -kv[1])


def overlap(dist, prior):
    """Probability mass shared with the BOS-only prior's top tokens, and the top-1 probability."""
    p = {k: math.exp(v) for k, v in dist}
    q = {k: math.exp(v) for k, v in prior}
    shared = sum(1 for k in list(p)[:10] if k in list(q)[:10])
    return shared, math.exp(dist[0][1])


def is_flat(dist, prior):
    shared, p1 = overlap(dist, prior)
    return shared >= 5 and p1 < 0.5


PROSE = ("You are a careful assistant for a small harbour office. Answer questions about tides, berths and "
         "opening hours. The office opens at eight and closes at five, except on Sundays. Visiting boats "
         "should call on channel twelve before they enter. The inner basin dries at low water, so deep "
         "boats wait outside. Fuel is sold on the east quay in the morning. Showers are free for guests. "
         "If you do not know an answer, say so and give the office telephone number. ")
CODE = ("def load(path):\n    with open(path) as f:\n        rows = [line.split(',') for line in f]\n"
        "    return {r[0]: float(r[1]) for r in rows if len(r) > 1}\n\n")
ZH = "你是港口办公室的助手。请回答关于潮汐、泊位和开放时间的问题。办公室早上八点开门，下午五点关门。"
NUM = "12.5, 13.0, 9.75, 1,024, 3.1%, 07:45, 2026-12-27, "


def sweep(base, out, args):
    prior = top(base, [BOS])
    out({"kind": "prior", "top": prior[:10]})
    enc = lambda s: tok(base, s)
    hi, hello = enc("hi"), enc("hello")
    head = {
        "how_can": hi + [ASSISTANT, THINK_END] + enc("Hello! How can"),
        "json": enc('Output {"ok":true}') + [ASSISTANT, THINK_END] + enc('{"ok":'),
        "count": enc("Count from 1 to 20, digits only.") + [ASSISTANT, THINK_END] + enc("1 2 3 4"),
        "may_i": hello + [ASSISTANT, THINK_END] + enc("Hello! How may I"),
    }
    turn = [USER] + hi + [ASSISTANT, THINK_END] + enc("Hello! How can I help you today?") + [1]
    fill = {k: enc(v * 700) for k, v in {"prose": PROSE, "code": CODE, "chinese": ZH, "numbers": NUM}.items()}
    fill["very"] = enc(" very" * 9000)
    fill["a_x"] = enc(" a" * 9000)
    fill["newline"] = enc(".\n" * 9000)
    fill["greetings"] = turn * 700
    fill["late_bos"] = fill["prose"]  # a second BOS 2,000 tokens in; the distance counts from it
    ds = [int(d) for d in args.distances.split(",")]
    fill = {k: v for k, v in fill.items() if k in args.fillers.split(",")}
    head = {k: v for k, v in head.items() if k in args.prefixes.split(",")}
    jobs = []
    for fname, f in fill.items():
        for pname, p in head.items():
            for d in ds:
                k = d + 1 - 2 - len(p)  # BOS and USER
                if fname == "greetings":  # whole earlier turns in front of the last one
                    k = d + 1 - 2 - len(p)
                    if k < 0: continue
                    ids = [BOS] + (f[len(f) - k:] if k else []) + [USER] + p
                elif fname == "late_bos":
                    if k < 0: continue
                    ids = [BOS] + f[:1999] + [BOS] + f[:k] + [USER] + p
                elif fname in ("very", "a_x", "newline"):  # inside the user's message
                    if k < 0: continue
                    ids = [BOS, USER] + f[:k] + p
                else:  # a system prompt
                    if k < 0: continue
                    ids = [BOS] + f[:k] + [USER] + p
                assert len(ids) == d + 1 + (2000 if fname == "late_bos" else 0), (fname, pname, d, len(ids))
                jobs.append((fname, pname, d, ids))
    # Text by text, distances rising: one Spark holds a third of the experts, and a mixed order reads the rest
    # from the drive for every request.
    done = {(r["filler"], r["prefix"], r["distance"]) for f in args.have for r in map(json.loads, open(f)) if r["kind"] == "sweep"}
    jobs = [j for j in jobs if j[:3] not in done]

    def run(j):
        fname, pname, d, ids = j
        dist = top(base, ids)
        s, p1 = overlap(dist, prior)
        return {"kind": "sweep", "filler": fname, "prefix": pname, "distance": d, "flat": is_flat(dist, prior),
                "shared": s, "p1": round(p1, 4), "top": dist[:4]}
    with cf.ThreadPoolExecutor(args.streams) as ex:
        for r in ex.map(run, jobs):
            out(r)


def edge(base, out, args):
    """The recipe that is flat up to the edge (jinwukong's public probe): <bos><System>Reference., one word repeated,
    then a short turn. Also with k spaces in front of BOS, which moves the BOS off position 0."""
    prior = top(base, [BOS])
    out({"kind": "prior", "top": prior[:10]})
    enc = lambda s: tok(base, s)
    ref, space = [SYSTEM] + enc("Reference."), enc(" ")
    tail = {"hello": [USER] + enc("hello") + [ASSISTANT, THINK_END] + enc("Hello! How can"),
            "json": [USER] + enc('Output {"ok":true}') + [ASSISTANT, THINK_END] + enc('{"ok":')}
    near = [30, 45, 60, 75, 90, 100, 110, 115, 120, 123, 125, 126, 127, 128, 129, 130, 131, 132, 135, 140]
    far = [150, 170, 200, 230, 256, 300, 350, 384, 450, 512, 700, 1024, 1500, 2048, 3000, 4096]
    jobs = []
    fills = {os.path.basename(f): open(f).read()[:40000] for f in args.texts} or {w: (" " + w) * 4200 for w in args.words.split(",")}
    for w, text in fills.items():
        ids = enc(text)
        for t, h in tail.items():
            if args.tails and t not in args.tails.split(","):
                continue
            at = list(range(*map(int, args.dense.split(":")))) if args.dense else near + far
            jobs += [("lead0", w, t, 0, d, [BOS] + ref + ids[: d - len(ref) - len(h)] + h) for d in at]
    blue = enc(" blue" * 300)
    for k in () if args.dense else (24, 100, 200, 400, 1000):
        for d in (60, 120, 125, 127, 128, 129, 130, 135, 200, 256):
            h = tail["hello"]
            jobs.append((f"lead{k}", "blue", "hello", k, d, space * k + [BOS] + ref + blue[: d - len(ref) - len(h)] + h))

    def run(j):
        name, w, t, k, d, ids = j
        assert len(ids) == k + d + 1, (j[:5], len(ids))
        dist = top(base, ids)
        s, p1 = overlap(dist, prior)
        return {"kind": "edge", "lead": k, "word": w, "tail": t, "distance": d, "flat": is_flat(dist, prior),
                "shared": s, "p1": round(p1, 4), "top": dist[:3]}
    with cf.ThreadPoolExecutor(args.streams) as ex:
        for r in ex.map(run, jobs):
            out(r)


def answer(base, out, args):
    """The edge test's flat points past 128 (--have), with the answer left to the engine: does the hold replace a
    token of a real reply there? Then the same points with a space in place of the BOS."""
    prior = top(base, [BOS])
    enc = lambda s: tok(base, s)
    ref, space = [SYSTEM] + enc("Reference."), enc(" ")
    head, ans = [USER] + enc('Output {"ok":true}') + [ASSISTANT, THINK_END], enc('{"ok":')
    pts = sorted({(r["word"], r["distance"]) for f in args.have for r in map(json.loads, open(f))
                  if r["kind"] == "edge" and r["flat"] and r["distance"] > 128 and r["tail"] == "json" and not r["lead"]})
    fill = {w: enc((" " + w) * 4200) for w in {w for w, _ in pts}}

    def run(p):
        w, d = p
        ids = [BOS] + ref + fill[w][: d - len(ref) - len(head) - len(ans)] + head
        c = post(base, "/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": 8, "temperature": 0})
        swap = top(base, space + ids[1:] + ans)
        return {"kind": "answer", "word": w, "distance": d, "prompt_tokens": len(ids), "text": c["choices"][0]["text"],
                "sink": c["usage"].get("sink_rejection"), "id": c["id"],
                "space_flat": is_flat(swap, prior), "space_top": swap[:3]}
    with cf.ThreadPoolExecutor(args.streams) as ex:
        for r in ex.map(run, pts):
            out(r)


def scan(base, out, args):
    prior = top(base, [BOS])
    out({"kind": "prior", "top": prior[:10]})
    docs = []
    rng = random.Random(2)
    files = sorted(glob.glob(args.corpus + "/**/*", recursive=True))
    files = [f for f in files if os.path.isfile(f) and f.rsplit(".", 1)[-1] in ("py", "md", "json", "txt", "csv", "h", "sh")
             and 2000 < os.path.getsize(f) < 400000]
    rng.shuffle(files)
    for f in files[: args.docs]:
        text = open(f, errors="replace").read()
        docs.append((os.path.relpath(f, args.corpus), tok(base, text[: args.doc_tokens * 5])[: args.doc_tokens]))
    for name, unit in (("rep:very", " very"), ("rep:a", " a"), ("rep:newline", "\n"), ("rep:ha", "ha"), ("rep:hash", "# "),
                       ("rep:dash", "-"), ("rep:zero", "0"), ("rep:hello", "Hello! "), ("rep:the", " the"),
                       ("rep:lt", "<"), ("rep:json", '{"ok":true}\n'), ("rep:hi_turn", None)):
        if unit is None:
            t = [USER] + tok(base, "hi") + [ASSISTANT, THINK_END] + tok(base, "Hello! How can I help you today?") + [1]
            docs.append((name, (t * (args.doc_tokens // len(t) + 1))[: args.doc_tokens]))
        else:
            docs.append((name, tok(base, unit * args.doc_tokens * 2)[: args.doc_tokens]))

    # One request a position: the text up to it, a cached prefix of the next one. (prompt_logprobs would score
    # every position in one request, but ranks 1,024 rows at a time and needs about 5.5 GiB for it.)
    def run(d):
        name, body = d
        ids = [BOS, USER] + body if not name.startswith("rep:hi_turn") else [BOS] + body
        rep, flat, near, n, last = name.startswith("rep:"), [], [], 0, None
        at = list(range(40, 140, 25)) + list(range(140, 700, 20 if rep else 80)) + list(range(700, len(ids), 330 if rep else 400))
        for d in at:
            if d >= len(ids):
                break
            dist = top(base, ids[: d + 1])
            s, p1 = overlap(dist, prior)
            n += 1
            if is_flat(dist, prior):
                flat.append((d, s, round(p1, 3)))
            elif s >= 4:
                near.append((d, s, round(p1, 3), dist[0][0]))
        return {"kind": "scan", "doc": name, "tokens": len(ids), "read": n, "first": at[0], "flat": flat, "near": near}
    with cf.ThreadPoolExecutor(args.streams) as ex:
        for r in ex.map(run, docs):
            out(r)


def repeat(base, out, args):
    """Chat replies to long repetitive messages: sglang PR 58929 says these still collapse past 256 and 384."""
    jobs = [(unit, n, think, seed) for unit in ("very ", "a ", "ha", "hello ", "\u4f60\u597d", "1 ", ". ") for n in (60, 200, 350, 450, 1200)
            for think in (False, True) for seed in range(args.seeds)]

    def run(j):
        unit, n, think, seed = j
        c = post(base, "/v1/chat/completions", {
            "model": MODEL, "messages": [{"role": "user", "content": unit * n}], "max_tokens": args.reply,
            "temperature": 0 if seed == 0 else 1.0, "seed": seed, "chat_template_kwargs": {"thinking": think}})
        m = c["choices"][0]["message"]
        return {"kind": "repeat", "unit": unit, "n": n, "think": think, "seed": seed, "id": c["id"],
                "prompt_tokens": c["usage"]["prompt_tokens"], "completion_tokens": c["usage"]["completion_tokens"],
                "sink": c["usage"].get("sink_rejection"),
                "text": (m.get("reasoning") or m.get("reasoning_content") or "") + "|" + (m.get("content") or "")}
    with cf.ThreadPoolExecutor(args.streams) as ex:
        for r in ex.map(run, jobs):
            out(r)


def live(base, out, args):
    asks = ["hi", "Hello", "ok", "Thanks!", "Say hi.", "How are you?", "Hey", "good morning"]
    sys_ids = tok(base, PROSE * 60)
    jobs = []
    for size in [int(x) for x in args.sizes.split(",")]:
        for a in asks:
            for seed in range(args.seeds):
                jobs.append((size, a, seed))
    
    def run(j):
        size, a, seed = j
        ids = [BOS] + sys_ids[:size] + [USER] + tok(base, a) + [ASSISTANT, THINK_END]
        c = post(base, "/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": args.reply, "temperature": 1.0,
                                           "seed": seed, "request_id": f"live-{size}-{asks.index(a)}-{seed}"})
        return {"kind": "live", "system": size, "ask": a, "seed": seed, "id": c["id"], "prompt_tokens": len(ids),
                "completion_tokens": c["usage"]["completion_tokens"], "sink": c["usage"].get("sink_rejection"),
                "text": c["choices"][0]["text"]}
    with cf.ThreadPoolExecutor(args.streams) as ex:
        for r in ex.map(run, jobs):
            out(r)


def ttft(base, out, args):
    ids0 = tok(base, PROSE * 60)
    for size in (200, 1000):
        for rep in range(args.seeds):
            for mt in ((1, 32) if rep % 2 else (32, 1)):
                ids = [BOS, USER] + tok(base, f"Run {size} {rep} {mt} {time.time()}. ") + ids0[:size] + [ASSISTANT, THINK_END]
                for warm in (False, True):
                    body = {"model": MODEL, "prompt": ids, "max_tokens": mt, "temperature": 0, "stream": True, "ignore_eos": True}
                    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                    t0 = time.perf_counter(); first = None
                    with urllib.request.urlopen(req, timeout=300) as r:
                        for line in r:
                            if line.startswith(b"data: {") and first is None:
                                first = time.perf_counter() - t0
                    out({"kind": "ttft", "size": size, "max_tokens": mt, "warm": warm, "ms": round(first * 1000, 1)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sweep", "edge", "answer", "scan", "repeat", "live", "ttft"))
    ap.add_argument("output")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--fillers", default="prose,code,chinese,numbers,very,a_x,newline,greetings")
    ap.add_argument("--prefixes", default="how_can,json")
    ap.add_argument("--distances", default="9,16,24,32,48,64,80,96,112,120,124,126,127,128,129,130,131,132,136,144,160,200,"
                                          "256,257,320,384,385,512,768,1024,2048,4096")
    ap.add_argument("--words", default="blue,red,the,one,and,data,ok,hello,0,very")
    ap.add_argument("--texts", nargs="*", default=[], help="edge: files whose text stands in for the repeated word")
    ap.add_argument("--dense", default="", help="edge: every distance of range start:stop:step instead of the default ones")
    ap.add_argument("--tails", default="", help="edge: hello, json or both")
    ap.add_argument("--have", nargs="*", default=[], help="sweep: outputs whose points are not measured again; answer: edge outputs to take the points from")
    ap.add_argument("--corpus", default=".")
    ap.add_argument("--docs", type=int, default=60)
    ap.add_argument("--doc-tokens", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--reply", type=int, default=48)
    ap.add_argument("--sizes", default="0,60,130,180,600")
    a = ap.parse_args()
    f = open(a.output, "w")

    def out(r):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
    t = time.time()
    globals()[a.mode](a.base, out, a)
    print(a.mode, "done in", round(time.time() - t), "s")
