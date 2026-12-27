#!/usr/bin/env python3
"""The expert-block screen against one served engine (screen.json). Run on the node, from this folder.

find    the routes of the BOS row, of rows that collapse and of ordinary text, per layer (nothing blocked)
pick    the candidates: experts the BOS row uses that collapsed rows use too and ordinary rows hardly ever do
arms    the failing prompts of 2026-12-27-bos-distance under each block list in --lists
fresh   prompts the list was not chosen on
same    next-token distributions over ordinary text with the block against without
"""
import argparse, collections, concurrent.futures as cf, json, math, os, sys, time, urllib.request

BOS, USER, ASSISTANT, THINK_END, SYSTEM = 0, 128803, 128804, 128822, 128799
MODEL, BASE = "deepseek-v4.1-flash", "http://127.0.0.1:8000"
CONTROL = os.path.expanduser("~/spark-lab/agents/bos-expert-block/control")


def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def enc(text):
    return post("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False})["tokens"]


def command(**kw):
    n = time.time_ns()
    tmp = f"{CONTROL}/cmd.tmp"
    json.dump({"id": n, **kw}, open(tmp, "w"))
    os.replace(tmp, f"{CONTROL}/cmd.json")
    path = f"{CONTROL}/ack-{n}.json"
    for _ in range(1500):
        if os.path.exists(path):
            out = json.load(open(path))
            os.remove(path)
            assert "error" not in out, out
            return out
        time.sleep(0.02)
    raise TimeoutError(kw)


def top(ids, salt, n=20):
    """The next-token distribution; ``salt`` keeps one block list's saved prompts from another's."""
    c = post("/v1/completions", {"model": MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": n,
                                 "return_tokens_as_token_ids": True, "cache_salt": salt})
    assert c["usage"]["prompt_tokens"] == len(ids)
    return sorted(c["choices"][0]["logprobs"]["top_logprobs"][0].items(), key=lambda kv: -kv[1])


def flat(dist, prior):
    shared = len({k for k, _ in dist[:10]} & {k for k, _ in prior[:10]})
    return shared >= 5 and math.exp(dist[0][1]) < 0.5


def failing(paths):
    """The flat points of the distance record's edge test, as prompts."""
    tail = {"hello": [USER] + enc("hello") + [ASSISTANT, THINK_END] + enc("Hello! How can"),
            "json": [USER] + enc('Output {"ok":true}') + [ASSISTANT, THINK_END] + enc('{"ok":')}
    ref = [SYSTEM] + enc("Reference.")
    pts = sorted({(r["word"], r["tail"], r["distance"]) for p in paths for r in map(json.loads, open(p))
                  if r["kind"] == "edge" and r["flat"] and not r["lead"]})
    fill = {w: enc((" " + w) * 4200) for w in {p[0] for p in pts}}
    return [(f"{w}/{t}/{d}", [BOS] + ref + fill[w][: d - len(ref) - len(tail[t])] + tail[t]) for w, t, d in pts]


def greetings():
    turn = lambda q, a: [BOS, USER] + enc(q) + [ASSISTANT, THINK_END] + enc(a)
    out = []
    for q in ("hi", "hello", "Hello", "Hey", "How are you?", "你好"):
        for a in ("Hello! How can", "Hi! How can", "Hello! How may I", "你好！有什么"):
            out.append((f"greet/{q}/{a}", turn(q, a)))
    for q, a in (('Output {"ok":true}', '{"ok":'), ('Return exactly {"ok":true}.', '{"ok":'),
                 ('Output {"status":"done"}', '{"status":'), ('Output {"count":3}', '{"count":'), ("Count from 1 to 20.", "1, 2, 3, 4,")):
        out.append((f"short/{q}", turn(q, a)))
    return out


def find(args, out):
    command(block={})
    prior = top([BOS], "find")
    command(read=1)
    top([BOS], "find-bos")
    r = command(read=1)
    out({"kind": "bos", "routes": {k: v["bos"] or v["last"] for k, v in r.items()}, "rows": {k: v["rows"] for k, v in r.items()}})
    every = failing(args.points)
    for name, ids in greetings() + every[:: max(1, len(every) // 60)]:
        dist = top(ids, "find")
        r = command(read=1)
        out({"kind": "row", "name": name, "flat": flat(dist, prior), "p1": math.exp(dist[0][1]),
             "last_id": r["39"]["last_id"], "last": {k: v["last"] for k, v in r.items()}})
    for path in args.texts:
        ids = enc(open(path).read()[:60000])
        for i in range(0, min(len(ids), 12000), 1500):
            part = [BOS] + ids[i : i + 1499]
            top(part, "find")
            r = command(read=1)
            out({"kind": "text", "name": f"{os.path.basename(path)}:{i}", "rows": {k: v["rows"] for k, v in r.items()},
                 "counts": {k: v["counts"] for k, v in r.items()}})


def pick(args, out):
    rows = [json.loads(l) for p in args.points for l in open(p)]
    bos = next(r for r in rows if r["kind"] == "bos")["routes"]
    sunk = [r for r in rows if r["kind"] == "row" and r["flat"]]
    good = [r for r in rows if r["kind"] == "row" and not r["flat"]]
    use, total = collections.defaultdict(lambda: [0] * 384), collections.Counter()
    for r in rows:
        if r["kind"] == "text":
            for k, c in r["counts"].items():
                if c:
                    use[k] = [a + b for a, b in zip(use[k], c)]
                    total[k] += sum(c) / 6
    print(f"collapsed rows {len(sunk)}, short rows that did not {len(good)}, text rows a layer {min(total.values()):.0f}-{max(total.values()):.0f}")
    for k in sorted(bos, key=int):
        cells = []
        for e in bos[k]:
            s = sum(e in r["last"][k] for r in sunk) / max(1, len(sunk))
            g = sum(e in r["last"][k] for r in good) / max(1, len(good))
            t = use[k][e] / max(1, total[k])
            cells.append((e, s, g, t))
        cells.sort(key=lambda c: -c[1])
        print(k, " ".join(f"{e}:{s:.2f}/{g:.2f}/{t:.5f}" for e, s, g, t in cells))
        out({"kind": "layer", "layer": int(k), "experts": [dict(zip(("expert", "collapsed", "short", "text"), c)) for c in cells]})


def arms(args, out):
    prompts = greetings() + failing(args.points)[:: args.every]
    lists = json.load(open(args.lists))
    for name in args.only.split(",") if args.only else lists:
        command(block=lists[name])
        prior = top([BOS], name)
        with cf.ThreadPoolExecutor(args.streams) as ex:
            dists = list(ex.map(lambda p: top(p[1], name), prompts))
        for (p, _), d in zip(prompts, dists):
            out({"kind": "arm", "arm": name, "prompt": p, "flat": flat(d, prior), "p1": round(math.exp(d[0][1]), 4), "top": d[:3]})
        n = sum(flat(d, prior) for d in dists)
        print(f"{name}: {n} flat of {len(prompts)}", flush=True)


FRESH = [" apple", " river", " if", " of", " to", " is", " not", " yes", " x", " =", " (", "\n", ".", ",", " -", "的", "是", "。", " и", " の",
         " foo bar", " 1 2", "ab", " um"]


def fresh(args, out):
    """Prompts the list was not chosen on: other fillers, five other requests, random lengths to 3,000 tokens."""
    import random
    rng, prompts = random.Random(args.seed), []
    ref = [SYSTEM] + enc("Reference.")
    tails = [[USER] + enc(q) + [ASSISTANT, THINK_END] + enc(a) for q, a in (
        ('Output {"ok":true}', '{"ok":'), ('Return exactly {"status":"done"}.', '{"status":'), ('Output {"a":1,"b":2}', '{"a":1,"b":'),
        ("good morning", "Good morning! How can"), ("Repeat: red, green, blue", "red, green,"), ("你好", "你好！很高兴"))]
    for w in FRESH:
        ids = enc(w * 6000)
        for i in range(args.every):
            t = tails[(i + len(w)) % len(tails)]
            d = int(20 * (3000 / 20) ** rng.random())
            prompts.append((f"{w!r}/{i}/{d}", [BOS] + ref + ids[: max(0, d - len(ref) - len(t))] + t))
    lists = json.load(open(args.lists))
    for name in args.only.split(","):
        command(block=lists[name])
        prior, n = top([BOS], name), collections.Counter()
        with cf.ThreadPoolExecutor(args.streams) as ex:
            for (p, ids), d in zip(prompts, ex.map(lambda p: top(p[1], name), prompts)):
                f = flat(d, prior)
                n[f, len(ids) > 129] += 1
                out({"kind": "fresh", "arm": name, "prompt": p, "tokens": len(ids), "flat": f, "p1": round(math.exp(d[0][1]), 4), "top": d[:3]})
        print(f"{name}: {n[True, False]} flat of {n[True, False] + n[False, False]} up to 129 tokens, {n[True, True]} of {n[True, True] + n[False, True]} past", flush=True)


def same(args, out):
    """Ordinary text cut every --step tokens: each list in --only against the first, text by text so saved prefixes help."""
    lists = json.load(open(args.lists))
    texts = [(os.path.basename(p), enc(open(p).read()[:60000])) for p in args.texts]
    names, got = args.only.split(","), {}
    for name in names:
        command(block=lists[name.rstrip("+")])  # "none+" is a second run of "none"
        for doc, ids in texts:
            at = list(range(args.first, min(len(ids) - 1, args.last), args.step))
            with cf.ThreadPoolExecutor(args.streams) as ex:
                for n, d in zip(at, ex.map(lambda n: dict(top([BOS] + ids[:n], name)), at)):
                    got[name, doc, n] = (d, d.get(f"token_id:{ids[n]}"))
                    if name == names[0]:
                        continue
                    x, y = got[names[0], doc, n], got[name, doc, n]
                    kl = sum(math.exp(v) * (v - y[0].get(k, min(y[0].values()))) for k, v in x[0].items())
                    out({"kind": "same", "a": names[0], "b": name, "doc": doc, "at": n, "kl": round(kl, 6), "equal": x[0] == y[0],
                         "same_top": max(x[0], key=x[0].get) == max(y[0], key=y[0].get), "next_a": x[1], "next_b": y[1]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("find", "pick", "arms", "fresh", "same"))
    ap.add_argument("out")
    ap.add_argument("--points", nargs="*", default=[])
    ap.add_argument("--texts", nargs="*", default=[])
    ap.add_argument("--lists")
    ap.add_argument("--only", default="")
    ap.add_argument("--streams", type=int, default=3)
    ap.add_argument("--every", type=int, default=1, help="arms: every n-th failing prompt; fresh: prompts a filler")
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", type=int, default=40)
    ap.add_argument("--last", type=int, default=4000)
    args = ap.parse_args()
    t = time.time()
    with open(args.out, "a") as f:
        globals()[args.mode](args, lambda r: (f.write(json.dumps(r, ensure_ascii=False) + "\n"), f.flush()))
    print(f"{args.mode} done in {time.time() - t:.0f} s")
