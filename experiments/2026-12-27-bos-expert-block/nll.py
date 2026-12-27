#!/usr/bin/env python3
"""How well each block list predicts real text: every token's log-probability over whole documents.
nll.py OUT.jsonl --lists F --only none,NAME,... --texts FILE... [--tokens 6000]; lists are compared with the first."""
import argparse, json, math, statistics as st, time
import screen

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--lists"); ap.add_argument("--only"); ap.add_argument("--texts", nargs="+")
ap.add_argument("--tokens", type=int, default=6000)
a = ap.parse_args()
lists, names, out, got = json.load(open(a.lists)), a.only.split(","), open(a.out, "a"), {}
docs = [(p.split("/")[-1], [screen.BOS] + screen.enc(open(p).read()[: a.tokens * 6])[: a.tokens]) for p in a.texts]
for name in names:
    screen.command(block=lists[name])
    start = time.time()
    for doc, ids in docs:
        c = screen.post("/v1/completions", {"model": screen.MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0,
                                           "cache_salt": f"nll-{name}"})
        p = c["choices"][0]["prompt_logprobs"]
        got[name, doc] = [d[str(t)]["logprob"] for d, t in zip(p[1:], ids[1:])]
        out.write(json.dumps({"kind": "nll", "list": name, "doc": doc, "tokens": len(ids) - 1, "mean": round(st.mean(got[name, doc]), 5),
                              "logprobs": [round(x, 4) for x in got[name, doc]]}) + "\n"); out.flush()
    allp = [x for d, _ in docs for x in got[name, d]]
    line = f"{name}: {len(allp)} tokens, mean log-probability {st.mean(allp):.4f}"
    if name != names[0]:
        # 100-token blocks: neighbouring tokens are not independent
        diff = [y - x for d, _ in docs for x, y in zip(got[names[0], d], got[name, d])]
        blocks = [st.mean(diff[i : i + 100]) for i in range(0, len(diff) - 99, 100)]
        line += f", change {st.mean(diff):+.5f} (se {st.stdev(blocks) / math.sqrt(len(blocks)):.5f}), moved by over 1 nat: {sum(abs(x) > 1 for x in diff)}"
        line += ", by document " + " ".join(f"{d}:{st.mean(y - x for x, y in zip(got[names[0], d], got[name, d])):+.4f}" for d, _ in docs)
    print(line, f"[{time.time() - start:.0f} s]", flush=True)
