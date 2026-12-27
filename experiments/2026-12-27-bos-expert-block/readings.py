#!/usr/bin/env python3
"""Both detector readings on rows that collapse and on ordinary rows (redo-probe.json). readings.py OUT.jsonl points|text [POINTS...]

points  the failing prompts, the short chats and close variants, one row each: the readings against the next-token distribution
text    number-heavy and ordinary replies: every word's readings with the distribution the engine drew it from
"""
import concurrent.futures as cf, json, math, os, sys, time
import chats, screen

ROWS = screen.CONTROL + "/rows.jsonl"
FIRST = ["hey", "Hey!", "yo", "hi there", "Hello!", "Hi!", "good morning", "ok", "thanks", "Thanks!", "sup", "hello?", "Hallo", "bonjour", "hola", "test"]
OPEN = ["Hey there! How can", "Hello! How can", "Hi there! How can", "Hey! How can", "Hey! What can", "Hello! How may I", "Hello! What can I", "You're welcome! Is there",
        "Great! What would you", "Good morning! How can", "Hello! How's your day going? Is there", "Hello! How's your day going? Anything I can"]
ASKS = ["Write a CSV of 30 rows with id, temperature (one decimal, some negative), humidity and pressure.", "Give a SQL schema for an invoicing system using NUMERIC(10, 2) and VARCHAR(255) columns, then 10 INSERT rows.",
        "List the hex colour codes of 40 named web colours.", "Print the 12 by 12 multiplication table.", "Write a Prometheus scrape config for 8 hosts and show 20 sample metric lines.",
        "Plan a 14-day trip through Japan, with Days 1-2, Days 3-4 and so on.", "Give a JSON array of 20 objects with lat, lon, elevation and a timestamp.", "List the seasons 2010-11 to 2023-24 with an invented champion for each.",
        "Write a 4 by 4 rotation matrix in numpy with numbers filled in, then its inverse.", "Show a git diff that changes ten numeric constants.", "Write an ASS subtitle file with 15 timed lines.",
        "Explain how a tide table is made, with a worked example in numbers.", "Write a Python function that merges two sorted lists, with tests.", "Write a short story about a lighthouse keeper who finds a radio.",
        "用表格列出十个城市的人口和面积。", "Write a bash script that backs up a folder and keeps the last 7 copies."]


def new_rows(at):
    with open(ROWS) as f:
        f.seek(at)
        return [json.loads(l) for l in f]


def signs(dist, prior):
    return {"p1": round(math.exp(dist[0][1]), 4), "shared": len({k for k, _ in dist[:10]} & {k for k, _ in prior[:10]}), "top": dist[:3]}


def main():
    out, mode, prior, salt = open(sys.argv[1], "a"), sys.argv[2], None, f"r{time.time_ns()}"
    prior = screen.top([0], salt)
    if mode == "points":
        prompts = [(f"fail/{k}", v) for k, v in screen.failing(sys.argv[3:])]
        tok = lambda q, s=None: screen.post("/tokenize", {"model": screen.MODEL, "messages": ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": q}],
                                                          "add_generation_prompt": True, "chat_template_kwargs": {"thinking": False}})["tokens"]
        with cf.ThreadPoolExecutor(8) as ex:
            heads = dict(zip(FIRST, ex.map(tok, FIRST))); tails = dict(zip(OPEN, ex.map(screen.enc, OPEN)))
            jobs = [(f"chat/{s}/{q}", s, q, a) for s in chats.SYSTEMS for q, a, _ in chats.CASES]
            prompts += [(n, ids + screen.enc(a)) for (n, s, q, a), ids in zip(jobs, ex.map(lambda j: tok(j[2], j[1]), jobs))]
        prompts += [(f"open/{q}/{a}", heads[q] + tails[a]) for q in FIRST for a in OPEN]
        rows = []
        for name, ids in prompts:
            at = os.path.getsize(ROWS); d = screen.top(ids, salt); r = new_rows(at)[-1]
            rows.append({"kind": "point", "name": name, "tokens": len(ids), "value": r["value"][0], "cos": r["cos"][0], "flag": r["flag"][0], **signs(d, prior)})
    else:
        at = os.path.getsize(ROWS)
        def ask(job):
            q, temp = job
            c = screen.post("/v1/chat/completions", {"model": screen.MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 300, "temperature": temp, "seed": 5, "logprobs": True,
                            "top_logprobs": 20, "return_token_ids": True, "return_tokens_as_token_ids": True, "chat_template_kwargs": {"thinking": False}, "cache_salt": salt + q[:8] + str(temp)})
            return q, temp, c["choices"][0]
        with cf.ThreadPoolExecutor(8) as ex:
            got = list(ex.map(ask, [(q, t) for t in (0, 1.0) for q in ASKS]))
        # each slot's rows in order: (the token the row reads, the token it samples, readings)
        slots = {}
        for r in new_rows(at):
            s = slots.setdefault(r["slot"], [])
            if r["outcome"] == 2:  # goes through again: its row sampled nothing
                s.append((r["tokens"][0], None, r["value"][0], r["cos"][0], r["flag"][0])); continue
            reads = r["tokens"][:-1] if r["dec"] else [None]
            s += [(a, b, v, c, f) for a, b, v, c, f in zip(reads, r["tokens"][1:] if r["dec"] else r["tokens"], r["value"], r["cos"], r["flag"])]
        rows, lost = [], 0
        for q, temp, c in got:
            ids, lps = c["token_ids"], c["logprobs"]["content"]
            hit = next(((s, i) for s in slots.values() for i in range(len(s)) if s[i][0] is None and [x[1] for x in s[i : i + len(ids) + 9] if x[1] is not None][: len(ids) - 1] == ids[:-1]), None)
            if hit is None:
                lost += 1; continue
            run = [x for x in hit[0][hit[1] : hit[1] + len(ids) + 9]]
            j = 0
            for a, b, v, cos, flag in run:
                if j >= len(ids): break
                if b is None:
                    rows.append({"kind": "redone", "ask": q[:40], "temp": temp, "at": j, "value": v, "cos": cos}); continue
                d = sorted(((t["token"], t["logprob"]) for t in lps[j]["top_logprobs"]), key=lambda kv: -kv[1])
                rows.append({"kind": "word", "ask": q[:40], "temp": temp, "at": j, "value": v, "cos": cos, "flag": flag, **signs(d, prior)}); j += 1
        print(f"{len(got)} replies, {sum(len(c['token_ids']) for _, _, c in got)} words, {lost} replies not matched")
    for r in rows: out.write(json.dumps(r, ensure_ascii=False) + "\n")
    fell = [r for r in rows if r["kind"] != "redone" and r["shared"] >= 5 and r["p1"] < 0.5]; fine = [r for r in rows if r["kind"] != "redone" and r["shared"] < 3]
    print(f"{len(rows)} rows: {len(fell)} fell, {sum(r['flag'] for r in fell)} of them flagged; {len(fine)} fine, {sum(r['flag'] for r in fine)} of them flagged")
    miss = [r for r in fell if not r["flag"]]
    if fell: print("fell: value", min(r["value"] for r in fell), "to", max(r["value"] for r in fell), "| missed:", sorted((r["value"], r["cos"], r["p1"], r["shared"]) for r in miss)[:40])
    for lo in (30000, 40000, 50000, 60000): 
        b = [r for r in fine if r["value"] >= lo]
        if b: print(f"fine at {lo}+: {len(b)} rows, highest cosine", max(r["cos"] for r in b), "top five by cosine", sorted(((r["cos"], r["value"], r["p1"], r["shared"]) for r in b), reverse=True)[:5])


main()
