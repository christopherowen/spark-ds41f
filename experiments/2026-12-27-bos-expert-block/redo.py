#!/usr/bin/env python3
"""DeepSeek's arithmetic everywhere, and only a collapsed row done again off the BOS experts. Needs screen.json (detector on).

prompts  every prompt once as DeepSeek computes it (flagged? flat?), then the flagged or flat ones with their last row alone
         kept off the experts
replies  greedy replies built token by token: ask; if the last row is flagged, ask again with that row (and the rows
         redone before it) kept off the experts; take the top token. Beside it the same reply without the redo.

redo.py prompts|replies OUT.jsonl LISTS NAME [--points FILE...] [--every N]
"""
import argparse, collections, concurrent.futures as cf, itertools, json, math, time
import screen
from chats import CASES, SYSTEMS  # noqa: the short chats

COPY = ['Output {"ok":true}', 'Return exactly {"ok":true}.', 'Reply with only this JSON: {"ok":true}', 'Output {"status":"done"}',
        'Output {"count":3}', "Output [1,2,3]", 'Output {"name":"Ann","age":30}', "Repeat exactly: a = b + 1"]
HELLO = ["hi", "hello", "Hello", "Hey", "How are you?", "你好"]
serial = itertools.count(time.time_ns())


def ask(ids):
    """Next-token distribution and whether the detector flagged the row that made it. A new salt: nothing is reused."""
    c = screen.post("/v1/completions", {"model": screen.MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": 20,
                                       "return_tokens_as_token_ids": True, "cache_salt": f"redo{next(serial)}"})
    assert not (c["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    d = sorted(c["choices"][0]["logprobs"]["top_logprobs"][0].items(), key=lambda kv: -kv[1])
    return d, bool((c["usage"].get("sink_rejection") or {}).get("flagged_prompt"))


def chat(system, ask_, answer=""):
    m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": ask_}]
    return screen.post("/tokenize", {"model": screen.MODEL, "messages": m, "add_generation_prompt": True,
                                     "chat_template_kwargs": {"thinking": False}})["tokens"] + (screen.enc(answer) if answer else [])


def text(ids):
    return screen.post("/detokenize", {"model": screen.MODEL, "tokens": ids})["prompt"] if ids else ""


def prompts(a, block, out):
    ps = [(n, i) for n, i in screen.failing(a.points)][:: a.every] + screen.greetings()
    ps += [(f"chat/{s}/{q}", chat(s, q, r)) for s in SYSTEMS for q, r, _ in CASES]
    screen.command(block={}, rows=[])
    prior, _ = ask([screen.BOS])
    n = collections.Counter()
    with cf.ThreadPoolExecutor(4) as ex:
        first = list(ex.map(lambda p: ask(p[1]), ps))
    for (name, ids), (d, flag) in zip(ps, first):
        bad = screen.flat(d, prior)
        r = {"kind": "prompt", "prompt": name, "tokens": len(ids), "flagged": flag, "flat": bad, "top": d[:3]}
        n["flagged" if flag else "not flagged", "flat" if bad else "not flat"] += 1
        if flag or bad:
            screen.command(block=block, rows=[len(ids) - 1])
            e, again = ask(ids)
            r.update(redo_flagged=again, redo_flat=screen.flat(e, prior), redo_top=e[:3], same_top=e[0][0] == d[0][0])
            n["redone, still flat"] += r["redo_flat"]; n["redone, still flagged"] += again; n["redone"] += 1
        out(r)
    print(dict(n), flush=True)


def reply(ids, block, redo, limit):
    ids, start, rows, steps = list(ids), len(ids), [], []
    while len(ids) - start < limit:
        screen.command(block=block, rows=rows)
        d, flag = ask(ids)
        if flag and redo:
            rows.append(len(ids) - 1)
            screen.command(block=block, rows=rows)
            before, (d, still) = d, ask(ids)
            steps.append({"at": len(ids) - start, "before": before[:3], "after": d[:3], "still_flagged": still})
        elif flag:
            steps.append({"at": len(ids) - start, "before": d[:3]})
        token = int(d[0][0].split(":")[1])
        if token == 1:
            break
        ids.append(token)
    return ids[start:], steps


def replies(a, block, out):
    flat = lambda t: "".join(t.split())
    for system in (None, "You are a helpful assistant.", "You are helpful.")[: a.systems]:
        for q in COPY + HELLO:
            ids = chat(system, q)
            plain, seen = reply(ids, block, False, a.limit)
            fixed, steps = reply(ids, block, True, a.limit) if seen else (plain, [])
            r = {"kind": "reply", "system": system, "ask": q, "plain": text(plain), "fixed": text(fixed), "flagged_plain": len(seen), "redone": steps}
            out(r); print(f"{str(system)[:16]:16} {q[:26]:26} flagged {len(seen):2} | {flat(r['plain'])[:44]!r} -> redone {len(steps)}: {r['fixed'][:60]!r}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prompts", "replies")); ap.add_argument("out"); ap.add_argument("lists"); ap.add_argument("name")
    ap.add_argument("--points", nargs="*", default=[]); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int, default=24); ap.add_argument("--systems", type=int, default=2)
    a = ap.parse_args()
    f = open(a.out, "a")
    out = lambda r: (f.write(json.dumps({"list": a.name, **r}, ensure_ascii=False) + "\n"), f.flush())
    globals()[a.mode](a, json.load(open(a.lists))[a.name], out)
