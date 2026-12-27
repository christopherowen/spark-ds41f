#!/usr/bin/env python3
"""Short chats with many system prompts, cut where the collapse strikes. chats.py OUT.jsonl LISTS NAME[,NAME...] [routes]
Under each block list: is the expected next token still the likely one, and (routes) which BOS experts did the last row use."""
import collections, json, math, sys
import screen

SYSTEMS = [None, "You are a helpful assistant.", "You are helpful.", "Be brief.", "You are a careful assistant for a small harbour office.",
           "Answer in plain English.", "You are Claude's friend, a pirate.", "Reply politely and never use emoji.", "You are a JSON API.",
           "你是一个有用的助手。", "Today is 2026-12-27.", "You are an expert Python programmer. Write clean code."]
CASES = [("hi", "Hello! How can", " I"), ("Hello", "Hello! How can", " I"), ("Hey", "Hey there! How can", " I"), ("hello", "Hi there! How can", " I"),
         ('Output {"ok":true}', '{"ok":', "true"), ('Return exactly {"ok":true}.', '{"ok":', "true"), ('Output {"count":3}', '{"count":', "3"),
         ('Output {"status":"done"}', '{"status":', '"')]


def main():
    out, lists, names = open(sys.argv[1], "a"), json.load(open(sys.argv[2])), sys.argv[3].split(",")
    routes = len(sys.argv) > 4
    prompts = []
    for s in SYSTEMS:
        for q, a, want in CASES:
            m = ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": q}]
            ids = screen.post("/tokenize", {"model": screen.MODEL, "messages": m, "add_generation_prompt": True, "chat_template_kwargs": {"thinking": False}})["tokens"]
            prompts.append((s, q, ids + screen.enc(a), screen.enc(want)[0]))
    bos = next(r for r in map(json.loads, open("find.jsonl")) if r["kind"] == "bos")["routes"]
    for name in names:
        screen.command(block=lists[name])
        prior = screen.top([0], "t" + name)
        if routes: screen.command(read=1)
        bad, rows = [], []
        for s, q, ids, want in prompts:
            d = screen.top(ids, "t" + name); p = math.exp(dict(d).get(f"token_id:{want}", -99))
            shared = len({k for k, _ in d[:10]} & {k for k, _ in prior[:10]})
            r = {"kind": "trace", "list": name, "system": s, "ask": q, "tokens": len(ids), "want_p": round(p, 4), "shared": shared, "top": d[:3]}
            if routes: r["last"] = {k: v["last"] for k, v in screen.command(read=1).items()}
            rows.append(r); out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
        # a JSON value may also start after a space: {"status": "done"}
        sunk = [r for r in rows if r["shared"] >= 5]; weak = [r for r in rows if r["want_p"] < 0.5]
        print(f"{name}: BOS-like {len(sunk)} of {len(rows)}, expected token under half {len(weak)}", collections.Counter(str(r["system"])[:22] for r in sunk).most_common(4), flush=True)
        if routes and sunk:
            ok = [r for r in rows if r["shared"] < 3]
            for k in sorted(bos, key=int):
                c = [(e, round(sum(e in r["last"][k] for r in sunk) / len(sunk), 2), round(sum(e in r["last"][k] for r in ok) / max(1, len(ok)), 2)) for e in bos[k]]
                c = [x for x in c if x[1] >= 0.3 and x[1] - x[2] > 0.2]
                if c: print("  layer", k, c)


if __name__ == "__main__":
    main()
