#!/usr/bin/env python3
"""Real replies to every prompt that can collapse, on the engine as it is: how many words were drawn from a collapsed row?
replies.py OUT.jsonl --arm LABEL [--points FILES...] [--tokens N]

A word is collapsed if its row's distribution is the BOS's own: 5 or more of the top 10 shared, and a best guess under 50%.
Prompts: the questions behind the failing points (their filler and distance, without the reply's start), the short chats, and
greetings, each with thinking off and on for the short ones, greedy and at temperature 1."""
import argparse, concurrent.futures as cf, json, math, time
import chats, screen
from readings_prompts import FIRST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--arm"); ap.add_argument("--points", nargs="*", default=[]); ap.add_argument("--tokens", type=int, default=16)
    a = ap.parse_args()
    salt = f"replies{time.time_ns()}"
    prior = {k for k, _ in screen.top([0], salt)[:10]}
    jobs, seen = [], set()
    for name, ids in screen.failing(a.points):
        head = ids[: len(ids) - ids[::-1].index(screen.THINK_END)]
        if tuple(head) not in seen:
            seen.add(tuple(head)); jobs += [(f"far/{name}", {"prompt": head}, t) for t in (0, 1.0)]
    for s in chats.SYSTEMS:
        for q in dict.fromkeys([q for q, _, _ in chats.CASES] + (FIRST if s is None else [])):
            m = ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": q}]
            jobs += [(f"chat/{s}/{q}/{think}", {"messages": m, "chat_template_kwargs": {"thinking": think}}, t) for think in (False, True) for t in (0, 1.0)]

    def ask(job):
        name, body, t = job
        chat = "messages" in body
        n = 64 if chat and body["chat_template_kwargs"]["thinking"] else a.tokens
        c = screen.post("/v1/chat/completions" if chat else "/v1/completions", {"model": screen.MODEL, **body, "max_tokens": n, "temperature": t, "seed": 7, "cache_salt": salt,
                        "return_tokens_as_token_ids": True, **({"logprobs": True, "top_logprobs": 10} if chat else {"logprobs": 10})})
        x, sink = c["choices"][0], c["usage"].get("sink_rejection") or {}
        if chat:
            tops = [{e["token"]: e["logprob"] for e in w["top_logprobs"]} for w in x["logprobs"]["content"]]
            text = (x["message"].get("reasoning") or x["message"].get("reasoning_content") or "") + "|" + (x["message"].get("content") or "")
        else:
            tops, text = x["logprobs"]["top_logprobs"], x["text"]
        best = [sorted(d.items(), key=lambda kv: -kv[1])[:10] for d in tops]
        fell = [i for i, d in enumerate(best) if len({k for k, _ in d} & prior) >= 5 and math.exp(d[0][1]) < 0.5]
        return {"kind": "words", "arm": a.arm, "name": name, "temperature": t, "tokens": c["usage"]["completion_tokens"], "words": len(best), "fell": fell, "sink": sink, "text": text}

    with cf.ThreadPoolExecutor(8) as ex, open(a.out, "a") as f:
        rows = []
        for r in ex.map(ask, jobs):
            rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
    add = lambda k: sum(r["sink"].get(k, 0) for r in rows)
    print(f"{a.arm}: {len(rows)} replies, {sum(r['words'] for r in rows)} words, {sum(len(r['fell']) for r in rows)} drawn from a collapsed row, in {sum(bool(r['fell']) for r in rows)} replies; "
          f"flagged {add('flagged_draft_zero')} + {add('flagged_drafter')} drafted, prompt {add('flagged_prompt')}, done again {add('draft_zero_rejections') + add('draft_cuts')}, still sunk {add('fallthroughs')}; "
          f"{sum(r['words'] != r['tokens'] for r in rows)} with a word count off", flush=True)
    for r in rows:
        if r["fell"]: print("  fell", r["name"][:70], r["temperature"], r["fell"], repr(r["text"][:80]), r["sink"].get("flagged_prompt"))


main()
