#!/usr/bin/env python3
"""First token, step time and replies at one stream. speed.py OUT.jsonl --arm LABEL [--lists F --list NAME]: sets that block list
first; without one it takes the engine as it is.

ttft     a new prompt, then the same prompt again (its prefix saved); time to the first streamed token
decode   one 200-token greedy reply per question; tokens a second after the first token the client got, and the whole
         reply's time from request to last token. Compare engines that hold the first token back with the second: the first
         leaves the held step out
replies  short greetings and exact-copy JSON requests, greedy and sampled: right or wrong, and sink events
"""
import argparse, json, statistics, time, urllib.request
import screen

ASKS = ["Explain how a tide table is made.", "Write a Python function that merges two sorted lists, with a docstring.",
        "Give me a packing list for a week of sailing in October.", "Summarise the causes of the First World War in five points."]
COPY = [('Output {"ok":true}', '{"ok":true}'), ('Return exactly {"ok":true}.', '{"ok":true}'),
        ('Reply with only this JSON: {"ok":true}', '{"ok":true}'), ('Output {"status":"done"}', '{"status":"done"}'),
        ('Output {"count":3}', '{"count":3}'), ("Output [1,2,3]", "[1,2,3]"), ('Output {"name":"Ann","age":30}', '{"name":"Ann","age":30}'),
        ("Repeat exactly: a = b + 1", "a=b+1")]
HELLO = ["hi", "hello", "Hello", "Hey", "How are you?", "你好"]


def stream(body):
    req = urllib.request.Request(screen.BASE + "/v1/completions", json.dumps({"model": screen.MODEL, "stream": True, "temperature": 0,
                                 "stream_options": {"include_usage": True}, **body}).encode(), {"Content-Type": "application/json"})
    start, times, text, usage = time.perf_counter(), [], "", None
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if d["choices"] and d["choices"][0]["text"]:
                times.append(time.perf_counter() - start)
                text += d["choices"][0]["text"]
    return times, text, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--lists"); ap.add_argument("--list"); ap.add_argument("--arm")
    ap.add_argument("--reps", type=int, default=12); ap.add_argument("--skip", default="")
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args()
    if a.lists:
        screen.command(block=json.load(open(a.lists))[a.list])
    f = open(a.out, "a")
    out = lambda r: (f.write(json.dumps({"arm": a.arm, "list": a.list, **r}, ensure_ascii=False) + "\n"), f.flush())
    salt = f"{a.arm}-{time.time()}"
    turn = lambda q: [screen.BOS, screen.USER] + screen.enc(q) + [screen.ASSISTANT, screen.THINK_END]
    if "ttft" not in a.skip:
        body = screen.enc(open(screen.__file__).read())[:900]
        for size in (30, 900):
            new, again = [], []
            for rep in range(a.reps + 2):
                ids = [screen.BOS, screen.USER] + screen.enc(f"Run {rep} of {salt}. ") + body[: size] + screen.enc(" Describe this in one line.") + [screen.ASSISTANT, screen.THINK_END]
                for kind, box in (("new", new), ("again", again)):
                    t, _, _ = stream({"prompt": ids, "max_tokens": 24, "ignore_eos": True, "cache_salt": salt})
                    if rep >= 2:  # the first two warm the experts this prompt reads
                        box.append(t[0] * 1000); out({"kind": "ttft", "size": len(ids), "prompt": kind, "ms": round(t[0] * 1000, 2)})
            print(f"{a.arm} prompt {len(ids)}: new {statistics.median(new):.1f} ms, again {statistics.median(again):.1f} ms", flush=True)
    if "decode" not in a.skip:
        rates, totals = [], []
        for rep in range(3):
            for q in ASKS:
                t, text, u = stream({"prompt": turn(q), "max_tokens": 200, "ignore_eos": True, "cache_salt": f"{salt}{rep}"})
                if rep:
                    rates.append((u["completion_tokens"] - 1) / (t[-1] - t[0])); out({"kind": "decode", "ask": q, "tok_s": round(rates[-1], 2), "text": text,
                                         "first_ms": round(t[0] * 1000, 1), "total_ms": round(t[-1] * 1000, 1)}); totals.append(t[-1])
        print(f"{a.arm} decode {statistics.median(rates):.2f} tok/s, range {min(rates):.1f}-{max(rates):.1f}; whole replies {sum(totals):.2f} s", flush=True)
    if "replies" not in a.skip:
        flat = lambda t: "".join(t.split()).replace("```json", "").replace("```", "")
        right = events = 0
        for system in (None, "You are a helpful assistant."):
            for q, want in COPY + [(h, None) for h in HELLO]:
                for seed in (0, 1, 2):
                    m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
                    c = screen.post("/v1/chat/completions", {"model": screen.MODEL, "messages": m, "max_tokens": 400 if a.thinking else 32, "seed": seed, "cache_salt": salt,
                                    "temperature": 1.0 if seed else 0, "chat_template_kwargs": {"thinking": a.thinking}})
                    text, sink = c["choices"][0]["message"]["content"] or "", c["usage"].get("sink_rejection") or {}
                    ok = flat(want) in flat(text) if want else None
                    right += bool(ok); events += any(sink.values())
                    out({"kind": "reply", "thinking": a.thinking, "tokens": c["usage"]["completion_tokens"], "system": bool(system), "ask": q, "seed": seed, "text": text, "right": ok, "sink": sink})
        print(f"{a.arm} replies: {right} of {len(COPY) * 6} copies right, sink events in {events} of {(len(COPY) + len(HELLO)) * 6}", flush=True)


main()
