#!/usr/bin/env python3
"""How often the detector fires in ordinary replies, as DeepSeek computes them (nothing blocked). quiet.py OUT.jsonl [TOKENS]"""
import concurrent.futures as cf, json, sys, time
import screen

ASKS = ["Explain how a tide table is made.", "Write a Python function that merges two sorted lists, with a docstring and tests.",
        "Give me a packing list for a week of sailing in October.", "Summarise the causes of the First World War in five points.",
        "Write a short story about a lighthouse keeper who finds a radio.", "Return a JSON array of ten European capitals with their populations.",
        "解释一下潮汐是怎么形成的。", "Schreibe eine höfliche Absage für ein Vorstellungsgespräch.", "Prove that the square root of 2 is irrational.",
        "Write a bash script that backs up a folder and keeps the last 7 copies.", "Compare TCP and UDP in a table.", "What is 17 * 243? Show the steps."]
out, limit = open(sys.argv[1], "a"), int(sys.argv[2]) if len(sys.argv) > 2 else 400
screen.command(block={}, rows=[])


def one(job):
    q, thinking, temperature = job
    c = screen.post("/v1/chat/completions", {"model": screen.MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": limit, "seed": 1,
                    "temperature": temperature, "chat_template_kwargs": {"thinking": thinking}, "cache_salt": f"quiet{time.time_ns()}"})
    m = c["choices"][0]["message"]
    return {"kind": "quiet", "ask": q, "thinking": thinking, "temperature": temperature, "tokens": c["usage"]["completion_tokens"],
            "sink": c["usage"].get("sink_rejection") or {}, "text": m.get("content") or "", "reasoning": m.get("reasoning") or m.get("reasoning_content") or ""}


jobs = [(q, t, k) for t in (False, True) for k in (0, 1.0) for q in ASKS]
with cf.ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(one, jobs))
for r in rows:
    out.write(json.dumps(r, ensure_ascii=False) + "\n")
hit = [r for r in rows if any(r["sink"].values())]
print(f"{len(rows)} replies, {sum(r['tokens'] for r in rows)} tokens, flagged rows {sum(r['sink'].get('flagged_rows', 0) for r in rows)} in {len(hit)} replies")
for r in hit:
    print(r["thinking"], r["temperature"], r["ask"][:40], r["sink"], repr((r["reasoning"] + r["text"])[:90]))
