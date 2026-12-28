#!/usr/bin/env python3
"""Does the benchmark's "not repeatable" come from the answers or from its hash?

    bench_hash.py URL OUT.json [--times 6]

Sends the benchmark's prose-c1 and code-c1 requests (Sonar d430736e, sonar/matrix.py: the same body) and hashes each
answer in three ways: as the benchmark does (every piece of every chunk, joined in the order it came), the text of
one field alone, and the token ids of a second request that asks for them.
"""
import argparse, collections, hashlib, json, urllib.request
from repeat import MODEL, sha

QUESTIONS = json.load(open(__file__.replace("bench_hash.py", "solo_prompts.json")))
FIELDS = ("reasoning_content", "reasoning", "content")


def ask(url, text, **more):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=256, temperature=0.0, seed=42,
                stream=True, stream_options=dict(include_usage=True), **more)
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    digest, parts, chunks, tokens = hashlib.sha256(), collections.defaultdict(list), [], []
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            for choice in json.loads(line[6:]).get("choices") or []:
                delta = choice.get("delta") or {}
                pieces = [delta.get(f) for f in FIELDS]
                joined = "".join(p for p in pieces if isinstance(p, str))
                tokens += choice.get("token_ids") or []
                if joined:
                    digest.update(joined.encode())
                    for f, p in zip(FIELDS, pieces):
                        if p: parts[f].append(p)
                    chunks.append(len(joined))
    text = "".join(parts["reasoning"] or parts["reasoning_content"]) + "".join(parts["content"])
    return dict(benchmark=digest.hexdigest()[:8], text=hashlib.sha256(text.encode()).hexdigest()[:8], chars=sum(chunks),
                chunks=len(chunks), both_fields_equal="".join(parts["reasoning"]) == "".join(parts["reasoning_content"]), tokens=sha(tokens) if tokens else None)


p = argparse.ArgumentParser()
p.add_argument("url"); p.add_argument("out"); p.add_argument("--times", type=int, default=6)
a = p.parse_args()
log = {}
for name, text in QUESTIONS.items():
    got = log[name] = [ask(a.url, text) for _ in range(a.times)]
    got.append(ask(a.url, text, return_token_ids=True))
    for g in got: print(name, g, flush=True)
    print(name, "different by the benchmark's hash:", len({g["benchmark"] for g in got[:-1]}), "by the text:", len({g["text"] for g in got}), flush=True)
json.dump(log, open(a.out, "w"), indent=1)
