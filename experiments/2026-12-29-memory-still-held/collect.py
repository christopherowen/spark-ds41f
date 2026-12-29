#!/usr/bin/env python3
"""The recorded answers in this repository at one commit: collect.py COMMIT OUT.json

Texts of 200 characters or more and lists of 32 token IDs or more from the JSON files under experiments/ and manifests/,
each once, with the file they come from. Input of token_rows.py; not committed, it is 1 MB of copies."""
import hashlib, json, subprocess, sys

COMMIT, OUT = sys.argv[1:3]
KEYS = ("text", "answer", "completion", "content", "output_text", "reasoning", "reasoning_content", "output", "response")
texts, ids, unread = {}, {}, 0


def walk(o, src):
    if isinstance(o, dict):
        t = o.get("tokens")
        if isinstance(t, list) and len(t) >= 32 and all(isinstance(x, int) for x in t):
            ids.setdefault(hashlib.md5(json.dumps(t).encode()).hexdigest(), (src, t))
        for k, v in o.items():
            if isinstance(v, str):
                if k in KEYS and len(v) >= 200: texts.setdefault(hashlib.md5(v.encode()).hexdigest(), (src, k, v))
            else: walk(v, src)
    elif isinstance(o, list):
        for v in o:
            if isinstance(v, (dict, list)): walk(v, src)


files = []
for line in subprocess.run(["git", "ls-tree", "-r", "-l", "-z", COMMIT, "experiments", "manifests"], capture_output=True, text=True, check=True).stdout.split("\0"):
    if line:
        meta, name = line.split("\t", 1); _, kind, blob, size = meta.split()
        if kind == "blob" and name.endswith((".json", ".jsonl")) and 200 < int(size) < 30_000_000: files.append((name, blob))
batch = subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
for name, blob in files:
    batch.stdin.write(blob.encode() + b"\n"); batch.stdin.flush()
    data = batch.stdout.read(int(batch.stdout.readline().split()[2])).decode("utf-8", "replace"); batch.stdout.read(1)
    try:
        if name.endswith(".json"): walk(json.loads(data), name)
        else:
            for l in data.splitlines():
                if l.strip().startswith("{"): walk(json.loads(l), name)
    except ValueError: unread += 1
json.dump(dict(texts=list(texts.values()), ids=list(ids.values())), open(OUT, "w"))
print(f"{len(texts)} texts, {len(ids)} lists of token IDs from {len(files)} files, {unread} not readable")
