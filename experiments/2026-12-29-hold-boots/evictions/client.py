"""usage: client.py URL OUT.json   For record.sh: what the hold of the step before could save. About three minutes: eight questions with code that no other list of ours has,
two pairs of texts to copy, four such texts. The same texts to copy as in the boots (../client.py). Temperature 0, no answer is reused."""
import json, pathlib, random, sys, sysconfig, threading, time, urllib.request, uuid
URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]; MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))["data"][0]["id"]
NEW = ["Write a Python module that merges overlapping calendar events in several time zones, with tests.",
       "Write a Rust function that parses a simplified TOML file into nested maps, with error positions.",
       "Write a TypeScript React hook that keeps a list in sync with a server over a WebSocket and reconnects.",
       "Write a SQL schema and queries for a library that lends books, with holds, fines and overdue reports.",
       "Write a Go program that downloads many URLs at once with a limit per host and a progress line.",
       "Write a C program that reads a WAV file and prints the loudest frequency of each second, with its own FFT.",
       "Write a Bash script that rotates and compresses log files by size and age, safe to run twice at once.",
       "Write a Haskell parser and evaluator for arithmetic expressions with variables and helpful errors."]
files = sorted(p for p in pathlib.Path(sysconfig.get_paths()["stdlib"]).glob("*.py") if p.stat().st_size > 9000)


def repeat(seed):
    text = random.Random(seed).choice(files).read_text(encoding="utf-8", errors="replace")[:4000]
    return f"Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n{text}"


def ask(text, tokens):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=tokens, temperature=0, ignore_eos=True, stream=True, stream_options=dict(include_usage=True),
                cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); first = last = None; out = 0
    with urllib.request.urlopen(req, timeout=600) as answer:
        for raw in answer:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            e = json.loads(line[6:]); out = (e.get("usage") or {}).get("completion_tokens", out)
            if any((c.get("delta") or {}).get("content") for c in e.get("choices") or []): last = time.time(); first = first or last
    return dict(first=first, last=last, out=out)


groups = []
for name, texts, tokens in (("eight-code", NEW, 256), ("copy-two", [repeat(31), repeat(32)], 450), ("copy-two", [repeat(33), repeat(34)], 450), ("copy-four", [repeat(s) for s in (21, 22, 23, 24)], 400)):
    time.sleep(3); got = [None] * len(texts)
    def one(i): got[i] = ask(texts[i], tokens)
    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(texts))]; [t.start() for t in threads]; [t.join() for t in threads]
    rate = sum(r["out"] - 1 for r in got) / (max(r["last"] for r in got) - min(r["first"] for r in got)); groups.append(dict(name=name, tps=rate, requests=got))
    print(f"{time.strftime('%T', time.gmtime())} {name} {rate:.2f} tok/s, out {[r['out'] for r in got]}", flush=True); json.dump(dict(groups=groups), open(OUT, "w"), indent=1)
print("ok")
