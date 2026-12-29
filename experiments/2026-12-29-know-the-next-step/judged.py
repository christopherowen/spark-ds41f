"""usage: judged.py URL OUT.json UNTIL    Answers that are only judged on, never fitted on: three answers twice, to show that the recorder's draft row without experts changes nothing; five languages with prose and commented code, two conversations of three turns, two answers after about 30,000 tokens, one after about 100,000,
then four requests at once (the recorder keeps only the routes of those). In this order, so that a short end leaves the most useful part. No request starts after UNTIL (seconds since 1970). Runs on the serving node; the long texts are files of this checkout."""
import hashlib, json, os, sys, threading, time, urllib.request, uuid
URL, OUT, UNTIL = sys.argv[1].rstrip("/"), sys.argv[2], float(sys.argv[3])
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]
result, lock = dict(started=time.strftime("%FT%TZ", time.gmtime()), requests=[]), threading.Lock()
def ask(name, messages, n, salt=None):
    if time.time() > UNTIL: return None
    body = dict(model=MODEL, messages=messages, max_tokens=n, temperature=0, ignore_eos=True, stream=True, stream_options={"include_usage": True}, cache_salt=salt or uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s: last = time.perf_counter(); first = first or last; text += s
    if "completion_tokens" not in usage or first is None: print(name, "ended early", flush=True); return None
    g = dict(name=name, question=messages[-1]["content"][-200:], started=t0, ttft=round(first - t0, 3), tps=round((usage["completion_tokens"] - 1) / max(1e-3, last - first), 2), prompt=usage["prompt_tokens"], out=usage["completion_tokens"], sha=hashlib.sha256(text.encode()).hexdigest()[:12], text=text)
    with lock: result["requests"].append(g); result["requests"].sort(key=lambda a: a["started"]); json.dump(result, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(name, g["ttft"], g["tps"], g["prompt"], g["sha"], flush=True); return text
user = lambda s: [dict(role="user", content=s)]
LANGUAGES = [("german prose", "Erkläre in einem längeren Absatz, warum der Rhein für Handel und Städtebau in Europa so wichtig wurde."),
             ("german code", "Schreibe eine Python-Klasse für ein einfaches Bankkonto mit Einzahlung, Auszahlung und Kontoauszug. Alle Kommentare und Docstrings auf Deutsch."),
             ("french prose", "Décris la vie quotidienne dans un village de montagne en hiver, en plusieurs paragraphes."),
             ("french code", "Écris une fonction JavaScript qui valide un formulaire d'inscription et renvoie la liste des erreurs. Commente chaque étape en français."),
             ("spanish prose", "Explica a un estudiante de secundaria cómo funciona la fotosíntesis y por qué es importante para el clima."),
             ("spanish code", "Escribe en Go un programa que lea un archivo CSV y calcule el promedio de cada columna. Comentarios en español."),
             ("chinese prose", "请介绍一下苏州园林的历史和设计特点，写成一篇短文。"),
             ("chinese code", "用 Python 写一个线程安全的 LRU 缓存类，并用中文注释说明每个方法的作用。"),
             ("japanese prose", "日本の鉄道が時間に正確な理由を、歴史と運行の仕組みの両面から説明してください。"),
             ("japanese code", "TypeScript で、指定した回数だけ再試行する非同期関数を書いてください。コメントは日本語でお願いします。")]
WHOLE = os.path.join(ROOT, "cache/route-log/whole"); open(WHOLE, "w").close(); before = {name: ask("whole " + name, user(q), 64) for name, q in LANGUAGES[:3]}; os.remove(WHOLE)  # the draft row that is never kept runs whole here, and without experts from now on
for name, q in LANGUAGES:
    a = ask(name, user(q), 96)
    if before.get(name): same = a is not None and a.startswith(before[name].rstrip("\ufffd")); print("same answer:", name, same, flush=True); result.setdefault("same", {})[name] = same
TALKS = [("talk prose", ["I am planning a week in Scotland in October without a car. What should I keep in mind?", "Make it a day by day plan with train connections, but only three places to sleep.", "It might rain all week. Change the plan so that every day has something indoors."]),
         ("talk code", ["Write a small Flask app with one endpoint that stores a note and one that lists all notes.", "Add a SQLite database instead of the list in memory, and keep the endpoints the same.", "Now add tests with pytest for both endpoints, including an empty note."])]
for name, turns in TALKS:
    m, salt = [], uuid.uuid4().hex
    for i, q in enumerate(turns):
        m.append(dict(role="user", content=q)); a = ask(f"{name} {i + 1}", m, 80, salt)
        if a is None: break
        m.append(dict(role="assistant", content=a))
def text(paths, size):
    s = "\n\n".join(open(os.path.join(ROOT, p), encoding="utf-8").read() for p in paths); return s[:size]
DOCS = [f"docs/{n}.md" for n in ("setup", "current-state", "release-benchmark", "lab", "benchmarks", "doctor", "recovery", "fundamentals", "switchless-topology", "testing", "methodology", "training")]
have = [p for p in DOCS if os.path.exists(os.path.join(ROOT, p))]; pool = "packages/spark_ds41/spark_ds41/expert_slots/cache.py"
ask("long prose", user(text(have, 105000) + "\n\nSummarise for a new colleague, in flowing prose, how a deployment is started and what can go wrong."), 96)
ask("long code", user(text([pool], 115000) + "\n\nWrite a pytest unit test for the part of this file that chooses which experts leave the slots."), 96)
ask("very long prose", user(text(have + [pool], 370000) + "\n\nExplain in flowing prose what the most important safety rules in these texts are and why they exist."), 96)
FOUR = [("four prose 1", "Describe how a lighthouse keeper's day looked in 1880."), ("four code 1", "Write a Python function that merges overlapping intervals, with a short docstring."), ("four prose 2", "Explain why bread dough needs time to rest."), ("four code 2", "Write a Rust function that counts the words of a file in parallel.")]
threads = [threading.Thread(target=ask, args=(n, user(q), 64)) for n, q in FOUR]
for t in threads: t.start(); time.sleep(.05)
for t in threads: t.join()
print("ok", len(result["requests"]))
