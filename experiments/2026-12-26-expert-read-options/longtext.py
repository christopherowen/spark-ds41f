"""Greedy answers after long prompts, each asked twice: do the arms write the same text?
usage: longtext.py URL OUT.json   (on the serving node; Sonar's checkout on PYTHONPATH for source_text)"""
import hashlib, json, sys, time, urllib.request, uuid
from sonar.matrix import source_text
URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["id"]
def ask(text):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=160, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); r = json.load(urllib.request.urlopen(req, timeout=900)); text = r["choices"][0]["message"]["content"]
    return dict(prompt=r["usage"]["prompt_tokens"], out=r["usage"]["completion_tokens"], s=round(time.perf_counter() - t0, 1), sha=hashlib.sha256(text.encode()).hexdigest()[:12], text=text)
res = []
for size, seed in ((9000, 1), (24000, 2), (48000, 3)):
    prompt = source_text(size, 8000 + seed) + "\n\nSummarise what the text above contains, in one paragraph."
    for rep in range(2):
        res.append(ask(prompt)); print(size, rep, {k: v for k, v in res[-1].items() if k != "text"}, repr(res[-1]["text"][:70]), flush=True); json.dump(res, open(OUT, "w"))
