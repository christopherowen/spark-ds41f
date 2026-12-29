"""usage: client.py URL OUT.json ON FOUR.json    Requests that write a given text again with changes, temperature 0, while the file ON is there: the engine then keeps the drafter's drafts and chances of every step.

FOUR.json: `four.py texts FOUR.json` of 2026-12-29-back-to-the-copy, made on the machine that ran the side-by-side, so the two requests with a change that repeats are its exact ones. The others are files of
this node's Python: changes that differ from spot to spot, as a coding agent makes them, as a whole file and as edit blocks. Then two and four of all these at once. At the end two answers without anything to copy."""
import hashlib, json, os, sys, time, urllib.request, uuid
from concurrent.futures import ThreadPoolExecutor
URL, OUT, ON, FOUR = sys.argv[1].rstrip("/"), *sys.argv[2:5]
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]; result = []
def ask(name, question, n=1600, at_once=1):
    body = dict(model=MODEL, messages=[dict(role="user", content=question)], max_tokens=n, temperature=0, stream=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s: last = time.perf_counter(); first = first or last; text += s
    result.append(dict(name=name, at_once=at_once, started=t0, first=first, ended=last, prompt=usage["prompt_tokens"], out=usage["completion_tokens"], tps=round((usage["completion_tokens"] - 1) / (last - first), 2), sha=hashlib.sha256(text.encode()).hexdigest()[:12], text=text))
    print(name, at_once, usage["completion_tokens"], result[-1]["tps"], result[-1]["sha"], flush=True)
lib = os.path.dirname(json.__file__)
def file(name, first, last): return "\n".join(open(f"{lib}/../{name}", encoding="utf-8").read().split("\n")[first:last]).strip("\n") + "\n"
code = lambda what, text: f"{what} Return the whole file in one code block and write nothing else.\n\n```python\n{text}```"
blocks = lambda what, text: f"{what} Answer only with edit blocks, one for each place: the exact old lines between <<<<<<< and =======, then the new lines up to >>>>>>>.\n\n```python\n{text}```"
four = {d["name"]: d["prompt"] for d in json.load(open(FOUR))}
Q = [("edit-code", four["edit-code"]), ("edit-prose", four["edit-prose"]),
     ("types", code("Add type hints to every function's arguments and return value. Change nothing else.", file("textwrap.py", 380, 500))),
     ("docstrings", code("Give every function and method that has no docstring one of a single line, and correct nothing else.", file("queue.py", 28, 150))),
     ("f-strings", code("Replace every % formatting and every str.format by an f-string, and write 'is None' tests as they are. Change nothing else.", file("calendar.py", 30, 170))),
     ("three changes", code("Make three changes: let `put` raise ValueError for a negative timeout before it takes the lock, count all items ever put in a new attribute `total_put`, and rename the attribute `maxsize` to `limit`.", file("queue.py", 28, 150))),
     ("past tense", "Rewrite the following text in the past tense. Change nothing else and write nothing else.\n\n" + four["copy-prose"].split("\n\n", 1)[1]),
     ("edit blocks", blocks("Let every method that takes a timeout also accept None as 'wait for ever' with a comment that says so, and make `qsize` return 0 after `shutdown`.", file("queue.py", 28, 240))),
     ("copy-code", four["copy-code"])]
fresh = [("prose", "Explain in about 300 words why the sky is blue at noon and red in the evening."), ("code", "Write a Python class for a least-recently-used cache with a time limit for each entry, and three tests for it.")]
if __name__ == "__main__":
    ask("warm-up", "Count from one to thirty.", 48); open(ON, "w").close()
    try:
        for n, q in Q: ask(n, q)
        with ThreadPoolExecutor(2) as pool: list(pool.map(lambda x: ask(x[0], x[1], at_once=2), Q[:4]))
        with ThreadPoolExecutor(4) as pool: list(pool.map(lambda x: ask(x[0], x[1], at_once=4), Q[:8]))
        for n, q in fresh: ask(n, q, 400)
    finally: os.remove(ON); json.dump(result, open(OUT, "w"), indent=1)
