"""One answer of 256 tokens at temperature 0 while trace.sh records: one.py URL OUT.json prose|code"""
import hashlib, json, sys, time, urllib.request, uuid

URL, OUT, KIND = sys.argv[1:4]
TEXT = dict(prose="Explain how glaciers shape valleys, and how one can tell afterwards that a glacier was there.",
            code="Write a complete Python implementation of a priority queue with decrease-key, using only the standard library, with type hints and tests.")[KIND]
model = json.loads(urllib.request.urlopen(URL + "/v1/models").read())["data"][0]["id"]
body = dict(model=model, messages=[dict(role="user", content=TEXT)], max_tokens=256, temperature=0, stream=True, ignore_eos=True,
            cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
t0, first, text = time.perf_counter(), None, ""
with urllib.request.urlopen(request, timeout=600) as answer:
    for line in answer:
        line = line.decode().strip()
        if line.startswith("data: {"):
            for choice in json.loads(line[6:])["choices"]:
                if piece := (choice.get("delta") or {}).get("content"):
                    first, text = first or time.perf_counter(), text + piece
end = time.perf_counter()
result = dict(kind=KIND, ttft=round(first - t0, 3), tps=round(255 / (end - first), 2), sha=hashlib.sha256(text.encode()).hexdigest()[:12])
json.dump(result, open(OUT, "w"))
print(result)
