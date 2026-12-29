"""usage: ahead.py URL CONTAINER OUT.json SECONDS [PEER]   In a checkout of the documents (docs/) and beside client.py. One engine with variants.patch.

The same prompts with 128 and no experts read ahead, each with the marks taken off in the stream and with the old reset of the L2 cache, and 128 with the limit
of the L2 cache kept, in the order 1 2 3 4 5 5 4 3 2 1, so each variant has two rounds. A round: one chunk (27,600 tokens), two (41,400) and five (138,400), 48
tokens each, then prose and code without a long prompt. A new round starts only if it fits into SECONDS. If there is time left, "128 any": the two long prompts once
more, with any missing expert read ahead in every chunk and not in the first one only.

With PEER, the ssh name of the second of two Sparks: one chunk of 8,000 and one of 14,000 tokens, 45,000 and 100,000, with 128, none, none and the old reset, and
128 of any missing expert in every chunk, in the order 1 2 3 4 4 3 2 1 1 2 3 4, after one round that is not counted.

With SET=more in the environment, for one Spark: how many experts to read ahead (128, 256, 384) and "small", reading ahead from 1,024 rows on without a plan. Prompts of
1,400, 2,900 and 7,000 tokens from other parts of the documents, one chunk and five, forwards and backwards, after one round that is not counted. COPY=1 adds "128 in place": the rows of a wave written without a copy, in a checkout that has
2026-12-29-copy-and-read-ahead; every other variant copies them."""
import glob, hashlib, json, os, subprocess, sys, time, urllib.request, uuid

URL, CONTAINER, OUT, SECONDS, PEER = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None
began = time.time()
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))["data"][0]["id"]
source = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
ASK = "Part 0. Say in a few sentences what this text is about.\n\n"
LONG = dict(half=23_200, one=40_600, three=131_000, seven=345_000) if PEER else {"one chunk": 80_000, "two": 120_000, "five": 480_000}
VARIANTS = ("128", "0", "0 reset", "128 any") if PEER else ("128", "0", "128 reset", "0 reset", "128 keep")
MORE = os.environ.get("SET") == "more"
if MORE:
    LONG, VARIANTS = {"one chunk": 80_000, "five": 480_000}, ("128", "256", "384", "128 small", "384 small", *(["128 in place"] if os.environ.get("COPY") else []))
VARIANTS += VARIANTS[::-1] + (VARIANTS if PEER else ())
PROMPTS = [*((f"{size // 1000}K characters", ASK + source[at:at + size], 48) for at, size in ((600_000, 4_100), (700_000, 8_400), (800_000, 20_300)) if MORE),
           *((name, ASK + source[:size], 48) for name, size in LONG.items()),
           ("prose", "Explain how tides form and why some coasts have two high tides a day while others have one.", 96),
           ("code", "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.", 96)]


def ask(text, n):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, ignore_eos=True, stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(thinking=False, enable_thinking=False), cache_salt=uuid.uuid4().hex)
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, times, words, usage = time.perf_counter(), [], "", {}
    with urllib.request.urlopen(request, timeout=900) as answer:
        for line in answer:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                if part := (choice.get("delta") or {}).get("content"):
                    times.append(time.perf_counter()); words += part
    return dict(prompt=usage["prompt_tokens"], first=round(times[0] - start, 3), rate=round((usage["completion_tokens"] - 1) / (times[-1] - times[0]), 2),
                parts=[round(t - times[0], 3) for t in times[1:]], answer=hashlib.sha256(words.encode()).hexdigest()[:12])


def switch(variant):
    copy = "in place" if "in place" in variant else "copied"
    subprocess.run(["docker", "exec", "-u", "0", CONTAINER, "sh", "-c", f"echo '{variant}' > /tmp/ahead; echo '{copy}' > /tmp/copy"], check=True)
    if PEER:
        subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", PEER, f"docker exec -u 0 {CONTAINER} sh -c \"echo '{variant}' > /tmp/ahead\""], check=True)


rounds, longest = [], 0
if PEER or MORE:  # the first prompts of an engine fill its slots
    switch(VARIANTS[0])
    print("not counted:", " | ".join(f"{name} {ask(text, n)['first']:.2f} s" for name, text, n in PROMPTS), flush=True)
for variant in VARIANTS:
    if time.time() - began + longest > SECONDS:
        print("no time for another round"); break
    switch(variant)
    start = time.time()
    got = {name: ask(text, n) for name, text, n in PROMPTS}
    longest = max(longest, time.time() - start)
    rounds.append(dict(variant=variant, at=time.strftime("%T", time.gmtime(start)), **got))
    json.dump(rounds, open(OUT, "w"), indent=1)
    print(f"{variant:12}", " | ".join(f"{name} {g['prompt']}: {g['first']:.2f} s, {g['rate']:.1f}/s {g['answer'][:6]}" for name, g in got.items()), flush=True)
if not PEER and not MORE and time.time() - began + 90 < SECONDS:
    switch("128 any")
    got = {name: ask(text, n) for name, text, n in PROMPTS if name in ("two", "five")}
    rounds.append(dict(variant="128 any", at=time.strftime("%T", time.gmtime()), **got))
    json.dump(rounds, open(OUT, "w"), indent=1)
    print("128 any   ", " | ".join(f"{name} {g['prompt']}: {g['first']:.2f} s, {g['answer'][:6]}" for name, g in got.items()), flush=True)
different = [name for name, _, _ in PROMPTS if len({r[name]["answer"] for r in rounds if name in r}) > 1]
print("answers:", "all the same" if not different else f"DIFFERENT for {different}")
switch("128")
