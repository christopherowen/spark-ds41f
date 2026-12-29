"""usage: ahead.py URL CONTAINER OUT.json SECONDS   In a checkout of the documents (docs/) and beside client.py. One engine with variants.patch.

The same prompts with 128 and no experts read ahead, each with the marks taken off in the stream and with the old reset of the L2 cache, and 128 with the limit
of the L2 cache kept, in the order 1 2 3 4 5 5 4 3 2 1, so each variant has two rounds. A round: one chunk (27,600 tokens), two (41,400) and five (138,400), 48
tokens each, then prose and code without a long prompt. A new round starts only if it fits into SECONDS. If there is time left, "128 any": the two long prompts once
more, with any missing expert read ahead in every chunk and not in the first one only."""
import glob, hashlib, json, subprocess, sys, time, urllib.request, uuid

URL, CONTAINER, OUT, SECONDS = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
began = time.time()
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))["data"][0]["id"]
source = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
ASK = "Part 0. Say in a few sentences what this text is about.\n\n"
PROMPTS = [("one chunk", ASK + source[:80_000], 48), ("two", ASK + source[:120_000], 48), ("five", ASK + source[:480_000], 48),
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
                answer=hashlib.sha256(words.encode()).hexdigest()[:12])


rounds, longest = [], 0
for variant in ("128", "0", "128 reset", "0 reset", "128 keep", "128 keep", "0 reset", "128 reset", "0", "128"):
    if time.time() - began + longest > SECONDS:
        print("no time for another round"); break
    subprocess.run(["docker", "exec", "-u", "0", CONTAINER, "sh", "-c", f"echo '{variant}' > /tmp/ahead"], check=True)
    start = time.time()
    got = {name: ask(text, n) for name, text, n in PROMPTS}
    longest = max(longest, time.time() - start)
    rounds.append(dict(variant=variant, at=time.strftime("%T", time.gmtime(start)), **got))
    json.dump(rounds, open(OUT, "w"), indent=1)
    print(f"{variant:10}", " | ".join(f"{name} {g['prompt']}: {g['first']:.2f} s, {g['rate']:.1f}/s {g['answer'][:6]}" for name, g in got.items()), flush=True)
if time.time() - began + 90 < SECONDS:
    subprocess.run(["docker", "exec", "-u", "0", CONTAINER, "sh", "-c", "echo '128 any' > /tmp/ahead"], check=True)
    got = {name: ask(text, n) for name, text, n in PROMPTS if name in ("two", "five")}
    rounds.append(dict(variant="128 any", at=time.strftime("%T", time.gmtime()), **got))
    json.dump(rounds, open(OUT, "w"), indent=1)
    print("128 any   ", " | ".join(f"{name} {g['prompt']}: {g['first']:.2f} s, {g['answer'][:6]}" for name, g in got.items()), flush=True)
different = [name for name, _, _ in PROMPTS if len({r[name]["answer"] for r in rounds if name in r}) > 1]
print("answers:", "all the same" if not different else f"DIFFERENT for {different}")
