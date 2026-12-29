"""usage: both.py URL CONTAINER OUT.json SECONDS   In a checkout of the documents (docs/). One engine with variants.patch and copied.patch.

Five states: 128 or no experts read ahead, each with the rows of a wave written through the old copy or in place, and with 128 also "once": in place, and the scratch without
the plan's output, so that fewer slots are lent. The order is forwards, then backwards, so each state has two rounds. A round: two chunks (41,400 tokens) and five (138,400),
48 tokens each. The first round after the start is not counted. A new round starts only if it fits into SECONDS."""
import glob, hashlib, json, subprocess, sys, time, urllib.request, uuid

URL, CONTAINER, OUT, SECONDS = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
began = time.time()
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))["data"][0]["id"]
source = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
ASK = "Part 0. Say in a few sentences what this text is about.\n\n"
PROMPTS = [("two", ASK + source[:120_000], 48), ("five", ASK + source[:480_000], 48)]
STATES = [("0", "copied"), ("0", "in place"), ("128", "copied"), ("128", "in place"), ("128", "once")]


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
for number, (ahead, copy) in enumerate([STATES[-1], *STATES, *STATES[::-1]]):
    if time.time() - began + longest > SECONDS:
        print("no time for another round"); break
    subprocess.run(["docker", "exec", "-u", "0", CONTAINER, "sh", "-c", f"echo '{ahead}' > /tmp/ahead; echo '{copy}' > /tmp/copy"], check=True)
    start = time.time()
    got = {name: ask(text, n) for name, text, n in PROMPTS}
    longest = max(longest, time.time() - start)
    rounds.append(dict(ahead=ahead, copy=copy, counted=number > 0, at=time.strftime("%T", time.gmtime(start)), **got))
    json.dump(rounds, open(OUT, "w"), indent=1)
    print(f"{ahead:>3} ahead, {copy:8}{'' if number else ' (not counted)'}", " | ".join(f"{name} {g['prompt']}: {g['first']:.3f} s, {g['rate']:.1f}/s {g['answer'][:6]}" for name, g in got.items()), flush=True)

counted = [r for r in rounds if r["counted"]]
print("\nfirst token in s: each round, and the mean minus that of the state with neither change")
for name, _, _ in PROMPTS:
    first = {s: [r[name]["first"] for r in counted if (r["ahead"], r["copy"]) == s] for s in STATES}
    mean = {s: sum(v) / len(v) for s, v in first.items() if v}
    for s in mean:
        change = f"{mean[s] - mean[STATES[0]]:+7.3f}" if STATES[0] in mean else ""
        print(f"  {name:9} {s[0]:>3} ahead, {s[1]:8} " + " ".join(f"{x:7.3f}" for x in first[s]) + f"   mean {mean[s]:7.3f} {change}")
different = [name for name, _, _ in PROMPTS if len({r[name]["answer"] for r in rounds}) > 1]
print("answers:", "all the same" if not different else f"DIFFERENT for {different}")
