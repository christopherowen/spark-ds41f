"""How often the saved-end gate's prompts give another answer, and how close the two best tokens are there.

usage: near.py URL OUT.json [TIMES]     (on the serving node)

The prompts of experiments/2026-12-24-saved-prompt-end/check.py at the lengths that failed on two Sparks,
each asked TIMES times cold, TIMES times again from the cache, and its next turn cold and from the cache.
check.py asks each once or a few times, so one run of it cannot tell a rate from chance.
"""
import collections, hashlib, importlib.util, json, pathlib, random, sys, time, urllib.request, uuid

# check.py is read from its own record.
spec = importlib.util.spec_from_file_location("check", pathlib.Path(__file__).resolve().parents[1] / "2026-12-24-saved-prompt-end/check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
URL, OUT, TIMES = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6
MODEL, LENGTHS = "deepseek-v4.1-flash", {64, 67, 257, 387}
sha = lambda tokens: hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:4]


def margins(prompt):
    """The gap in log probability between the two best tokens, for each token of a cold answer."""
    body = dict(model=MODEL, prompt=prompt, max_tokens=check.ANSWER, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex, logprobs=2)
    request = urllib.request.Request(f"{URL}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        top = json.load(response)["choices"][0]["logprobs"]["top_logprobs"]
    return [round(a - b, 4) for a, b in (sorted(t.values(), reverse=True)[:2] if len(t) > 1 else (0, -99) for t in top)]


rng, log = random.Random(20261224), []
lengths = [64, 65, 66, 67, 256, 257, 258, 259, 260, 261, 346, 387]  # in check.py's order: the prompts come from one generator
question = check.text_tokens(URL, MODEL, 12, rng)
for length in lengths:
    prompt = check.text_tokens(URL, MODEL, length, rng)
    if length not in LENGTHS:
        continue
    salt = uuid.uuid4().hex
    first = check.ask(URL, MODEL, prompt, salt)["tokens"]
    follow = prompt + first + question
    runs = {
        "cold": [check.ask(URL, MODEL, prompt, uuid.uuid4().hex)["tokens"] for _ in range(TIMES)],
        "repeat": [check.ask(URL, MODEL, prompt, salt)["tokens"] for _ in range(TIMES)],
        "next, cached": [check.ask(URL, MODEL, follow, salt)["tokens"] for _ in range(TIMES)],
        "next, cold": [check.ask(URL, MODEL, follow, uuid.uuid4().hex)["tokens"] for _ in range(TIMES)],
    }
    for name, answers in runs.items():
        counts = collections.Counter(map(sha, answers))
        usual = next(a for a in answers if sha(a) == counts.most_common(1)[0][0])
        parts = sorted({next((i for i, (x, y) in enumerate(zip(a, usual)) if x != y), min(len(a), len(usual))) for a in answers if a != usual})
        gap = margins(prompt if name in ("cold", "repeat") else follow)
        print(f"{length:4} {name:13} {dict(counts)}", *(f"| parts at token {i}, gap there {gap[i] if i < len(gap) else '-'}" for i in parts), flush=True)
        log.append(dict(length=length, case=name, answers=answers, gaps=gap))
    json.dump(log, open(OUT, "w"))
print("done", time.strftime("%T"))
