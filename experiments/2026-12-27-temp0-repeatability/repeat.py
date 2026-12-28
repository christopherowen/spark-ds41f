#!/usr/bin/env python3
"""Send fixed prompts again and again at temperature 0 and judge every distinct answer.

    repeat.py URL OUT.json [--times N] [--cases short,prose,code] [--tokens 256]

- short: the prompts of 2026-12-24-saved-prompt-end/check.py at lengths 64, 67, 257 and 387, each cold N times,
  N times from the cache, and the next turn cold N times. 48 tokens each.
- prose, code: one ordinary prompt each, cold N times, ``--tokens`` tokens.

Repeats alone miss an answer that is wrong the same way every time. So each distinct answer is also sent back as a
prompt with prompt_logprobs: the prefill has no drafts, and every answer token must be its best token there. A token
that is not is "off", with the gap in log probability to the best one; gaps under NEAR may be rounding.
"""
import argparse, collections, hashlib, importlib.util, json, pathlib, random, sys, time, urllib.request, uuid

here = pathlib.Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("check", here.parents[1] / "2026-12-24-saved-prompt-end/check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
MODEL, NEAR = "deepseek-v4.1-flash", 0.5
LENGTHS = [64, 65, 66, 67, 256, 257, 258, 259, 260, 261, 346, 387]  # check.py's order: one generator makes them all
USED = (64, 67, 257, 387)
TEXT = {
    "prose": "Write an essay about how lighthouses changed coastal trade, with concrete examples.\n\nEssay:\n",
    "code": "Write a Python module with a class for an interval tree, with insert, delete and overlap queries, and tests.\n\n```python\n",
}
sha = lambda tokens: hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:6]


def off(url, prompt, answer):
    """[(place in the answer, gap, the token given, the best token)] of tokens that are not the prefill's best."""
    body = dict(model=MODEL, prompt=prompt + answer, max_tokens=1, temperature=0, prompt_logprobs=1, cache_salt=uuid.uuid4().hex)
    request = urllib.request.Request(f"{url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        rows = json.load(response)["choices"][0]["prompt_logprobs"][len(prompt):]
    found = []
    for place, (token, row) in enumerate(zip(answer, rows)):
        best, top = max(row.items(), key=lambda item: item[1]["logprob"])
        if int(best) != token:
            found.append((place, round(top["logprob"] - row[str(token)]["logprob"], 3), token, int(best)))
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url"); p.add_argument("out")
    p.add_argument("--times", type=int, default=6)
    p.add_argument("--cases", default="short,prose,code")
    p.add_argument("--tokens", type=int, default=256)
    a = p.parse_args()
    jobs, rng, began = [], random.Random(20261224), time.time()
    if "short" in a.cases:
        question = check.text_tokens(a.url, MODEL, 12, rng)
        for length in LENGTHS:
            prompt = check.text_tokens(a.url, MODEL, length, rng)
            if length in USED:
                jobs.append((f"{length}", prompt, question))
    log, total = [], collections.Counter()

    def judge(name, prompt, answers):
        counts = collections.Counter(map(sha, answers))
        distinct = {sha(x): x for x in answers}
        judged = {k: off(a.url, prompt, x) for k, x in distinct.items()}
        wrong = {k: [o for o in v if o[1] >= NEAR] for k, v in judged.items()}
        bad = sum(counts[k] for k, v in wrong.items() if v)
        usual = counts.most_common(1)[0][1]
        total.update(answers=len(answers), wrong=bad, unlike=len(answers) - usual)
        print(f"{name:14} {dict(counts)} wrong {bad}/{len(answers)}", *(f"| {k}: first off {v[0]}" for k, v in wrong.items() if v), flush=True)
        log.append(dict(case=name, prompt=prompt, answers=answers, off=judged))

    for name, prompt, question in jobs:
        salt, ask = uuid.uuid4().hex, lambda q, s=None: check.ask(a.url, MODEL, q, s or uuid.uuid4().hex)["tokens"]
        first = ask(prompt, salt)
        judge(name + " cold", prompt, [ask(prompt) for _ in range(a.times)])
        judge(name + " cached", prompt, [first] + [ask(prompt, salt) for _ in range(a.times)])
        follow = prompt + first + question
        judge(name + " next", follow, [ask(follow) for _ in range(a.times)])
    for name, text in TEXT.items():
        if name in a.cases:
            got = [check.ask(a.url, MODEL, text, uuid.uuid4().hex, a.tokens) for _ in range(a.times)]
            judge(name, got[0]["sent"], [g["tokens"] for g in got])
    summary = dict(total, seconds=round(time.time() - began, 1), at=time.strftime("%FT%TZ", time.gmtime(began)))
    print(json.dumps(summary))
    json.dump(dict(summary=summary, log=log), open(a.out, "w"))


if __name__ == "__main__":
    main()
