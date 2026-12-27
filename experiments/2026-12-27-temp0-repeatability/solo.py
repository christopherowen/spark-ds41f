#!/usr/bin/env python3
"""The benchmark's own repeat check: its prose and code questions, alone and four at once, in rounds of mixed order.

    solo.py URL OUT.json [--rounds 4] [--tokens 256]

Candidate 90 gave 4 different answers in 4 here on tp2-switched and 8 in 8 on tp1. The requests are the ones of
Sonar's prose-c1, prose-c4, code-c1 and code-c4 points (sonar/matrix.py): the chat template, reasoning on, no cache
salt, the four streams all with the same prompt. Each distinct answer is judged against the prefill as in repeat.py.
"""
import argparse, collections, concurrent.futures, json, random, time, urllib.request
from repeat import MODEL, NEAR, off, sha

QUESTIONS = json.load(open(__file__.replace("solo.py", "solo_prompts.json")))


def ask(url, text, tokens):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=tokens, temperature=0, stream=True,
                return_token_ids=True, stream_options=dict(include_usage=True))
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    got, prompt = [], None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                event = json.loads(line[6:])
                prompt = event.get("prompt_token_ids") or prompt
                for choice in event.get("choices", ()):
                    got += choice.get("token_ids") or []
    return prompt, got


p = argparse.ArgumentParser()
p.add_argument("url"); p.add_argument("out"); p.add_argument("--rounds", type=int, default=4); p.add_argument("--tokens", type=int, default=256)
a = p.parse_args()
log, total, began, order = [], collections.Counter(), time.time(), random.Random(42)
points = [(name, streams) for name in QUESTIONS for streams in (1, 4)]
answers, took, prompts = collections.defaultdict(list), collections.Counter(), {}
for _ in range(a.rounds):
    for name, streams in order.sample(points, len(points)):
        first = time.time()
        with concurrent.futures.ThreadPoolExecutor(streams) as pool:
            for prompt, tokens in pool.map(lambda _: ask(a.url, QUESTIONS[name], a.tokens), range(streams)):
                answers[name, streams].append(tokens)
                prompts[name] = prompt
        took[name, streams] += time.time() - first
for name in QUESTIONS:
    both = answers[name, 1] + answers[name, 4]
    judged = {sha(x): off(a.url, prompts[name], x) for x in {sha(x): x for x in both}.values()}
    usual = collections.Counter(map(sha, both)).most_common(1)[0][0]
    for streams in (1, 4):
        got = answers[name, streams]
        counts = collections.Counter(map(sha, got))
        bad = sum(counts[k] for k, v in judged.items() if any(o[1] >= NEAR for o in v))
        unlike = len(got) - counts[usual]
        total.update(answers=len(got), wrong=bad, unlike=unlike)
        print(f"{name}-c{streams} {dict(counts)} wrong {bad}/{len(got)} unlike {unlike} {sum(map(len, got)) / took[name, streams]:.1f} tok/s", flush=True)
        log.append(dict(case=name, streams=streams, prompt=prompts[name], answers=got, seconds=took[name, streams]))
    print(*(f"  {k}: {v[:3]}" for k, v in judged.items() if v), sep="\n")
    log.append(dict(case=name, off=judged))
print(json.dumps(dict(total, seconds=round(time.time() - began, 1), at=time.strftime("%FT%TZ", time.gmtime(began)))))
json.dump(log, open(a.out, "w"))
