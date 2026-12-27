#!/usr/bin/env python3
"""The benchmark's own repeat check: its prose and code questions, one stream, the same chat request again and again.

    solo.py URL OUT.json [--times 8] [--tokens 256]

Candidate 90 gave 4 different answers in 4 here on tp2-switched and 8 in 8 on tp1. The requests are the ones of
Sonar's prose-c1 and code-c1 points (sonar/matrix.py): the chat template, reasoning on, no cache salt, so the prompt
is cached from the second one on. Each distinct answer is judged against the prefill as in repeat.py.
"""
import argparse, collections, json, sys, time, urllib.request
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
p.add_argument("url"); p.add_argument("out"); p.add_argument("--times", type=int, default=8); p.add_argument("--tokens", type=int, default=256)
a = p.parse_args()
log, total, began = [], collections.Counter(), time.time()
for name, text in QUESTIONS.items():
    answers, first = [], time.time()
    for _ in range(a.times):
        prompt, tokens = ask(a.url, text, a.tokens)
        answers.append(tokens)
    took = time.time() - first
    counts = collections.Counter(map(sha, answers))
    judged = {sha(x): off(a.url, prompt, x) for x in {sha(x): x for x in answers}.values()}
    bad = sum(counts[k] for k, v in judged.items() if any(o[1] >= NEAR for o in v))
    total.update(answers=len(answers), wrong=bad, unlike=len(answers) - counts.most_common(1)[0][1], distinct=len(counts))
    print(f"{name:6} {dict(counts)} wrong {bad}/{len(answers)} {sum(map(len, answers)) / took:.1f} tok/s", *(f"| {k}: {v[:3]}" for k, v in judged.items() if v), flush=True)
    log.append(dict(case=name, prompt=prompt, answers=answers, off=judged))
print(json.dumps(dict(total, seconds=round(time.time() - began, 1), at=time.strftime("%FT%TZ", time.gmtime(began)))))
json.dump(log, open(a.out, "w"))
