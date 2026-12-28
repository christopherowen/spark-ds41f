#!/usr/bin/env python3
"""Many short prompts at temperature 0, six at a time, each several times; count the wrong answers.

    mixed.py URL OUT.json [--prompts 40] [--times 4] [--at-once 6]

The prompts are windows of one random-word text, 60 to 390 tokens long, cold every time, 48 tokens of answer. Their
answers fall into loops, where copied drafts are widest. Answers are judged as in repeat.py: each distinct answer goes
back as a prompt, alone, and every token must be the prefill's best (a gap under 0.5 may be rounding).
"""
import argparse, collections, json, random, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor
from repeat import NEAR, MODEL, check, off, sha

p = argparse.ArgumentParser()
p.add_argument("url"); p.add_argument("out")
p.add_argument("--prompts", type=int, default=40); p.add_argument("--times", type=int, default=4)
p.add_argument("--at-once", type=int, default=6); p.add_argument("--seed", type=int, default=91)
a = p.parse_args()
rng, began = random.Random(a.seed), time.time()
text = check.text_tokens(a.url, MODEL, 6000, rng)
prompts = []
for _ in range(a.prompts):
    n = rng.randint(60, 390); at = rng.randrange(len(text) - n)
    prompts.append(text[at:at + n])
jobs = [i for _ in range(a.times) for i in rng.sample(range(a.prompts), a.prompts)]
with ThreadPoolExecutor(a.at_once) as pool:
    got = list(pool.map(lambda i: check.ask(a.url, MODEL, prompts[i], uuid.uuid4().hex)["tokens"], jobs))
served = time.time() - began
answers = collections.defaultdict(list)
for i, tokens in zip(jobs, got): answers[i].append(tokens)
log, total = [], collections.Counter()
for i, given in sorted(answers.items()):
    counts = collections.Counter(map(sha, given))
    judged = {sha(x): off(a.url, prompts[i], x) for x in {sha(x): x for x in given}.values()}
    wrong = {k: [o for o in v if o[1] >= NEAR] for k, v in judged.items()}
    bad = sum(counts[k] for k, v in wrong.items() if v)
    total.update(answers=len(given), wrong=bad, unlike=len(given) - counts.most_common(1)[0][1], prompts_wrong=bool(bad))
    if bad or len(counts) > 1:
        print(f"prompt {i:2} ({len(prompts[i])}) {dict(counts)} wrong {bad}/{len(given)}", *(f"| {k}: first off {v[0]}" for k, v in wrong.items() if v), flush=True)
    log.append(dict(prompt=prompts[i], answers=given, off=judged))
summary = dict(total, serving_seconds=round(served, 1), seconds=round(time.time() - began, 1), at=time.strftime("%FT%TZ", time.gmtime(began)))
print(json.dumps(summary))
json.dump(dict(summary=summary, log=log), open(a.out, "w"))
