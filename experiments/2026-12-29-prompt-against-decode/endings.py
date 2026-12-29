#!/usr/bin/env python3
"""usage: endings.py URL TURNS.json OUT.json [SECONDS]   Does the way an answer ended change the next turn?

The first turns of turns.py are asked for a longer answer, which ends each time after another number of words, in a cache of
its own, and around the multiples of 32 tokens in particular. It is streamed, which shows how many words each step gave.
"start" lists the start tokens (id 0) in the answer, which only come after its end token: the engine computes the row of such a token
again, without some experts, when it decodes it, and not when it is part of a prompt. "given": the first turn's words were sent as a
prompt instead, so nothing of them was decoded but the last word.
The next turn is always the same and has at most 128 tokens that are not cached, so its answer should be too. Equal letters:
the first word's probabilities are the same to the bit."""
import json
import sys
import time
import urllib.request
import uuid
from math import exp

URL, TURNS, OUT = sys.argv[1:4]
UNTIL = time.time() + float(sys.argv[4] if len(sys.argv) > 4 else 280)
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]


def ask(tokens, salt, words, stream=False):
    body = dict(model=MODEL, prompt=tokens, max_tokens=words, temperature=0, cache_salt=salt, logprobs=20, ignore_eos=True,
                return_token_ids=True, return_tokens_as_token_ids=True, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as answer:
        parts = [json.loads(line[6:]) for line in answer if line.startswith(b"data: {")] if stream else [json.load(answer)]
    choices = [c for part in parts for c in part["choices"]]
    usage = parts[-1]["usage"]
    return dict(steps=[len(c["token_ids"] or ()) for c in choices], ids=[t for c in choices for t in c["token_ids"] or ()],
                logprobs=[p for c in choices if c["logprobs"] for p in c["logprobs"]["token_logprobs"]],
                top=[w for c in choices if c["logprobs"] for w in c["logprobs"]["top_logprobs"]],
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))


def distance(a, b):
    a, b = ({k: exp(v) for k, v in top.items()} for top in (a, b))
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / 2


turns, found, WORDS = json.load(open(TURNS))["rows"], [], 100
for which in (1, 0, 3, 2):
    row = next(r for r in turns if r["text"] == which and not r["second"])
    text, question = row["prompt"][:row["first_turn"]], row["prompt"][-row["added"]:]
    whole = ask(text, uuid.uuid4().hex, WORDS)
    least = max(1, WORDS + len(question) - 126)  # an end before that leaves more than 128 tokens
    ends = [end - len(text) for near in range(0, 1000, 32) for end in range(near - 1, near + 4)]
    ends = [WORDS - 7, WORDS - 8] + [w for w in ends if least <= w <= WORDS]
    letters, start = [], [i for i, t in enumerate(whole["ids"]) if t == 0]
    given = [(w, True) for w in (WORDS - 8, 64, 63) if w >= least]
    for words, as_prompt in [(w, False) for w in ends[:2]] + given + [(w, False) for w in ends[2:]]:
        if time.time() > UNTIL:
            break
        salt = uuid.uuid4().hex
        if as_prompt:
            first = dict(ask(text + whole["ids"][:words - 1], salt, 1), steps=[])
        else:
            first = ask(text, salt, words, stream=True)
        got = ask(text + whole["ids"] + question, salt, 1)
        if got["top"][0] not in letters:
            letters.append(got["top"][0])
        found.append(dict(text=which, words=words, ended=len(text) + words, cached=got["cached"], steps=first["steps"],
                          given=as_prompt, start=start, decoded_start=not as_prompt and any(i + len(text) < got["cached"] for i in start),
                          same_words=first["ids"] == whole["ids"][words - len(first["ids"]):words],
                          first_turn_to_the_bit=first["logprobs"] == whole["logprobs"][words - len(first["ids"]):words],
                          answer=chr(65 + letters.index(got["top"][0])), distance=round(distance(got["top"][0], letters[0]), 5)))
        print({k: v if k != "steps" else v[-5:] for k, v in found[-1].items()}, flush=True)
        json.dump(found, open(OUT, "w"))
