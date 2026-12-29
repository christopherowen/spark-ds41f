#!/usr/bin/env python3
"""usage: turns.py URL OUT.json [TEXTS [MINUTES]]   Does the next turn's answer depend on how much of the conversation was cached?

One conversation: a text, the 64 words the model writes after it at temperature 0, and a next turn of 15 to 110 tokens. The same
tokens are then answered from different starting points, each in a cache of its own:
  0, 1, 2, 31, 63      the first request wrote 64 less this many words, so that many are computed again as part of the prompt
                       (the first four conversations; the others only have 0, and a second next turn from the same place)
  whole, whole-2       nothing cached (the first eight), twice (the first four: the check of the check)
The answers of the first row must be the same to the last bit of every word's probability: a word decoded and the same word
in a prompt are one computation. "whole" rebuilds the decoder's window from the prompt's last 128 tokens, as DeepSeek serves
a prompt, and may differ from a continued conversation.
The answers of 0 and whole are then read back as a prompt with prompt_logprobs, which computes every row through every layer, as
the checkpoint's own inference code does. nearer.py compares the distances to that of two such runs. No new conversation begins after MINUTES (15)."""
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

URL, OUT = sys.argv[1:3]
TEXTS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
UNTIL = time.time() + 60 * (float(sys.argv[4]) if len(sys.argv) > 4 else 15)
WORDS, ANSWER, AGAIN, TOP = 64, 48, (0, 1, 2, 31, 63), 20
ROOT = Path(__file__).resolve().parents[2]
SOURCE = "".join(p.read_text(errors="replace") for p in sorted(ROOT.glob("experiments/2026-1[01]*/README.md")))


def post(path, body):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=900))


MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]


def ids(text, start=False):
    return post("/tokenize", dict(model=MODEL, prompt=text, add_special_tokens=start))["tokens"]


def ask(tokens, salt, words):
    began = time.perf_counter()
    got = post("/v1/completions", dict(model=MODEL, prompt=tokens, max_tokens=words, temperature=0, cache_salt=salt, logprobs=TOP,
                                       ignore_eos=True, return_token_ids=True, return_tokens_as_token_ids=True))
    choice = got["choices"][0]
    top = [{k.split(":")[1]: v for k, v in word.items()} for word in choice["logprobs"]["top_logprobs"]]
    return dict(ids=choice["token_ids"], logprobs=choice["logprobs"]["token_logprobs"], top=top,
                seconds=round(time.perf_counter() - began, 3),
                cached=(got["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))


def read_back(tokens, answer):
    """The most likely words at every place of the answer, where every row runs through every layer."""
    got = post("/v1/completions", dict(model=MODEL, prompt=tokens + answer, max_tokens=1, temperature=0,
                                       cache_salt=uuid.uuid4().hex, prompt_logprobs=TOP, ignore_eos=True))
    return [{k: v["logprob"] for k, v in word.items()} for word in got["choices"][0]["prompt_logprobs"][-len(answer):]]


rows, wrong = [], []


def conversation(n, second, text, wrote=None, salt=None):
    """One next turn; the second one of a conversation goes on from the same first turn, in the same cache."""
    added = (0, 25, 60, 95)[(n + 2 * second) % 4]
    more = ids(SOURCE[230_000 + (n + TEXTS * second) * 40_000:][:800])[:added]
    question = ids("\n\n") + more + ids("\n\nIn two sentences, what follows from this for the next step?\n\n")
    row = dict(text=n, second=second, got={}, first_turn=len(text), added=len(question))
    for again in AGAIN if n < 4 else AGAIN[:1]:
        if not second:
            salt = uuid.uuid4().hex
            first = ask(text, salt, WORDS - again)
            wrote = wrote or first["ids"]
        tokens = text + wrote + question
        got = row["got"][str(again)] = ask(tokens, salt, ANSWER)
        got["same_words_before"] = second or first["ids"] == wrote[:WORDS - again]
    for name in () if second else ("whole", "whole-2") if n < 4 else ("whole",) if n < 8 else ():
        row["got"][name] = ask(tokens, uuid.uuid4().hex, ANSWER)
    row["prompt"] = tokens
    base = row["got"]["0"]
    for name, got in row["got"].items():
        same = [a == b for a, b in zip(got["ids"], base["ids"])]
        got["words_the_same"] = same.index(False) if False in same else ANSWER
        got["to_the_bit"] = got["ids"] == base["ids"] and got["logprobs"] == base["logprobs"]
        if name in ("0", "whole"):
            began = time.perf_counter()
            got["reference"] = read_back(tokens, got["ids"])
            got["read_back_seconds"] = round(time.perf_counter() - began, 3)
    wrong.extend((n, name) for name, got in row["got"].items() if name.isdigit() and not (got["to_the_bit"] and got["same_words_before"]))
    if "whole-2" in row["got"] and row["got"]["whole"]["logprobs"] != row["got"]["whole-2"]["logprobs"]:
        wrong.append((n, "whole-2"))
    rows.append(row)
    print(len(tokens), {k: (g["cached"], g["seconds"], "bit" if g["to_the_bit"] else f"{g['words_the_same']} words")
                        for k, g in row["got"].items()}, base["read_back_seconds"], flush=True)
    json.dump(dict(at=time.strftime("%FT%TZ", time.gmtime()), wrong=wrong, rows=rows), open(OUT, "w"))
    return wrote, salt


for n in range(TEXTS):
    if time.time() > UNTIL:
        print("no time for the conversations from", n, "on")
        break
    size = 200 + 25 * n
    text = ids(SOURCE[200_000 + n * 40_000:][:size * 6], start=True)[:size]
    first_turn = conversation(n, False, text)
    if n >= 4:
        conversation(n, True, text, *first_turn)
cases = [name for row in rows for name in row["got"] if name not in ("0", "whole")]
print(f"{len(wrong)} of {len(cases)} repeated answers differ:", wrong)
