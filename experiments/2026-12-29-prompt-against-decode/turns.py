#!/usr/bin/env python3
"""usage: turns.py URL OUT.json [TEXTS]   Does the next turn's answer depend on how much of the conversation was cached?

One conversation: a text, the 64 words the model writes after it at temperature 0, and a question. The same tokens are then
answered from different starting points, each in a cache of its own:
  0, 1, 2, 8, 31, 63   the first request wrote 64 less this many words, so that many are computed again as part of the prompt
  whole, whole-2       nothing cached, twice (the second is the check of the check)
The answers of the first row must be the same to the last bit of every word's probability: a word decoded and the same word
in a prompt are one computation. "whole" rebuilds the decoder's window from the prompt's last 128 tokens, as DeepSeek serves
a prompt, and may differ from a continued conversation.
Then each different answer is read back as a prompt with prompt_logprobs, which computes every row through every layer, as the
checkpoint's own inference code does, and counted: how many of its words are that computation's first choice."""
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

URL, OUT = sys.argv[1:3]
TEXTS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
WORDS, ANSWER, AGAIN = 64, 48, (0, 1, 2, 8, 31, 63)
ROOT = Path(__file__).resolve().parents[2]
SOURCE = "".join(p.read_text(errors="replace") for p in sorted(ROOT.glob("experiments/2026-1[01]*/README.md")))


def post(path, body):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=900))


MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]


def ids(text, start=False):
    return post("/tokenize", dict(model=MODEL, prompt=text, add_special_tokens=start))["tokens"]


def ask(tokens, salt, words):
    got = post("/v1/completions", dict(model=MODEL, prompt=tokens, max_tokens=words, temperature=0, cache_salt=salt,
                                       logprobs=1, ignore_eos=True, return_token_ids=True))
    choice = got["choices"][0]
    return dict(ids=choice["token_ids"], logprobs=choice["logprobs"]["token_logprobs"], text=choice["text"],
                cached=(got["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))


def read_back(tokens, answer):
    """How many of the answer's words are the first choice where every row runs through every layer, and their log probability."""
    got = post("/v1/completions", dict(model=MODEL, prompt=tokens + answer, max_tokens=1, temperature=0,
                                       cache_salt=uuid.uuid4().hex, prompt_logprobs=1, ignore_eos=True))
    rows = got["choices"][0]["prompt_logprobs"][-len(answer):]
    mine = [row[str(token)] for row, token in zip(rows, answer)]
    return dict(first=sum(m["rank"] == 1 for m in mine), logprob=sum(m["logprob"] for m in mine))


rows = []
for n in range(TEXTS):
    size = 640 + 331 * n
    text = ids(SOURCE[200_000 + n * 60_000:][:size * 6], start=True)[:size]
    question = ids("\n\nIn two sentences, what follows from this for the next step?\n\n")
    row, wrote = dict(got={}), None
    for again in AGAIN:
        salt = uuid.uuid4().hex
        first = ask(text, salt, WORDS - again)
        wrote = wrote or first["ids"]
        tokens = text + wrote + question
        got = row["got"][str(again)] = ask(tokens, salt, ANSWER)
        got["same_words_before"] = first["ids"] == wrote[:WORDS - again]
    for name in ("whole", "whole-2"):
        row["got"][name] = ask(tokens, uuid.uuid4().hex, ANSWER)
    row["prompt"] = len(tokens)
    base = row["got"]["0"]
    for name, got in row["got"].items():
        same = [a == b for a, b in zip(got["ids"], base["ids"])]
        got["words_the_same"] = same.index(False) if False in same else ANSWER
        until = got["words_the_same"]
        got["largest_change"] = max((abs(a - b) for a, b in zip(got["logprobs"][:until], base["logprobs"])), default=None)
        got["to_the_bit"] = got["ids"] == base["ids"] and got["logprobs"] == base["logprobs"]
    row["read_back"] = []
    for name in ("0", "whole"):
        if name == "0" or row["got"][name]["ids"] != base["ids"]:
            row["read_back"].append(dict(answer=name, **read_back(tokens, row["got"][name]["ids"])))
    rows.append(row)
    print(len(tokens), {k: (g["cached"], "bit" if g["to_the_bit"] else f"{g['words_the_same']} words, {g['largest_change']:.4f}")
                        for k, g in row["got"].items()}, row["read_back"], flush=True)
    json.dump(dict(at=time.strftime("%FT%TZ", time.gmtime()), rows=rows), open(OUT, "w"), indent=1)

for name in rows[0]["got"]:
    if name != "0":
        got = [r["got"][name] for r in rows]
        print(f"{name:8} {sum(g['to_the_bit'] for g in got)} of {len(got)} the same to the bit, "
              f"{sum(g['words_the_same'] == ANSWER for g in got)} the same words")
wrong = [n for n, r in enumerate(rows) for a in AGAIN if not r["got"][str(a)]["to_the_bit"]]
pair = [n for n, r in enumerate(rows) if r["got"]["whole"]["ids"] != r["got"]["whole-2"]["ids"]]
print("continued conversations that depend on the starting point:", sorted(set(wrong)), "whole prompts that differ twice:", pair)
sys.exit(bool(wrong or pair))
