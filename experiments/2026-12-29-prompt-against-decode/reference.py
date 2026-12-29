#!/usr/bin/env python3
"""usage: reference.py URL OUT.json full|turns    How far is a next turn from the model computed whole?
          reference.py compare FULL.json [TURNS.json]

"full" asks each next turn three ways: continued from the cached first turn, as a fresh prompt, and as the reference, read back with
prompt_logprobs, which computes every row through every layer. "turns" only asks the continued one, for a build to compare with:
the reference does not depend on the build. compare prints the distances: half the summed difference of the 20 likeliest words' probabilities.
  short   24 conversations that begin with at most 128 tokens. Of a fresh prompt layers 20 to 39 run only the last 128 rows, so of
          these first turns they run all, and a continued turn is the reference itself, but for rounding
  long    50 conversations that begin with 200 to 445 tokens, whose first turns lack those rows
A conversation whose first answer holds a start token (it comes after the end token, which these requests ignore) is counted apart.
The floor: the same rows of the reference read twice, the second time in a longer request, and a fresh prompt twice, the second time
from a cached first block. The longest reference is asked first, so that the others fit into its memory. 12 minutes, "turns" 5."""
import json
import statistics
import sys
import time
import urllib.request
import uuid
from math import comb, exp
from pathlib import Path

WORDS, ANSWER, TOP = 64, 8, 20
ROOT = Path(__file__).resolve().parents[2]


def distance(a, b):
    a, b = ({k: exp(v) for k, v in t.items()} for t in (a, b))
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / 2


def compare(full, turns=None):
    rows = json.load(open(full))["rows"]
    other = {(r["kind"], r["text"]): r for r in json.load(open(turns))["rows"]} if turns else {}
    print(f"distance to the reference: first word middle, mean, greatest | all {ANSWER} words mean")
    for kind, start in (("short", False), ("short", True), ("long", False), ("long", True)):
        mine = [r for r in rows if r["kind"] == kind and bool(r["start_tokens"]) == start]
        print(f"\n{kind}, {'with a' if start else 'no'} start token in the first answer: {len(mine)} conversations")
        first = {"continued": [], "continued, the other build": [], "fresh prompt": [], "reference in a longer request": []}
        words = {name: [] for name in first}
        nearer = farther = equal = other_words = 0
        for r in mine:
            ref = r["reference"]
            for name, got in (("continued", r["continued"]["top"]), ("fresh prompt", r["whole"]["top"]), ("reference in a longer request", r["reference_longer"])):
                first[name].append(distance(got[0], ref[0]))
                if len(got) > 1:
                    words[name] += [distance(a, b) for a, b in zip(got, ref)]
            o = other.get((kind, r["text"]))
            if o is None:
                continue
            if o["prompt"] != r["prompt"]:  # the first answer itself is another one
                other_words += 1
                continue
            d = distance(o["continued"]["top"][0], ref[0])
            first["continued, the other build"].append(d)
            nearer, farther, equal = nearer + (first["continued"][-1] < d), farther + (first["continued"][-1] > d), equal + (first["continued"][-1] == d)
        for name, d in first.items():
            if d:
                print(f"  {name:30} {len(d):3} | {statistics.median(d):.5f} {statistics.mean(d):.5f} {max(d):.5f} | " + (f"{statistics.mean(words[name]):.5f}" if words[name] else ""))
        if n := nearer + farther:
            chance = min(1, 2 * sum(comb(n, k) for k in range(min(nearer, farther) + 1)) / 2**n)
            print(f"  this build is nearer than the other in {nearer}, farther in {farther}, equal in {equal} (by chance {chance:.3f})")
        if other_words:
            print(f"  the other build wrote another first answer in {other_words}, not compared")
        blocks = [r["same_from_a_block"] for r in mine if r.get("same_from_a_block") is not None]
        if blocks:
            print(f"  a fresh prompt from a cached first block: the same to the bit in {sum(blocks)} of {len(blocks)}")


if sys.argv[1] == "compare":
    sys.exit(compare(*sys.argv[2:]))
URL, OUT, FULL = sys.argv[1], sys.argv[2], sys.argv[3] == "full"
SOURCE = "".join(p.read_text(errors="replace") for p in sorted(ROOT.glob("experiments/2026-1[01]*/README.md")))


def post(path, body):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=900))


MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]


def ids(text, start=False):
    return post("/tokenize", dict(model=MODEL, prompt=text, add_special_tokens=start))["tokens"]


def ask(tokens, salt, words):
    got = post("/v1/completions", dict(model=MODEL, prompt=tokens, max_tokens=words, temperature=0, cache_salt=salt, logprobs=TOP,
                                       ignore_eos=True, return_token_ids=True, return_tokens_as_token_ids=True))
    choice = got["choices"][0]
    return dict(ids=choice["token_ids"], cached=(got["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
                top=[{k.split(":")[1]: v for k, v in word.items()} for word in choice["logprobs"]["top_logprobs"]])


def read_back(tokens, answer, after=()):
    """The likeliest words at every place of the answer, where every row runs through every layer."""
    got = post("/v1/completions", dict(model=MODEL, prompt=[*tokens, *answer, *after], max_tokens=1, temperature=0,
                                       cache_salt=uuid.uuid4().hex, prompt_logprobs=TOP, ignore_eos=True))
    rows = got["choices"][0]["prompt_logprobs"][len(tokens):][:len(answer)]
    return [{k: v["logprob"] for k, v in word.items()} for word in rows]


rows = []
if FULL:
    read_back(ids(SOURCE[:6000], start=True)[:760], [1])
for kind, n in [("short", n) for n in range(24)] + [("long", n) for n in range(50)]:
    at = 900_000 + (n + 30 * (kind == "long")) * 9_000
    size = 36 + 4 * n if kind == "short" else 200 + 5 * n
    text = ids(SOURCE[at:][:size * 6], start=True)[:size]
    added = (0, 25, 60, 95)[n % 4]
    question = ids("\n\n") + ids(SOURCE[at + 4_000:][:800])[:added] + ids("\n\nIn two sentences, what follows from this for the next step?\n\n")
    salt = uuid.uuid4().hex
    first = ask(text, salt, WORDS)
    tokens = text + first["ids"] + question
    row = dict(kind=kind, text=n, first_turn=size, prompt=tokens, start_tokens=first["ids"].count(0), continued=ask(tokens, salt, ANSWER if FULL else 1))
    if FULL:
        answer = row["continued"]["ids"]
        row.update(whole=ask(tokens, uuid.uuid4().hex, 1), reference=read_back(tokens, answer), reference_longer=read_back(tokens, answer, question + text[1:30]))
        if len(tokens) >= 256 + 128:
            salt = uuid.uuid4().hex
            ask(tokens[:256] + question, salt, 1)
            block = ask(tokens, salt, 1)
            row["same_from_a_block"] = block["top"] == row["whole"]["top"] if block["cached"] == 256 else None
    rows.append(row)
    print(kind, n, len(tokens), "cached", row["continued"]["cached"], "start tokens", row["start_tokens"], *(
        [f"continued {distance(row['continued']['top'][0], row['reference'][0]):.5f} fresh {distance(row['whole']['top'][0], row['reference'][0]):.5f}"] if FULL else []), flush=True)
    json.dump(dict(at=time.strftime("%FT%TZ", time.gmtime()), rows=rows), open(OUT, "w"))
