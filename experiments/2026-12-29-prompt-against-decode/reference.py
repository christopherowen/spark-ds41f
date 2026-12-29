#!/usr/bin/env python3
"""usage: reference.py URL PACKAGE TURNS.json OUT.json [MINUTES]    How far is a next turn from the model computed whole, with each repair and without?
          reference.py compare OUT.json

One boot asks all of it: the build looks for two files in PACKAGE, the mounted spark_ds41, and follows the old rule while one is there.
  OLD_WINDOW       the new rows of a next turn see only what lies past the turn's own replay floor
  OLD_START_ROWS   the row of a start token that the model wrote itself is computed again without some experts
The reference is read back with prompt_logprobs, which computes every row through every layer. Distance: half the summed difference of the
20 likeliest words' probabilities, at the first word of the next answer.
  known   three next turns of TURNS.json, which an earlier build with the window's repair answered: are 48 words the same to the bit?
  ends    the conversation of TURNS.json whose first answer holds a start token, ended before and after it: the same letter, the same to the bit
  short   16 conversations that begin with at most 128 tokens, answers of 48 words. Of a fresh prompt layers 20 to 39 run only the last 128 rows, so
          of these first turns they run all, and a continued turn is the reference itself, but for rounding
  long    50 conversations that begin with 150 to 297 tokens, answers of 24 words: their first turns lack those rows in every build
The floor: the reference read twice, the second time within a longer request, and a fresh prompt twice, the second time from a cached first block.
The longest reference is asked first, so that the others fit into its memory. No new conversation begins after MINUTES (23)."""
import json
import statistics
import sys
import time
import urllib.request
import uuid
from math import comb, exp
from pathlib import Path

TOP, RULES = 20, ("OLD_WINDOW", "OLD_START_ROWS")


def distance(a, b):
    a, b = ({k: exp(v) for k, v in top.items()} for top in (a, b))
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / 2


def compare(path):
    data = json.load(open(path))
    print("48 words of an earlier build again:", ", ".join("the same to the bit" if k["to_the_bit"] else "the same words" if k["same_words"] else "OTHER WORDS" for k in data["known"]))
    for rule in ("new", "OLD_START_ROWS"):
        ends = [e for e in data["ends"] if e["rule"] == rule]
        print(f"ends, {rule}:", ", ".join(f"{e['words']} words (cached {e['cached']}): {e['letter']}" for e in ends))
    print("\ndistance to the reference at the first word: conversations | middle, mean, greatest")
    for kind in ("short", "long"):
        rows = [r for r in data["rows"] if r["kind"] == kind]
        series = {"both repairs": [(r["new"], r["reference"]) for r in rows], "old window": [(r["OLD_WINDOW"], r["reference"]) for r in rows]}
        starts = [r for r in rows if (r.get("OLD_START_ROWS") or {}).get("decoded_start")]
        series["both repairs, where a decoded start token is cached"] = [(r["new"], r["reference"]) for r in starts]
        series["old start-token rows, the same conversations"] = [(r["OLD_START_ROWS"], r["reference"]) for r in starts]
        series["floor: the reference in a longer request"] = [(dict(top=r["reference_longer"]), r["reference"]) for r in rows if "reference_longer" in r]
        print(f"\n{kind}")
        for name, pairs in series.items():
            if pairs:
                d = [distance(got["top"], ref) for got, ref in pairs]
                print(f"  {name:55} {len(d):3} | {statistics.median(d):.5f} {statistics.mean(d):.5f} {max(d):.5f}")
        for name, other in (("the old window", "OLD_WINDOW"), ("the old start-token rows", "OLD_START_ROWS")):
            pairs = [(distance(r["new"]["top"], r["reference"]), distance(r[other]["top"], r["reference"])) for r in (rows if other == "OLD_WINDOW" else starts)]
            nearer, farther = sum(a < b for a, b in pairs), sum(a > b for a, b in pairs)
            if n := nearer + farther:
                chance = min(1, 2 * sum(comb(n, k) for k in range(min(nearer, farther) + 1)) / 2**n)
                print(f"  nearer with the repair than with {name}: {nearer}, farther {farther}, equal {len(pairs) - n} (by chance {chance:.2g})")
    blocks = [r["same_from_a_block"] for r in data["rows"] if r.get("same_from_a_block") is not None]
    print(f"\na fresh prompt, and again from a cached first block: the same to the bit in {sum(blocks)} of {len(blocks)}")


if sys.argv[1] == "compare":
    sys.exit(compare(sys.argv[2]))
URL, PACKAGE, TURNS, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
BEGAN = time.time()
UNTIL = BEGAN + 60 * float(sys.argv[5] if len(sys.argv) > 5 else 23)
ROOT = Path(__file__).resolve().parents[2]
SOURCE = "".join(p.read_text(errors="replace") for p in sorted(ROOT.glob("experiments/2026-1[01]*/README.md")))


def post(path, body):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=900))


MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]


def follow(rule):
    """The build's rule from the next request on. A step still in flight of the last one is over long before."""
    time.sleep(0.2)
    for name in RULES:
        (PACKAGE / name).unlink(missing_ok=True)
    if rule != "new":
        (PACKAGE / rule).touch()


def ids(text, start=False):
    return post("/tokenize", dict(model=MODEL, prompt=text, add_special_tokens=start))["tokens"]


def ask(tokens, salt, words=1):
    got = post("/v1/completions", dict(model=MODEL, prompt=tokens, max_tokens=words, temperature=0, cache_salt=salt, logprobs=TOP,
                                       ignore_eos=True, return_token_ids=True, return_tokens_as_token_ids=True))
    choice = got["choices"][0]
    return dict(ids=choice["token_ids"], logprobs=choice["logprobs"]["token_logprobs"], cached=(got["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
                top={k.split(":")[1]: v for k, v in choice["logprobs"]["top_logprobs"][0].items()})


def read_back(tokens, word, after=()):
    """The likeliest words after ``tokens``, where every row runs through every layer."""
    got = post("/v1/completions", dict(model=MODEL, prompt=[*tokens, word, *after], max_tokens=1, temperature=0,
                                       cache_salt=uuid.uuid4().hex, prompt_logprobs=TOP, ignore_eos=True))
    return {k: v["logprob"] for k, v in got["choices"][0]["prompt_logprobs"][len(tokens)].items()}


found = dict(at=time.strftime("%FT%TZ", time.gmtime()), known=[], ends=[], rows=[])


def save():
    json.dump(found, open(OUT, "w"))


def next_turn(rule, text, words, question, wrote=None):
    """The first turn and the next one under one rule, in a cache of their own."""
    follow(rule)
    salt = uuid.uuid4().hex
    first = ask(text, salt, words)["ids"]
    wrote = wrote or first
    return dict(ask(text + wrote + question, salt), wrote=wrote, same_words=first == wrote[:words])


follow("new")
read_back(ids(SOURCE[:6000], start=True)[:440], 1)

turns = {r["text"]: r for r in json.load(open(TURNS))["rows"] if not r["second"]}
for which in (0, 2, 3):
    row, salt = turns[which], uuid.uuid4().hex
    text, before = row["prompt"][:row["first_turn"]], row["got"]["0"]
    first = ask(text, salt, 64)
    got = ask(row["prompt"], salt, len(before["ids"]))
    found["known"].append(dict(text=which, same_first_turn=first["ids"] == row["prompt"][len(text):][:64], cached=(got["cached"], before["cached"]),
                               same_words=got["ids"] == before["ids"], to_the_bit=got["logprobs"] == before["logprobs"]))
    print(found["known"][-1], flush=True)
row = turns[1]
text, question = row["prompt"][:row["first_turn"]], row["prompt"][-row["added"]:]
wrote, letters = ask(text, uuid.uuid4().hex, 100)["ids"], []
for rule in ("new", "OLD_START_ROWS"):
    for words in (63, 64, 94):
        got = next_turn(rule, text, words, question, wrote)
        if got["top"] not in letters:
            letters.append(got["top"])
        found["ends"].append(dict(rule=rule, words=words, letter=chr(65 + letters.index(got["top"])), start=[i for i, t in enumerate(wrote) if t == 0],
                                  **{k: got[k] for k in ("cached", "same_words", "top")}))
        print({k: v for k, v in found["ends"][-1].items() if k != "top"}, flush=True)
save()

for kind, n in [("short", n) for n in range(16)] + [("long", n) for n in range(50)]:
    if time.time() > UNTIL:
        print("no time for the conversations from", kind, n, "on")
        break
    at = 900_000 + (n + 20 * (kind == "long")) * 9_000
    if kind == "short":  # a question, so that the answer ends and a start token may follow
        end = ids("\n\nIn one sentence, what is this about?\n\n")
        size, words, added = 40 + 5 * n, 48, (0, 15, 30, 45)[n % 4]
        text = ids(SOURCE[at:][:size * 6], start=True)[:size - len(end)] + end
    else:
        size, words, added = 150 + 3 * n, 24, (0, 25, 60, 95)[n % 4]
        text = ids(SOURCE[at:][:size * 6], start=True)[:size]
    question = ids("\n\n") + ids(SOURCE[at + 4_000:][:800])[:added] + ids("\n\nIn two sentences, what follows from this for the next step?\n\n")
    new = next_turn("new", text, words, question)
    wrote, tokens = new["wrote"], text + new["wrote"] + question
    row = dict(kind=kind, text=n, first_turn=len(text), prompt=tokens, starts=[i for i, t in enumerate(wrote) if t == 0], new=new,
               OLD_WINDOW=next_turn("OLD_WINDOW", text, words, question, wrote))
    if row["starts"] and row["starts"][0] + 3 <= words:
        # ended right after the start token, so that its row is in the cache and nothing that follows from it. A turn goes on from an even
        # position, so half of them need one more word, which the old rule may have chosen otherwise: then the row is not used
        k = row["starts"][0]
        row["OLD_START_ROWS"] = old = next_turn("OLD_START_ROWS", text, k + 2 + (len(text) + k + 1) % 2, question, wrote)
        old["decoded_start"] = old["cached"] > len(text) + k
    follow("new")
    row["reference"] = read_back(tokens, new["ids"][0])
    if kind == "short" and n < 8:
        row["reference_longer"] = read_back(tokens, new["ids"][0], question + text[1:30])
    if kind == "long" and n < 8:
        whole, salt = ask(tokens, uuid.uuid4().hex), uuid.uuid4().hex
        ask(tokens[:140] + question, salt)
        again = ask(tokens, salt)
        row["same_from_a_block"], row["block"] = again["top"] == whole["top"], again["cached"]
    found["rows"].append(row)
    save()
    print(f"{time.time() - BEGAN:5.0f} s", kind, n, len(tokens), "cached", new["cached"], row["OLD_WINDOW"]["cached"], "start tokens", row["starts"], "distances",
          {k: round(distance(row[k]["top"], row["reference"]), 5) for k in ("new", *RULES) if k in row},
          "floor", round(distance(row["reference_longer"], row["reference"]), 5) if "reference_longer" in row else row.get("same_from_a_block"),
          "same words", row["OLD_WINDOW"]["same_words"], (row.get("OLD_START_ROWS") or {}).get("decoded_start"), flush=True)
