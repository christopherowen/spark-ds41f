"""usage: next_turns.py first URL TEXTS OUT.json     next turns with an engine that has just answered other requests
          next_turns.py restarted URL OUT.json       the same engine started again: do its conversations come back from the drive?

known    three next turns that an earlier build with the repaired window answered (known-turns.json): 48 words, the same to the bit?
start    a conversation whose first answer holds a start token that the model wrote itself. Its next turn goes on from the row of that token as it
         was decoded, or computes it as part of the prompt, depending on where the first answer ended: the first word's probabilities must be the same
saved    two conversations, of about 8,000 and 30,000 tokens (from the documents in TEXTS). Before the restart their next turn is asked twice, never under
         their own cache_salt: computed whole, and after the same first turn under another salt, from memory. After it, it is asked under theirs: the engine's
         memory is new, so cached tokens are the drive's. With whole blocks on the drive it has to equal the one computed whole, with the ends of
         conversations there the one from memory"""
import glob, json, sys, time, urllib.request, uuid
from pathlib import Path

URL = sys.argv[2]


def post(path, body):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=900))


MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]


def ids(text, start=False):
    return post("/tokenize", dict(model=MODEL, prompt=text, add_special_tokens=start))["tokens"]


def ask(tokens, salt, words):
    began = time.time()
    got = post("/v1/completions", dict(model=MODEL, prompt=tokens, max_tokens=words, temperature=0, cache_salt=salt, logprobs=20,
                                       ignore_eos=True, return_token_ids=True, return_tokens_as_token_ids=True))
    choice = got["choices"][0]
    return dict(ids=choice["token_ids"], logprobs=choice["logprobs"]["token_logprobs"], first=choice["logprobs"]["top_logprobs"][0],
                cached=(got["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"), seconds=round(time.time() - began, 2))


def same(a, b):
    if a["ids"] != b["ids"]:
        return f"OTHER WORDS from word {next(i for i, (x, y) in enumerate(zip(a['ids'], b['ids'])) if x != y)} on"
    return "the same to the bit" if a["logprobs"] == b["logprobs"] else \
        f"the same words, probabilities differ by up to {max(abs(x - y) for x, y in zip(a['logprobs'], b['logprobs'])):.2g}"


new = lambda: uuid.uuid4().hex
if sys.argv[1] == "first":
    out, found = sys.argv[4], dict(saved=[])
    rows = json.load(open(Path(__file__).with_name("known-turns.json")))["rows"]
    for row in (rows[0], rows[2], rows[3]):
        salt, text = new(), row["prompt"][:row["first_turn"]]
        first = ask(text, salt, 64)
        got = ask(row["prompt"], salt, len(row["answer"]["ids"]))
        print(f"known {row['text']}: first answer {'the same' if first['ids'] == row['prompt'][len(text):][:64] else 'OTHER WORDS'}; "
              f"next turn {same(got, row['answer'])}, cached {got['cached']} (then {row['answer']['cached']})", flush=True)
    row = rows[1]
    text, question = row["prompt"][:row["first_turn"]], row["prompt"][-row["added"]:]
    wrote, seen = ask(text, new(), 100)["ids"], []
    print("start tokens at words", [i for i, t in enumerate(wrote) if t == 0], "of the first answer")
    for words in (63, 64, 94):
        salt = new()
        ask(text, salt, words)
        got = ask(text + wrote + question, salt, 1)
        seen.append(got["first"])
        print(f"start: first answer ended after {words} words, cached {got['cached']} of {len(text) + len(wrote) + len(question)}: "
              f"{'the first of its kind' if len(seen) == 1 else 'the same to the bit' if got['first'] == seen[0] else 'OTHER PROBABILITIES'}", flush=True)
    source = "".join(open(p).read() for p in sorted(glob.glob(sys.argv[3] + "/docs/*.md")))
    question = ids("\n\nIn two sentences, what follows from this for the next step?\n\n")
    for size, at in ((8_000, 40_000), (30_000, 200_000)):
        text, salt = ids(source[at:][:size * 6], start=True)[:size], new()
        tokens, other = text + ask(text, salt, 64)["ids"] + question, new()
        row = dict(salt=salt, tokens=tokens, whole=ask(tokens, new(), 48))
        again = ask(text, other, 64)["ids"] == tokens[size:size + 64]
        row["memory"] = ask(tokens, other, 48)
        found["saved"].append(row)
        print(f"saved: {size:,} tokens, first answer again {'the same' if again else 'OTHER WORDS'}; next turn whole {row['whole']['seconds']} s, from memory {row['memory']['seconds']} s "
              f"(cached {row['memory']['cached']:,}); one against the other: {same(row['memory'], row['whole'])}", flush=True)
    json.dump(found, open(out, "w"))
else:
    for row in json.load(open(sys.argv[3]))["saved"]:
        back = ask(row["tokens"], row["salt"], 48)
        print(f"back from the drive: {back['cached']:,} of {len(row['tokens']):,} tokens cached, {back['seconds']} s against {row['whole']['seconds']} s whole; "
              f"against the turn before the restart, computed whole: {same(back, row['whole'])}; from memory: {same(back, row['memory'])}", flush=True)
        whole = ask(row["tokens"], new(), 48)
        print(f"  computed whole again after the restart: {same(whole, row['whole'])}, cached {whole['cached']}", flush=True)
print("ok")
