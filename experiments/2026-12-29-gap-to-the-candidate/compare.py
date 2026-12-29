"""usage: compare.py OUTDIR TOKENIZER.json A B   Two builds, group by group: every start of each, the means, how far B is ahead of A (below zero: behind; for times too) and the spread of the starts.
Decode counts from the first piece of text, whose own tokens are taken off. "clear" stands where all starts of one build lie on the same side of all starts of the other."""
import glob, json, re, sys, zlib
from collections import defaultdict
from statistics import mean
from tokenizers import Tokenizer
out, A, B = sys.argv[1], sys.argv[3], sys.argv[4]; tok = Tokenizer.from_file(sys.argv[2])
first_tokens = lambda r: len(tok.encode(r["start"], add_special_tokens=False).ids)
runs = {e: [json.load(open(p)) for p in sorted(glob.glob(f"{out}/{e}-[1-9]/client.json"))] for e in (A, B)}
for path in sorted(glob.glob(f"{out}/*-[1-9]/commit.txt")):
    s = json.load(open(path.replace("commit.txt", "profile.json")))["set"]
    print(" ", path.split("/")[-2], open(path).read().strip(), "|", s.get("expert_offload") or "the profile's own slots", s.get("sizing") or "the profile's own KV size")
print({e: [(r["started"], r["model"], r["prompts_sha"][:8]) for r in v] for e, v in runs.items()})


def groups(run, pattern):
    return [g for g in run["groups"] if re.fullmatch(pattern, g["name"])]


def decode(run, pattern):
    """Tokens after the first piece over the time after it: summed over requests that ran alone, over the whole group when several ran together."""
    tokens = seconds = 0
    for g in groups(run, pattern):
        rs = [r for r in g["requests"] if r["first"]]
        tokens += sum(r["out"] - first_tokens(r) for r in rs); seconds += max(r["last"] for r in rs) - min(r["first"] for r in rs)
    return tokens / seconds


def each(run, pattern):
    return mean((r["out"] - first_tokens(r)) / (r["last"] - r["first"]) for g in groups(run, pattern) for r in g["requests"] if r["first"])


def first(run, pattern):
    return mean(r["first"] - r["t0"] for g in groups(run, pattern) for r in g["requests"] if r["first"])


def prompt_speed(run, pattern):
    rs = [r for g in groups(run, pattern) for r in g["requests"] if r["first"]]
    return sum(r["prompt"] for r in rs) / sum(r["first"] - r["t0"] for r in rs)


def line(label, f, pattern, less=False, digits=2):
    try:
        t, o = ([f(r, pattern) for r in runs[e]] for e in (A, B))
        spread = [100 * (max(v) - min(v)) / mean(v) for v in (t, o)]; lead = (mean(t) / mean(o) if less else mean(o) / mean(t)) - 1
        clear = min(o) > max(t) or max(o) < min(t)
        fmt = lambda v: " / ".join(f"{x:.{digits}f}" for x in v)
        print(f"| {label} | {fmt(t)} | {fmt(o)} | {mean(t):.{digits}f} | {mean(o):.{digits}f} | {100 * lead:+.1f}% | {spread[0]:.1f}% / {spread[1]:.1f}% | {'clear' if clear else 'not clear'} |")
    except (ZeroDivisionError, ValueError, TypeError, StopIteration) as e:
        print(f"| {label} | no value: {type(e).__name__} {e} |")


print(f"\n| | {A}, each start | {B}, each start | {A} | {B} | {B} ahead by | spread of the starts, {A} / {B} | |\n|---|---:|---:|---:|---:|---:|---:|---|")
print("| **Decode, tokens a second** |")
for label, p in (("one request, prose", "one-prose"), ("one request, code", "one-code"), ("one request, all 16", "one-.*"), ("four at once, prose", "four-prose"), ("four at once, code", "four-code"),
                 ("eight at once, prose", "eight-prose"), ("eight at once, code", "eight-code"), ("after prompts of 2,000", "long-2k"), ("after 8,000", "long-8k"), ("after 32,000", "long-32k"), ("after 120,000", "long-120k"),
                 ("chat turns", "chat.*"), ("copying prose", "copy-prose"), ("copying code", "copy-code"), ("editing code", "edit-code"), ("editing prose", "edit-prose"), ("first six after the start", "warm")):
    line(label, decode, p)
print("| **Each stream's own speed** |")
for p in ("four-prose", "four-code", "eight-prose", "eight-code"):
    line(p, each, p)
print("| **First token, seconds** |")
for label, p in (("one request, prose", "one-prose"), ("one request, code", "one-code"), ("four at once, mean", "four-.*"), ("eight at once, mean", "eight-.*"), ("prompt of 2,000", "long-2k"), ("8,000", "long-8k"), ("32,000", "long-32k"),
                 ("120,000", "long-120k"), ("next turn, short chat", "chatA-[23]"), ("next turn, after 8,000 tokens", "chatB-[23]"), ("next turn that adds 1,700 tokens", "chatC-2"), ("the turn after it", "chatC-3")):
    line(label, first, p, less=True)
print("| **Prompt speed, tokens a second (prompt / first token)** |")
for p in ("long-2k", "long-8k", "long-32k", "long-120k"):
    line(p, prompt_speed, p, digits=0)

print("\nDrive, GB: before the first token + while decoding; lowest free memory, GiB")
for e, v in runs.items():
    for r in v:
        by = defaultdict(list)
        for g in r["groups"]: by[re.sub(r"-\d$", "", g["name"])].append(g)
        print(e, {k: f"{mean(g.get('gb_first', 0) for g in gs):.0f}+{mean(g.get('gb_decode', 0) for g in gs):.0f}" for k, gs in by.items()}, "free", round(min(g.get("free_gib", 99) for g in r["groups"]), 2))

print("\nDrafts (the engine's counters): accepted / verified, tokens a step")
for e, v in runs.items():
    for r in v:
        row = {}
        for p in ("one-prose", "one-code", "four-prose", "four-code", "eight-prose", "eight-code"):
            c = defaultdict(float); n = 0
            for g in groups(r, p):
                n += sum(q["out"] for q in g["requests"])
                for k, x in g["counters"].items(): c[k] += x
            a, d, s = c["vllm:spec_decode_num_accepted_tokens_total"], c["vllm:spec_decode_num_verified_tokens_total"], c.get("vllm:iteration_tokens_total_count", 0)
            row[p] = f"{a / d:.2f} of {d:.0f}, {n / s:.2f}" if d and s else f"{a:.0f}/{d:.0f}/{s:.0f}"
        print(e, row)

print("\nStart and end tokens inside the answers that go on past their end (each start token costs one step more)")
BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
for e, v in runs.items():
    for i, r in enumerate(v):
        row = {}
        for g in r["groups"]:
            if g["whole"]:
                n = row.setdefault(g["name"], [0, 0, 0]); n[0] += sum(q["text"].count(BOS) for q in g["requests"]); n[1] += sum(EOS in q["text"] for q in g["requests"]); n[2] += len(g["requests"])
        print(f"{e} {i + 1}: start tokens {sum(n[0] for n in row.values())}; by group start tokens, answers with an end inside, answers:", row)

print("\nAnswers")
prompts = [r for v in runs.values() for r in v]
for e, v in runs.items():
    for i, r in enumerate(v):
        rs = [(g["name"], q) for g in r["groups"] for q in g["requests"]]
        bad = [(n, q["error"]) for n, q in rs if q["error"]]
        thin = [(n, round(len(zlib.compress(q["text"].encode())) / max(len(q["text"].encode()), 1), 2)) for n, q in rs if len(q["text"]) > 400 and len(zlib.compress(q["text"].encode())) / len(q["text"].encode()) < .25]
        odd = [(n, sum(ord(c) > 0x2FFF for c in q["text"])) for n, q in rs if sum(ord(c) > 0x2FFF for c in q["text"]) > 5]
        words = [(n, bool(re.search(r"(cobalt|amber|violet|copper)-(heron|falcon|badger|otter)-\d+", q["text"]))) for n, q in rs if n.startswith("long")]
        same = sum(a["sha"] == b["sha"] for (_, a), (_, b) in zip(rs, [(g["name"], q) for g in v[0]["groups"] for q in g["requests"]]))
        print(f"{e} {i + 1}: {len(rs)} answers, {same} the same as in start 1, errors {bad}, very repetitive {thin}, odd letters {odd}, code word found {sum(w for _, w in words)} of {len(words)}, longest pause {max(q['pause'] for _, q in rs):.2f} s, "
              f"tokens {[q['out'] for n, q in rs if n.startswith(('chat', 'copy', 'edit'))]}, prompt tokens {sum(q['prompt'] or 0 for _, q in rs)}, taken from the cache {[q['cached'] for n, q in rs if n.startswith('chat')]}")
