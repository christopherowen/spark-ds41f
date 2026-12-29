#!/usr/bin/env python3
"""worst.py URL OUT.json [PARTS]   One Spark, about 12 minutes: the order of requests that leaves the least memory, and how many expert slots have theirs after each part.

  count      the server counts the tokens of a text with 1,046,941, twice (/tokenize): the largest thing that takes memory without asking the engine
  rising     ten prompts of 330 to 1,010 tokens with the scores of their tokens, then the count
  long       the prompt of 41,227 tokens: normal use. Here all slots have their memory on a node without a screen
  full       a prompt of 1,046,941 tokens
  worst      six of the ten once more, then the count at once. This is the value that decides
  after      the recorded prompts of 366 to 2,955 tokens, two of 3,020 and 4,050, then 138,000 and 41,227 tokens, then the count
  lengths    25 prompts of rising length below 1,024 tokens with scores, then the count: more than any of the boots before had

Uses the functions of round four's client (round4.py beside this file, without its main). Sends nothing more below STOP_GIB or after LIMIT_S."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = (" ".join(sys.argv[3:]) or "count rising long full worst after lengths").split()
exec(compile(open(os.path.join(HERE, "round4.py")).read(), "round4.py", "exec"))


def count(part, times=2):
    """The lowest memory while the server counts, as a request of its own."""
    for _ in range(times):
        t0 = time.perf_counter(); n = tokens_of(FULL)["count"]; t1 = time.perf_counter()
        if not note(f"count-{part}", dict(t0=t0, first=t1, last=t1, prompt=n, out=0, first_s=round(t1 - t0, 3))): return False
    return True


def run():
    global FULL
    threading.Thread(target=watch, daemon=True).start(); time.sleep(0.2)
    threading.Thread(target=follow, daemon=True).start(); time.sleep(0.3)
    docs = "\n".join(open(os.path.join(d, f), errors="replace").read() for d, _, fs in sorted(os.walk("docs")) for f in sorted(fs) if f.endswith(".md"))
    ids = []
    for at in range(0, min(len(docs), 1_600_000), 100_000):
        ids += tokens_of(docs[at : at + 100_000])["tokens"]
    parts, cursor = {}, SCORES_AT
    for n in (330, 560, 800, 400, 450, 500, 630, 700, 900, 1010, 3020, 4050):  # as in round four's boot, whose answers are recorded
        parts[n] = ids[cursor : cursor + n]; cursor += n
        assert len(parts[n]) == n, "not enough text"
    source = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
    about = "Say in a few sentences what this text is about.\n\n"
    long, FULL = about + source[5000:][:120000], full_text()
    for part in PARTS:
        point(f"before {part}")
        if part == "count":
            if not count("first"): return
        elif part == "rising":
            for n in (330, 400, 450, 500, 560, 630, 700, 800, 900, 1010):
                if not note("rising", scores(parts[n])): return
            if not count("rising", 1): return
        elif part == "long":
            if not note("41K-first", chat(long, 16)): return
        elif part == "full":
            if not note("full", chat(FULL, 64)): return
        elif part == "worst":
            for n in (330, 560, 800, 450, 700, 1010):
                if not note("scores", scores(parts[n])): return
            if not count("worst"): return
        elif part == "after":
            text = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology"))
            for i, size in enumerate((400, 800, 1200, 1800, 2600, 3500)):
                r = chat(about + text[i * 14000:][: size * 4], 64)
                result["groups"].append(dict(name="mid", ttft=r["first_s"], tps=r["tok_s"], requests=[dict(prompt=r["prompt"], out=r["out"], sha=r["sha"])]))
                if not note("mid", r): return
            for n in (3020, 4050):
                if not note("edge", ask("/v1/completions", dict(prompt=parts[n], max_tokens=16))): return
            for group, prompt in (("138K", "Part 0. " + about + source[:480000]), ("41K-after", long)):
                if not note(group, chat(prompt, 16)): return
            if not count("after"): return
        elif part == "lengths":
            for i in range(25):
                n = 330 + 28 * i
                if not note("lengths", scores(ids[cursor : cursor + n])): return
                cursor += n
            if not count("lengths"): return
        point(f"after {part}"); holders(part)


run(); save()
low = min(result["requests"], key=lambda r: r["lowest_gib"])
decides = [r["lowest_gib"] for r in result["requests"] if r["group"] == "count-worst"]
print(f"lowest {low['lowest_gib']} GiB in {low['group']}; the count after the prompts with scores: {decides}")
print(result["stopped"] or "all sent")
