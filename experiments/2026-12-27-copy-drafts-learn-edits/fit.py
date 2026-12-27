#!/usr/bin/env python3
"""Compare the replay's baseline with recorded steps, by what the text's own past says.

Runs today's rules as the engine ran them at the recorded AgentX hour (candidate-60: five drafts, cap
16; experiments/2026-11-17-copy-drafter-reach and 2026-11-17-draft-calibration-sizing) and prints the
same table: share of steps, tokens a step and the first copied token by the length of the match.

  fit.py TOKENIZER DATA [CHANGES TO MODEL AS JSON] [LEVELS AS JSON] [SHAPE]
  fit.py TOKENIZER DATA search
"""
import json
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import replay

BINS = ((0, "none"), (4, "4-5"), (6, "6-7"), (8, "8-11"), (12, "12-15"), (16, "16+"))
RECORDED = {"none": (86.6, 2.27, None, None), "4-5": (3.7, 3.42, 0.641, 2.64), "6-7": (1.6, 4.10, 0.793, 3.78),
            "8-11": (2.2, 4.35, 0.849, 4.40), "12-15": (1.2, 4.67, 0.872, 5.21), "16+": (4.7, 11.2, 0.950, 6.79)}

# DSpark alone where the reply repeats earlier text: 4.96 to 5.41 tokens a step with five drafts over
# whole replies (experiments/2026-10-23-next-release, copy probe), 4.4 to 4.6 of five right.
# The rows for longer matches are not fitted: these transcripts' matches go wrong more often.
COPIED = 4.4


def one(args):
    line, tokenizer, model, levels, shape = args
    conv = json.loads(line)
    tok, table = replay.tokenizer(tokenizer)
    ids = conv["ids"]
    hist = replay.History(ids)
    offs, blob = [0], bytearray()
    for i in ids:
        blob += table[i]
        offs.append(len(blob))
    shape = replay.Shape(shape)
    got, chain, by = defaultdict(lambda: [0, 0, 0, 0]), Counter(), defaultdict(lambda: [0, 0, 0])
    kinds = conv["kinds"]
    for n, (a, b) in enumerate(conv["turns"]):
        if b - a < 2:
            continue
        kinds_at = lambda p: next(k for s, e, k in kinds if s <= p < e)  # noqa: E731
        lv = [levels.get(k, model["level"]) for s, e, k in kinds if a <= s < b for _ in range(e - s)]
        d = replay.Drafter(hist, a, b, model, f"{conv['id']}/{n}/0", lv)
        trace, out = [], defaultdict(lambda: defaultdict(float))
        replay.walk(hist, offs, blob, None, None, a, b, d, replay.ARMS[0], shape, kinds_at, shape.seven, out,
                    model["late"], trace)
        for k, v in out.items():
            by[k][0] += v["steps"]
            by[k][1] += v["tokens"]
            by[k][2] += v["rows"]
        last_full = False
        for p, kind, run, live, accepted, take, right, laid in trace:
            src = hist.match(p, 16)[1]
            if run < 8:
                run, src = hist.near(p)
            name = [label for low, label in BINS if run >= low][-1]
            g = got[name]
            g[0] += 1
            g[1] += take
            if run >= 4:
                ok = 0
                while ok < 8 and p + ok < b and src + ok < p and ids[src + ok] == ids[p + ok]:
                    ok += 1
                g[2] += ok > 0
                g[3] += ok
            if run >= 8 and p + 5 < b and ids[src : src + 5] == ids[p : p + 5]:
                chain["copied"] += 1
                chain["copied right"] += min(right, 5)
            chain["steps"] += 1
            chain["rows"] += 1 + live
            chain[kind] += 1
            chain[kind + " tokens"] += take
            if p + 5 < b:
                chain["blocks"] += 1
                for j in range(min(right, 5) + 1):
                    chain[f"right{j}"] += 1
                if last_full:
                    chain["after"] += 1
                    chain["after first"] += right >= 1
                    chain["after five"] += right >= 5
            last_full = right >= 5 and kind == "dspark"
    return {k: list(v) for k, v in got.items()}, chain, {k: list(v) for k, v in by.items()}


def measure(pool, lines, tokenizer, model, levels, shape):
    got, chain, by = defaultdict(lambda: [0, 0, 0, 0]), Counter(), defaultdict(lambda: [0, 0, 0])
    for g, c, k in pool.imap_unordered(one, ((x, tokenizer, model, levels, shape) for x in lines)):
        for name, v in g.items():
            got[name] = [x + y for x, y in zip(got[name], v)]
        for name, v in k.items():
            by[name] = [x + y for x, y in zip(by[name], v)]
        chain.update(c)
    return got, chain, by


def error(got, chain):
    """Squared relative distance from the records that depend on the drafter."""
    s = [chain[f"right{j}"] / chain["blocks"] for j in range(6)]
    pairs = [(y / x, r) for x, y, r in zip(s, s[1:], (0.674, 0.657, 0.650, 0.660, 0.672))]
    pairs += [(chain["after first"] / chain["after"], 0.887), (chain["after five"] / chain["after"], 0.421)]
    pairs += [(got[k][1] / got[k][0], RECORDED[k][1]) for k in ("none", "4-5", "6-7")]
    pairs += [(chain["copied right"] / chain["copied"], COPIED)] * 2
    return sum((x / y - 1) ** 2 for x, y in pairs)


def search(pool, lines, tokenizer, tries=240):
    rng = random.Random(3)
    lines = lines[:: max(1, len(lines) // 12)]
    best = dict(replay.MODEL)
    low = error(*measure(pool, lines, tokenizer, best, {}, "agentx")[:2])
    step = {"level": 0.4, "spread": 0.4, "shared": 0.2, "carry": 0.12, "agree4": 0.5, "agree8": 0.5, "agree16": 0.5,
            "differ": 0.4, "fade": 0.1}
    for k in range(tries):
        new = dict(best)
        for name in rng.sample(sorted(step), rng.choice((1, 2, 3))):
            new[name] = round(new[name] + rng.gauss(0, step[name] * (1 - 0.6 * k / tries)), 3)
        new["shared"], new["carry"] = min(max(new["shared"], 0.0), 1.0), min(max(new["carry"], 0.0), 0.99)
        new["agree16"] = new["agree8"]
        new["spread"], new["fade"], new["differ"] = max(new["spread"], 0.2), max(new["fade"], 0.0), max(new["differ"], 0.0)
        e = error(*measure(pool, lines, tokenizer, new, {}, "agentx")[:2])
        if e < low:
            best, low = new, e
            print(k, round(low, 4), json.dumps(best), flush=True)


def main():
    tokenizer, data = sys.argv[1:3]
    lines = sorted((line for path in data.split(",") for line in open(path)), key=len, reverse=True)
    if sys.argv[3:4] == ["search"]:
        with Pool(18) as pool:
            search(pool, lines, tokenizer)
        return
    model = replay.MODEL | json.loads(sys.argv[3] if len(sys.argv) > 3 else "{}")
    levels = replay.LEVELS | json.loads(sys.argv[4] if len(sys.argv) > 4 else "{}")
    shape = sys.argv[5] if len(sys.argv) > 5 else "agentx"
    with Pool(18) as pool:
        got, chain, by = measure(pool, lines, tokenizer, model, levels, shape)
    n = chain["steps"]
    print(f"steps {n}, tokens/step {sum(v[1] for v in got.values()) / n:.3f}, rows/step {chain['rows'] / n:.2f}, "
          f"copy steps {100 * chain['copy'] / n:.1f}% with {100 * chain['copy tokens'] / sum(v[1] for v in got.values()):.0f}% of tokens")
    print("match    share  (rec)   tok/step (rec)   first right (rec)   of eight (rec)")
    for _, name in BINS:
        c, t, f, e = got[name]
        if c:
            r = RECORDED[name]
            print(f"{name:7} {100 * c / n:5.1f} ({r[0]:4.1f})  {t / c:6.2f} ({r[1]:5.2f})" + (
                f"   {f / c:.3f} ({r[2]})   {e / c:.2f} ({r[3]})" if r[2] else ""))
    s = [chain[f"right{j}"] / chain["blocks"] for j in range(6)]
    print("draft right given the ones before:", " ".join(f"{y / x:.3f}" for x, y in zip(s, s[1:])),
          "(rec 0.674 0.657 0.650 0.660 0.672)")
    print("drafts right:", " ".join(f"{100 * (x - y):.1f}" for x, y in zip(s, s[1:] + [0])), "(rec 33.0 23.3 15.5 9.8 6.2 12.2)")
    if chain["copied"]:
        print(f"right of five where the text repeats: {chain['copied right'] / chain['copied']:.2f} (rec 4.0 to 4.6)")
    if chain["after"]:
        print(f"after a full block: first right {chain['after first'] / chain['after']:.3f} (rec 0.887), "
              f"five again {chain['after five'] / chain['after']:.3f} (rec 0.421)")
    print("by class: tokens a step, rows a step, steps")
    for k, v in sorted(by.items()):
        print(f"  {k:36} {v[1] / v[0]:5.2f} {v[2] / v[0]:5.2f} {int(v[0])}")


if __name__ == "__main__":
    main()
