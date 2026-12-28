"""compare.py RUNS: the boots without-1, with-1, with-2, without-2 side by side, and whether their answers are the same."""
import json
import sys
from pathlib import Path

NAMES = ("without-1", "with-1", "with-2", "without-2")
boots = {n: json.loads((Path(sys.argv[1]) / n / "client.json").read_text())["groups"] for n in NAMES}


def mean(name, group, key):
    values = [g[key] for g in boots[name] if g["name"].startswith(group)]
    return sum(values) / len(values)


def ms_per_token(name, group):
    """Time per token after the first, over all answers of the group."""
    got = [g for g in boots[name] if g["name"].startswith(group)]
    tokens = [sum(r["out"] - 1 for r in g["requests"]) for g in got]
    return 1000 * sum(t / g["tps"] for t, g in zip(tokens, got)) / sum(tokens)


def row(label, values, lower_is_better, digits=2):
    without, with_ = (values[0], values[3]), (values[1], values[2])
    change = 100 * (sum(with_) / sum(without) - 1)
    better = max(with_) < min(without) if lower_is_better else min(with_) > max(without)
    worse = min(with_) > max(without) if lower_is_better else max(with_) < min(without)
    print(f"| {label} | " + " / ".join(f"{v:.{digits}f}" for v in without) + " | " + " / ".join(f"{v:.{digits}f}" for v in with_)
          + f" | {change:+.2f}% | {'both faster' if better else 'both slower' if worse else 'overlap'} |")


print("| | without, boots 1 and 4 | with, boots 2 and 3 | change | |\n|---|---:|---:|---:|---|")
for label, group in (("prose, 1 request", "c1-prose"), ("code, 1 request", "c1-code"), ("both, 1 request", "c1"),
                     ("prose, 4 requests", "c4-prose"), ("code, 4 requests", "c4-code"), ("both, 4 requests", "c4")):
    row(f"{label}: decode, tok/s", [1000 / ms_per_token(n, group) for n in NAMES], False)
for label, group in (("prompts of 29K and 32K tokens", "long-25k"), ("prompts of 119K and 124K tokens", "long-100k"),
                     ("short prompts, 1 request", "c1"), ("short prompts, 4 requests", "c4")):
    row(f"{label}: first token, s", [mean(n, group, "ttft") for n in NAMES], True, 3)
for label, group in (("1 request", "c1"), ("4 requests", "c4"), ("long prompts", "long")):
    row(f"{label}: read from the drive, GB per group", [mean(n, group, "gb") for n in NAMES], True)
print("lowest memory available, GiB:", {n: min(g["low_gib"] for g in b) for n, b in boots.items()})
answers = {n: [r["sha"] for g in b for r in g["requests"]] for n, b in boots.items()}
print(len(answers[NAMES[0]]), "answers a boot; the same in all four boots:", len({tuple(a) for a in answers.values()}) == 1)
for n in NAMES[1:]:
    print(f"  {n}: {sum(a != b for a, b in zip(answers[n], answers[NAMES[0]]))} differ from {NAMES[0]}")
