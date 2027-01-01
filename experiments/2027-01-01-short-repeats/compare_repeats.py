"""Reduce paired repetitions and join diagnostic scheduler events to the Sonar clock."""

from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import re
import statistics
import sys


def read(path):
    return json.loads(path.read_text())


def series(samples):
    by_kind = defaultdict(list)
    for label, sample in samples.items():
        by_kind[label.split("-")[0] if label.startswith("loop-") else
                label[:6] if label.startswith("wave-") else label].append(sample)
    means = {}
    for kind, group in by_kind.items():
        # One statistical unit per boot. Do not count dependent requests
        # or adjacent waves in a closed loop as independent restarts.
        assert len({s["requests"] for s in group}) == 1
        stats = {k: statistics.mean(s[k] for s in group)
                 for k in ("mean_ms", "finish_ms", "after_first_ms", "median_decode")}
        stats["p99_worst_ms"] = max(s["p99_ms"] for s in group)
        stats["tokens_s"] = sum(s["generated"] for s in group) / sum(s["sample_s"] for s in group)
        stats["in_fours"] = 4 * sum(s["arrivals"]["5"].get("4", 0) for s in group)
        stats["requests"] = sum(s["requests"] for s in group)
        stats["drafts"] = sum(s["drafts"] or 0 for s in group)
        means[kind] = stats
    return means


def trace(folder):
    log = (folder / "engine.log").read_text(errors="replace")
    widths = [tuple(map(int, row)) for row in
              re.findall(r"repeat-step (\d+) (\d+) (\d+) (\d+)", log)]
    restores = list(map(int, re.findall(r"repeat-restore (\d+)", log)))
    joined = {}
    for line in (folder / "replay.jsonl").read_text().splitlines():
        s = json.loads(line)
        if s["label"] in ("fresh", "common-fill", "common-new"):
            continue
        def inside(t):
            return s["start"] <= t / 1e9 <= s["end"]
        steps = [(n, hits, other) for t, n, hits, other in widths if inside(t)]
        rows = s["batch"]["requests"]
        joined[s["label"]] = dict(
            steps=Counter(f"{n} with {hits} repeats" for n, hits, _ in steps),
            restored=sum(inside(t) for t in restores),
            scheduled=sum(hits for _, hits, _ in steps), requests=len(rows),
            cached=Counter(r["cached"] for r in rows),
        )
    return joined


def paired(a, b):
    # Compare every cross-boot pairing and keep both repeat ranges.
    spread = max(abs(x - y) for x, y in (a, b))
    changes = [y - x for x, y in product(a, b)]
    pct = 100 * (statistics.mean(b) / statistics.mean(a) - 1) if sum(a) else None
    return dict(control=a, trial=b, change_percent=pct, max_repeat_spread=spread,
                range=[min(changes), max(changes)],
                separated=min(changes) > spread or max(changes) < -spread)


def compare(root, plan):
    revisions = read(root / (plan + ".json"))
    runs, pairs, outstanding = {}, defaultdict(list), []
    for line in (root / (plan + ".txt")).read_text().splitlines():
        run, arm, _ = line.split(",")
        ctrl, capture = root / "controller" / run, root / "startup" / run
        if not (ctrl / "done").exists():
            outstanding.append(run)
            continue
        commands = list(map(json.loads, (ctrl / "commands.jsonl").read_text().splitlines()))
        assert commands[0][0] == "switch" and commands[0][1][-1] == revisions[arm]
        assert all(c[2] == 0 for c in commands)
        checks = [json.loads(l) for l in (ctrl / "scores.txt").read_text().splitlines()
                  if l.startswith('{"summary"')]
        assert checks[-1]["identical"] and checks[-1]["logprobs"]
        hw = read(capture / "health.json")
        assert len(hw) == 4 and all(not row["errors"] for row in hw.values())
        data = read(capture / "replay.json")
        batches = data["samples"]
        timing = series(batches)
        timing["hardware"] = dict(energy_kj=sum(r["board_j"] for r in hw.values()) / 1000,
                                  minimum_gib=min(r["live_min_gib"] for r in hw.values()),
                                  peak_swap_growth_mib=max(r["live_swap_growth_mib"] for r in hw.values()),
                                  read_mib=sum(r["device_read_mib"] for r in hw.values()))
        assert not timing["hardware"]["peak_swap_growth_mib"]
        assert all(math.isfinite(x) for g in timing.values() for x in g.values())
        runs[run] = dict(arm=arm, commit=revisions[arm], source=data["capture_sha256"],
                         standard=checks[-1]["reference_sha256"], scores=data["scores"],
                         text={k: v["text"] for k, v in batches.items()},
                         errors=data["errors"], timing=timing)
        if arm.startswith("trace"):
            runs[run]["trace"] = trace(capture)
        else:
            pairs[arm].append(timing)
    deltas = {}
    for arm, pair in pairs.items():
        size = re.search(r"\d+$", arm).group()
        for control in sorted({"scan256", "idx256", "scan" + size, "idx" + size} - {arm}):
            if len(pair) != 2 or len(pairs.get(control, ())) != 2:
                continue
            def values(table, kind, metric):
                return [d[kind][metric] for d in table]
            deltas[f"{arm} vs {control}"] = {
                kind: {k: paired(values(pairs[control], kind, k), values(pair, kind, k))
                       for k in metrics}
                for kind, metrics in pair[0].items()
            }
    identities = {json.dumps([r[k] for k in ("standard", "scores", "text")], sort_keys=True)
                  for r in runs.values()}
    return dict(pending=outstanding, matching_identities=len(identities) == 1,
                errors=sum(len(d["errors"]) for d in runs.values()), runs=runs, deltas=deltas)


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), sys.argv[2]), indent=2, sort_keys=True))
