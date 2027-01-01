"""Compare returning chats with the index on both sizes and with the original 2x2 controls."""

from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys

MIXES = ("mix-128-1", "mix-128-2", "mix-256-1")
ARMS = ("256", "2048", "idx256", "idx2048")


def read(path):
    return json.loads(path.read_text())


def digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def load(root, trial, arm):
    startup = root / "startup" / trial
    controller = root / "controller" / trial
    data = read(startup / "capacity.json")
    aged = read(startup / "report.json")
    health = read(startup / "health.json")
    checks = [json.loads(line) for line in (controller / "scores.txt").read_text().splitlines()
              if line.startswith('{"summary"')]
    assert len(health) == 4 and checks[-1]["identical"] and checks[-1]["logprobs"]
    assert all(not rec["errors"] for rec in health.values())
    commands = [json.loads(line) for line in (controller / "commands.jsonl").read_text().splitlines()]
    assert all(cmd[2] == 0 for cmd in commands)
    revision = read(root / ("mixarms.json" if arm.startswith("idx") else "arms.json"))[arm]
    assert commands[0][0] == "switch" and commands[0][1][-1] == revision
    violations = [{"label": e["label"], "key": e["key"]} for e in data["errors"]]
    histories = defaultdict(int)
    for row in aged["rows"]:
        responses = row["responses"]
        turn = row["name"].startswith("turn-")
        for stage in ("immediate", "aged"):
            retained = turn and row["cached"][stage] >= row["donor"] + 24 - 8
            if turn:
                histories[stage + ("_retained" if retained else "_missed")] += 1
            if responses[stage] != responses["immediate" if retained else "fresh"]:
                violations.append(dict(label="age-" + stage, key=row["name"]))
    mixes = data["mixes"]
    metrics = {
        "return_mean_ms": statistics.mean(mixes[k]["chats"]["mean_ms"] for k in MIXES),
        "return_worst_p99_ms": max(mixes[k]["chats"]["p99_ms"] for k in MIXES),
        "tokens_s": data["throughput"]["generated_per_s"],
        "stream_median_s": data["throughput"]["median_decode"],
        "energy_kj": sum(h["board_j"] for h in health.values()) / 1000,
        "read_gib": sum(h["device_read_mib"] for h in health.values()) / 1024,
        "min_available_gib": min(h["live_min_gib"] for h in health.values()),
        "peak_swap_growth_mib": max(h["live_swap_growth_mib"] for h in health.values()),
        "peak_c": max(h["live_max_c"] for h in health.values()),
        "repeat_ms": data["stress"]["common-repeat"]["mean_ms"],
        "new_ms": data["stress"]["common-new"]["mean_ms"],
        "probe_ms": data["timed"]["mean_ms"],
    }
    for k in MIXES:
        metrics[k + "_mean_ms"] = mixes[k]["chats"]["mean_ms"]
        metrics[k + "_p99_ms"] = mixes[k]["chats"]["p99_ms"]
        metrics[k + "_hit_percent"] = 100 * mixes[k]["exact"] / mixes[k]["returned"]
    refs = dict(
        inputs=data["inputs"], controls=data["controls"], standard=checks[-1]["reference_sha256"],
        previous_inputs=aged["prompt_digest"], fresh=aged["identity"]["fresh"],
        donor=aged["identity"]["keep"],
    )
    return dict(
        trial=trial, arm=arm, commit=revision, violations=violations, histories=dict(histories),
        controls=digest(refs), scores=digest(data["scores"]), metrics=metrics,
        prior_text_changes={k: mixes[k]["different_prior_texts"] for k in MIXES},
        aged=digest([r["responses"] for r in aged["rows"]]),
    )


def compare_pair(control, candidate, name):
    before, after = ([x["metrics"][name] for x in pair] for pair in (control, candidate))
    changes = [b - a for a, b in itertools.product(before, after)]
    margins = [abs(a - b) for a, b in (before, after)]
    separated = min(changes) > max(margins) or max(changes) < -max(margins)
    return dict(
        before=before, after=after, pair_deltas=changes, spread=margins, separated=separated,
        delta_percent=(100 * (statistics.mean(after) / statistics.mean(before) - 1)
                       if statistics.mean(before) else None),
    )


def compare(root):
    pairs = defaultdict(list)
    pending = []
    for line in ((root / "queue.txt").read_text() + "\n" + (root / "mixqueue.txt").read_text()).splitlines():
        if not line:
            continue
        trial, arm, *_ = line.split(",")
        if arm not in ARMS:
            continue
        if (root / "controller" / trial / "done").exists():
            pairs[arm].append(load(root, trial, arm))
        else:
            pending.append(trial)
    controls = {r["controls"] for pair in pairs.values() for r in pair}
    comparisons = {}
    for arm, pair in pairs.items():
        if len(pair) != 2:
            continue
        comparisons[arm] = {
            "stable": all(pair[0][key] == pair[1][key] for key in ("controls", "scores", "aged")),
            "violations": sum(len(r["violations"]) for r in pair),
        }
        for base in ("256", "2048", "idx256"):
            if base != arm and len(pairs.get(base, [])) == 2:
                comparisons[arm][base] = {
                    metric: compare_pair(pairs[base], pair, metric) for metric in pair[0]["metrics"]
                }
    return dict(
        pending=pending, complete=not pending and all(len(pairs[k]) == 2 for k in ARMS),
        inputs_and_references_agree=len(controls) == 1, runs=pairs, comparisons=comparisons,
        history_checks={size: {k: len({r[k] for a in (size, "idx" + size) for r in pairs[a]}) == 1
                              for k in ("scores", "aged")}
                        for size in ("256", "2048") if len(pairs.get("idx" + size, [])) == 2},
    )


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
