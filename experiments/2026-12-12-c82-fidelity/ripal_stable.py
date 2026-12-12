"""Identify unavoidable per-word errors even when the optimum alignment is ambiguous."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay
from ripal_sums import grade
from fidelity import read, require


def costs(a, b):
    rows = [list(range(len(b) + 1))]
    for i, x in enumerate(a, 1):
        p = rows[-1]
        z = [i]
        for j, y in enumerate(b, 1):
            z.append(min(z[-1] + 1, p[j] + 1, p[j - 1] + int(x != y)))
        rows.append(z)
    return rows


def possibilities(expected, actual):
    """For each source word, collect the outputs reachable on ANY cheapest edit path."""
    before = costs(expected, actual)
    after = costs(expected[::-1], actual[::-1])
    cost = before[-1][-1]
    result = []
    m, n = len(expected), len(actual)
    for i, want in enumerate(expected):
        outcomes = set()
        for j in range(n + 1):
            prefix = before[i][j]
            suffix = after[m - i - 1]
            if prefix + 1 + suffix[n - j] == cost:
                outcomes.add(None)
            if j < n and prefix + (want != actual[j]) + suffix[n - j - 1] == cost:
                outcomes.add(actual[j])
        require(outcomes, f"unreachable word {i}")
        result.append(outcomes)
    return result


def stable(expected, outputs):
    """Insertions have no source position and are outside this lower bound."""
    require(len(outputs) >= 2, "need multiple arms")
    choices = [possibilities(expected, text) for text in outputs]
    wrong, same, deleted = [], [], []
    for i, (word, group) in enumerate(zip(expected, zip(*choices, strict=True), strict=True)):
        union = set().union(*group)
        if word in union:
            continue
        wrong.append(i)
        if len(union) == 1:
            (deleted if None in union else same).append(i)
    return dict(unavoidable=wrong, same_substitution=same, always_deleted=deleted)


def report(telemetry, directory, labels):
    require(len(labels) == 8 and {x[:3] for x in labels} == {f"{i:03b}" for i in range(8)},
            "need all eight precision arms")
    return matched_outputs(telemetry, [directory / label for label in labels])


def matched_outputs(telemetry, folders):
    """Use every measured output, including further arms on the same histories."""
    data = telemetry.read_bytes()
    require(hashlib.sha256(data).hexdigest() == replay.RIPAL, "unexpected telemetry")
    events = json.loads(data)["runs"]["c=1"]["lanes"][0]["telemetry"]["run"]
    fixtures = {f"ced-{e['task']}": e["fixture"] for e in events if e["type"] == "task_start"}
    records = {path: read(path.with_name(path.name + "-vs-stock.json"))["tasks"] for path in folders}
    require(len(records) == len(folders), "duplicate output folder")
    result = {}
    for key in replay.PROMPTS:
        if not key.startswith("ced-"):
            continue
        fixture = fixtures[key]
        target, other = (s.split() for s in replay.transformation_targets(fixture))
        outputs = []
        for path, tasks in records.items():
            c = replay.capture(path, key)
            original = tasks[key]
            require(replay.digest(c["token_ids"]) == original["output_sha256"]
                    and grade(c, fixture) == original["after"] and "error" not in original["after"],
                    f"{path.name}/{key} changed output or invalid arguments")
            body = json.loads(c["message"]["tool_calls"][0]["function"]["arguments"])
            outputs.append(body["text"].split())
        row = stable(target, outputs)
        first = possibilities(target, outputs[0])
        row["other_rule"] = [i for i in row["same_substitution"] if first[i] == {other[i]}]
        result[key] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", nargs=8)
    args = parser.parse_args()
    print(json.dumps(report(args.telemetry, args.folder, args.labels)))
