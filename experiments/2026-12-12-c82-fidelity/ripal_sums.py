"""Compare exact RIPAL submissions with unchanged histories across TP4 reductions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
import replay
from fidelity import require, save


def grade(choice, fixture):
    result = replay.outcome(choice, fixture)
    if "error" in result:
        return result
    args = json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])
    if set(args) != {"key", "id", "revision", "text"} or type(args["revision"]) is not int:
        return dict(correct=False, error="wrong_fields")
    return result


def compare(telemetry, control, candidate):
    data = telemetry.read_bytes()
    require(hashlib.sha256(data).hexdigest() == replay.RIPAL, "unexpected RIPAL archive")
    events = json.loads(data)["runs"]["c=1"]["lanes"][0]["telemetry"]["run"]
    fixtures = {f"ced-{e['task']}": e["fixture"] for e in events if e["type"] == "task_start"}
    items = {}
    for name in replay.PROMPTS:
        if not name.startswith("ced-"):
            continue
        fixture = fixtures[name]
        a, b = [replay.capture(folder, name) for folder in (control, candidate)]
        info = replay.pair(a, b)
        info.update(before=grade(a, fixture), after=grade(b, fixture),
                    identical_scores=a["logprobs"]["content"] == b["logprobs"]["content"],
                    output_sha256=replay.digest(b["token_ids"]))
        items[name] = info
    require(len(items) == 7, "unexpected task set")
    return items


def summarize(items):
    def ids(test):
        return [k[4:] for k, v in items.items() if test(v)]
    return dict(passed=ids(lambda v: v["after"]["correct"]),
                fixed=ids(lambda v: not v["before"]["correct"] and v["after"]["correct"]),
                broken=ids(lambda v: v["before"]["correct"] and not v["after"]["correct"]),
                edits=[v["after"].get("edits") for v in items.values()],
                malformed=ids(lambda v: "error" in v["after"]),
                changed_ids=ids(lambda v: v["first_difference"] is not None),
                changed_scores=ids(lambda v: not v["identical_scores"]))


def shared_errors(groups):
    """Count complete failures and identify those with identical wrong answer text."""
    missed, same = [], []
    for i, rows in enumerate(zip(*groups, strict=True)):
        if not any(r["correct"] for r in rows):
            missed.append(i)
            if len({r["answer"] for r in rows}) == 1:
                same.append(i)
    return dict(missed_by_all=missed, same_wrong_answer=same)


def crosscheck(directory, runs, path):
    """Pair a validated TP4 grid with the previously verified single-GPU grid."""
    import native_grid

    native = native_grid.read(path)["runs"]
    require(set(native) == set(native_grid.ARMS), "incomplete independent grid")
    served = {n[:3]: fidelity.read(directory / f"{n}-products.json")["rows"] for n in runs}
    native_grid.verify(native["native"], served["000"])
    by_arm = {k: native_grid.verify(native[k], rows) for k, rows in served.items()}
    return dict(tp4_to_native=by_arm, tp4=shared_errors(served.values()),
                combined=shared_errors([*served.values(), *native.values()]))


def grid(directory, runs):
    require(len(runs) == 8 and {r[:3] for r in runs} == {f"{i:03b}" for i in range(8)},
            "need all eight distinct TP4 precisions")
    return matched_panels(directory, {run[:3]: run for run in sorted(runs)}, "000")


def matched_panels(directory, runs, control):
    """Match fixed histories, one service revision and one release profile per cell."""
    import math
    from projection_controls import questions
    from hosted import digest

    def load(name, suffix):
        return fidelity.read(directory / f"{name}-{suffix}.json")

    panels = {}
    controls = {}
    require(next(iter(runs), None) == control, "baseline must be scored first")
    for arm, run in runs.items():
        products, probes = load(run, "products"), load(run, "gaps")
        for field in ("commit", "image", "prompt_replay_tokens", "max_model_len"):
            require(probes[field] == products[field] == controls.setdefault(field, products[field]),
                    f"{run} changed {field}")
        require(products["profile_sha256"] == probes["profile_sha256"]
                and products["profile_sha256"] not in controls.setdefault("profiles", set()),
                f"{run} profile mismatch or duplicate")
        controls["profiles"].add(products["profile_sha256"])
        rows = products["rows"]
        require(len(rows) == 72, f"{run} incomplete product set")
        for i, (row, (a, b, delta, _)) in enumerate(zip(rows, questions(), strict=True)):
            require((a, b, delta) == (row["a"], row["b"], row["offset"])
                    and row["history"] == controls.setdefault(i, row["history"]),
                    f"{run} changed product case {i}")
            require(row["correct"] is (row["answer"] == digest(str(a * b))) and
                    row["distractor"] is (delta is not None and
                                          row["answer"] == digest(str((a + delta) * b))),
                    f"{run} product case {i}: check answer digest, whitespace and grade")
        data = load(run, "vs-stock")
        items, score = data["tasks"], data["summary"]
        require(summarize(items) == score and not score["malformed"], f"{run} invalid submissions")
        require(list(items) == [k for k in replay.PROMPTS if k.startswith("ced-")],
                f"{run} changed task order")
        for key, info in items.items():
            require(info["before"] == controls.setdefault(("before", key), info["before"]),
                    f"{run} changed control for {key}")
        ref = probes["items"]
        require(list(ref) == [k for k in items if not items[k]["before"]["correct"]],
                f"{run} wrong first-error sites")
        for key, row in ref.items():
            pair = (row["position"], row["digest"])
            require(pair == controls.setdefault(key, pair) and math.isfinite(row["target_gap"])
                    and row["target_gap"] <= 0 and (not row["correct"] or row["target_gap"] == 0),
                    f"{run} changed history or invalid scores at {key}")
        require(arm != control or (not score["changed_ids"] and not score["changed_scores"]),
                f"{run} baseline failed")
        panels[arm] = dict(passed=score["passed"], fixed=score["fixed"], broken=score["broken"],
                           edits=score["edits"], total=sum(score["edits"]),
                           recovered=[k[4:] for k, v in ref.items() if v["correct"]],
                           gaps=[r["target_gap"] for r in ref.values()],
                           products=sum(r["correct"] for r in rows),
                           products_changed=sum(r["correct"] != controls.setdefault(("grade", i), r["correct"])
                                                for i, r in enumerate(rows)))
    return panels


if __name__ == "__main__":
    if sys.argv[1:2] == ["grid"]:
        parser = argparse.ArgumentParser(description="Aggregate eight matched TP4 precision arms.")
        parser.add_argument("directory", type=Path)
        parser.add_argument("runs", nargs=8)
        parser.add_argument("--native", type=Path, help="also pair the validated native grid")
        args = parser.parse_args(sys.argv[2:])
        result = grid(args.directory, args.runs)
        if args.native:
            result = dict(grid=result, products=crosscheck(args.directory, args.runs, args.native))
        print(json.dumps(result, indent=2))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("telemetry", "control", "candidate", "result"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--identical", action="store_true")
    args = parser.parse_args()
    items = compare(args.telemetry, args.control, args.candidate)
    report = summarize(items)
    save(args.result, dict(summary=report, tasks=items))
    print(json.dumps(report))
    if args.identical and (report["changed_ids"] or report["changed_scores"]):
        sys.exit(2)
    sys.exit(int(len(report["passed"]) != len(items)))
