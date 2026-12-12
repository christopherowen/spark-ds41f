"""Compare exact RIPAL submissions with unchanged histories across TP4 reductions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


if __name__ == "__main__":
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
