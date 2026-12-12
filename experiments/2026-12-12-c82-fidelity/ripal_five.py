"""Audit three matched RIPAL arms on the seven pinned final calls and all 48 lanes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from fidelity import read, require
import ripal_lanes as lanes
from ripal_prefix import RUNS
from ripal_stable import matched_outputs
from ripal_sums import compare, grid, matched_panels, shared_errors
from spark_five import ARMS

FIELDS = ("image", "prompt_replay_tokens", "max_model_len", "profile_sha256")


def match_screen(rows, tasks):
    for name, result in tasks.items():
        key = "c1-l1-t" + name[4:]
        require(rows[key]["output"] == result["output_sha256"]
                and rows[key]["correct"] == result["after"]["correct"]
                and rows[key]["edits"] == result["after"]["edits"],
                f"{key}: free output, grade or word edits differ between runs")


def report(telemetry, directory, old, runs):
    require(tuple(runs) == ARMS and len(set(runs.values())) == 3, "need control, before and after")
    results = matched_panels(directory, runs, "control")
    cases = lanes.archive(telemetry)
    folders, products, scores = [], [], {}
    for arm, run in runs.items():
        profile = Path(__file__).parent / f"tp4-five-{arm}.json"
        cfg = fidelity.configuration(str(profile.relative_to(profile.parents[2])))
        folder = directory / (run + "-lanes")
        saved = read(directory / (run + "-products.json"))
        lane_cfg = read(folder / "config.json")
        for field in FIELDS:
            require(cfg[field] == lane_cfg[field] == saved[field], f"{run} changed {field}")
        require(lane_cfg["commit"] == saved["commit"], f"{run} changed revision between panels")
        rows = lanes.assess(cases, folder)
        require(len(rows) == 48 and not lanes.summarize(rows)["invalid"], f"{run} incomplete or malformed")
        tasks = read(directory / (run + "-vs-stock.json"))["tasks"]
        match_screen(rows, tasks)
        scores[arm] = rows
        folders.append(folder)
        products.append(saved["rows"])
        ctl = scores["control"]
        diff = [ctl[k]["edits"] - v["edits"] for k, v in rows.items()]
        results[arm].update(full=lanes.summarize(rows), other=lanes.outside_screen(rows),
                            by_rule={rule: lanes.summarize({k: v for k, v in rows.items() if v["rule"] == rule})
                                     for rule in lanes.RULES},
                            by_level={lv: lanes.summarize({k: v for k, v in rows.items() if v["level"] == lv})
                                      for lv in lanes.LEVELS},
                            paired=lanes.compare(ctl, rows),
                            fewer=sum(d > 0 for d in diff), more=sum(d < 0 for d in diff))
    first = directory / runs["control"]
    for arm, run in runs.items():
        require(compare(telemetry, first, directory / run)
                == read(directory / (run + "-vs-stock.json"))["tasks"], f"{run}: comparison changed")
    # Revalidate the earlier grid before adding the two joint settings.
    # This is a separate deployment, so compare prompt IDs and generated
    # tokens directly and report any stock drift across revisions.
    grid(old, RUNS)
    historical = [read(old / (run + "-products.json"))["rows"] for run in RUNS]
    require([r["history"] for r in historical[0]] == [r["history"] for r in products[0]],
            "older product prompt mismatch")
    historical_stock = lanes.assess(cases, old / "000d-lanes")
    stock = lanes.compare(historical_stock, scores["control"])
    prior = [old / run for run in RUNS]
    expanded = matched_outputs(telemetry, prior + [directory / run for run in runs.values()])
    return dict(arms=results, stock_drift=stock, persistent_lanes=lanes.persistent(cases, folders),
                persistent_screen=expanded, shared_products=shared_errors(products),
                across_grids=shared_errors(historical + products))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("telemetry", "directory", "old"):
        parser.add_argument(path, type=Path)
    for arm in ARMS:
        parser.add_argument(arm)
    args = parser.parse_args()
    runs = {arm: getattr(args, arm) for arm in ARMS}
    print(json.dumps(report(args.telemetry, args.directory, args.old, runs), indent=2))
