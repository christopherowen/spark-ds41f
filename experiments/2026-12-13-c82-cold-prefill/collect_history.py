"""Identify the finished Sonar series whose gains must remain visible."""
import json
from pathlib import Path
import sys


def record(path):
    report = json.loads(path.read_text())
    identity = report["identity"]
    work = report["workload"]
    runs = report["suites"]
    times = runs.get("prefix", {})
    points = runs.get("prefill", {}).get("points", {})
    return dict(
        name=path.parent.name, profile=identity["cluster_config"],
        revision=identity["client_commit"], started=report["started_utc"],
        sonar=identity["sonar"]["revision"], ranks=len(identity["nodes"]),
        kind=work.get("prefill_text"), seed=work.get("seed"), repeats=work.get("prefill_repeats"),
        prefix_tokens=work.get("prefix_tokens"),
        quality=runs.get("quality",{}).get("passed"), discarded=len(report["discarded_samples"]),
        warm=times.get("warm_ttft_s",{}).get("mean"), cold=times.get("cold_ttft_s",{}).get("mean"),
        successes=sum(r["ok"] for r in times.get("runs",[])),
        prefill={n: [v["prefill_tps"].get("mean"), v["prefill_tps"].get("n"), v["failed_requests"]]
                 for n,v in points.items()},
    )


if __name__ == "__main__":
    rows = [record(f) for root in sys.argv[1:] for f in Path(root).glob("**/bench.json")]
    print(json.dumps(sorted(rows, key=lambda x:x["started"]), separators=(",",":")))
