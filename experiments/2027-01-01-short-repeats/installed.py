"""Read the installed Sonar receipts against the recorded controls. No engine operations."""
from pathlib import Path
import json
import sys

home = Path(__file__).resolve().parent
sys.path.insert(0, str(home.parent / "2027-01-01-saved-end-capacity"))
from compare import compare_pair, load, read
from summarize_repeats import details


def summarize(root, tags):
    image = read(root / "verified10" / "image-r10.json")
    original = read(home / "results/capacity.json")["runs"]
    runs = []
    for trial in tags:
        run = load(root, trial, "installed", revision=image["deployment_commit"])
        data = read(root / "startup" / trial / "capacity.json")
        aged = read(root / "startup" / trial / "report.json")
        run.update(
            capture_sha256=data["source"], input_sha256=data["inputs"],
            age_sha256=aged["source"], controls_by_stage=data["controls"],
            hits={k: rec["exact"] for k, rec in data["mixes"].items()},
            returned={k: rec["returned"] for k, rec in data["mixes"].items()},
            counters=data["counters"],
        )
        stress = {}
        for line in (root / "startup" / trial / "capacity.jsonl").read_text().splitlines():
            sample = json.loads(line)
            if sample["label"].startswith("common-"):
                d = details(sample)
                stress[sample["label"]] = {k: d[k] for k in (
                    "text", "mean_ms", "finish_ms", "median_decode", "after_first_ms",
                    "generated_per_s", "depths", "preemptions", "arrivals", "drafts", "accepted",
                )}
        run["stress"] = stress
        run["same_as_repaired_2048"] = {
            k: all(run[k] == old[k] for old in original["2048"])
            for k in ("aged", "scores", "input_sha256", "controls", "controls_by_stage")
        }
        runs.append(run)
    assert len(set(tags)) == len(runs) == 2
    pairs = {}
    for key in ("current", "256", "2048"):
        base = original[key]
        pairs[key] = {m: compare_pair(base, runs, m) for m in runs[0]["metrics"]}
    return dict(image=image["image_id"], runs=runs, comparisons=pairs)


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]), sys.argv[2:]), sort_keys=True, indent=2))
