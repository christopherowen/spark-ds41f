"""Audit the installed image against the previous 2,048 and repaired 256 boots."""

from pathlib import Path
import json
import sys

home = Path(__file__).resolve().parent
short = home.parent / "2027-01-01-short-repeats"
sys.path.insert(0, str(short))
sys.path.insert(0, str(home.parent / "2027-01-01-saved-end-capacity"))
from compare import compare_pair, load, read
from summarize_repeats import details


def compare_installed(root, names):
    previous = read(short / "results/installed-results.json")["runs"]
    small = read(short / "results/capacity.json")["runs"]["256"]
    image = read(root / "verified10b" / "image-r10b.json")
    assert len(set(names)) == len(names) == 2
    runs = []
    for name in names:
        folder = root / "startup" / name
        run = load(root, name, "installed", revision=image["deployment_commit"])
        data = read(folder / "capacity.json")
        run.update(
            capture_sha256=data["source"], input_sha256=data["inputs"],
            age_sha256=read(folder / "report.json")["source"],
            controls_by_stage=data["controls"], counters=data["counters"],
            hits={k: v["exact"] for k, v in data["mixes"].items()},
            returned={k: v["returned"] for k, v in data["mixes"].items()},
        )
        stress = {}
        for line in (folder / "capacity.jsonl").read_text().splitlines():
            sample = json.loads(line)
            if sample["label"].startswith("common-"):
                d = details(sample)
                stress[sample["label"]] = {k: d[k] for k in (
                    "text", "mean_ms", "finish_ms", "generated_per_s",
                    "depths", "preemptions", "arrivals", "drafts", "accepted",
                )}
        run["stress"] = stress
        run["same_as_r10"] = {
            k: all(run[k] == old[k] for old in previous)
            for k in ("aged", "scores", "input_sha256", "controls", "controls_by_stage")
        }
        run["same_as_r10"]["stress"] = all(
            {k: v["text"] for k, v in stress.items()}
            == {k: v["text"] for k, v in old["stress"].items()}
            for old in previous
        )
        runs.append(run)
    pairs = {
        tag: {m: compare_pair(base, runs, m) for m in runs[0]["metrics"]}
        for tag, base in (("r10", previous), ("256", small))
    }
    return dict(image=image["image_id"], runs=runs, comparisons=pairs)


if __name__ == "__main__":
    print(json.dumps(compare_installed(Path(sys.argv[1]), sys.argv[2:]), sort_keys=True, indent=2))
