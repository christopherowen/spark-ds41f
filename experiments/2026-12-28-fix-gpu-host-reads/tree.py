"""Prepare SparkNet with candidate-91's patches in a new directory: tree.py DIRECTORY."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spark_ds41f import build  # noqa: E402

lock = json.loads((ROOT / "experiments/2026-12-27-candidate-91/upstreams.lock.json").read_text())
source = lock["sources"]["sparknet"]
tree = Path(sys.argv[1])
subprocess.run(["git", "clone", "-q", source["upstream"], str(tree)], check=True)
subprocess.run(["git", "switch", "-q", "-c", "locked-memory", source["revision"]], cwd=tree, check=True)
series = ROOT / source["patch_series"]
build.apply_patch_series(tree, series.parent, build.active_series_patches(series))
found = build.git_output(tree, "rev-parse", "HEAD^{tree}")
print("tree", found, "as locked" if found == source["expected_tree"] else f"NOT {source['expected_tree']}")
