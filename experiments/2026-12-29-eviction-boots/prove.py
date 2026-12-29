#!/usr/bin/env python3
"""prove.py CHECK ARM=PROFILE=COMMIT...: before the first boot, that each arm would run the package of the commit it is named after.
CHECK holds spark_ds41f, scripts and config of exp/2026-12-29-start-checks-package. Each arm's package is unpacked where its profile mounts
it, as arm.sh does, and that branch's check of a start reads it there. Run it in the checkout that the boots use; nothing is started."""
import shutil, subprocess, sys
from pathlib import Path

check, root = Path(sys.argv[1]).resolve(), Path.cwd()
sys.path[:0] = [str(check), str(check / "scripts")]
import spark_ds41f as spark

for module in spark._SUBMODULES:
    module.ROOT = root
spark.ROOT = root
package, failed = "packages/spark_ds41/spark_ds41", False
for arm in sys.argv[2:]:
    name, profile, commit = arm.split("=")
    engine = root / "cache/draft-price/engine"
    shutil.rmtree(engine, ignore_errors=True)
    engine.mkdir(parents=True)
    subprocess.run(f"git archive {commit}:{package} | tar -x -C {engine}", shell=True, check=True)
    cluster = spark.read_cluster(profile)
    nodes, upstreams = (spark.read_json(cluster[key]) for key in ("nodes_config", "upstreams_config"))
    code = spark.planned_code(cluster, nodes, upstreams, profile)
    problems, warnings = spark.split_findings(code.findings)
    tree = subprocess.run(["git", "rev-parse", f"{commit}:{package}"], text=True, stdout=subprocess.PIPE, check=True).stdout.strip()
    mounted = [mount["git"] for mount in code.record.get("mounts", []) if mount["target"] == "spark_ds41"]
    ok = not problems and mounted == [tree]
    failed |= not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: commit {commit}, package tree {tree[:12]}, mounted {', '.join(m[:12] for m in mounted) or 'nothing'}")
    for text in [*code.lines, *problems, *warnings]:
        print("    ", text)
sys.exit(failed)
