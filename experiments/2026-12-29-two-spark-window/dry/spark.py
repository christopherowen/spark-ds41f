#!/usr/bin/env python3
"""dry.sh's stand-in for bin/spark cluster start and stop: a process on each node with the start command that the checkout's own code writes for the profile."""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(os.environ["DRY_ROOT"]); sys.path[:0] = [str(ROOT / "shim"), str(Path.cwd())]
import shim, spark_ds41f as spark
a = sys.argv[1:]; assert a[0] == "--cluster-config" and a[2] == "cluster" and "--apply" in a, a
profile = a[1]; cluster = spark.read_cluster(profile); nodes = json.load(open(cluster["nodes_config"]))
assert cluster["container"]["name"] == shim.OWN
box = lambda n: ROOT / n / "containers" / shim.OWN
if a[3] == "start":
    assert {"--change-shape", "--unqualified-shape", "--empty-kv-cache"} <= set(a), a
    count = ROOT / "starts"; n = int(count.read_text()) + 1 if count.exists() else 1; count.write_text(str(n)); pids = {}
    for node in nodes["nodes"][::-1]:
        name = node["name"]
        assert not box(name).exists() and (ROOT / name / "images" / cluster["container"]["image"]).exists(), name
        command = spark.launch_command(cluster, node, profile)
        mounts = {m.split(":")[1]: m.split(":")[0] for m in command if m.count(":") == 2 and m.startswith("/")}
        own = mounts[shim.PACKAGE].replace(os.environ["HOME"], str(ROOT / name / "home")); assert Path(own, "expert_slots/cache.py").exists(), own
        log = open(ROOT / name / "log", "w"); print(f"(rank {node['rank']}) memory_breakdown start {n} of {profile}\nstartup complete", file=log, flush=True)
        p = subprocess.Popen([sys.executable, str(ROOT / "shim/server.py"), name, str(n), str(pids.get("dgx2", 0))], stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        pids[name] = p.pid; box(name).write_text(json.dumps(dict(pid=p.pid, args=command, mounts={shim.PACKAGE: own}))); shim.memory(name, 6.5)
    print("code:    a stand-in")
    for _ in range(100):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2); sys.exit(0)
        except OSError:
            time.sleep(0.1)
    sys.exit("the stand-in does not answer")
assert a[3] == "stop" and {"--remove", "--parallel"} <= set(a), a
for name in ("dgx1", "dgx2"):
    if box(name).exists():
        pid = json.loads(box(name).read_text())["pid"]
        if shim.alive(pid):
            os.kill(pid, signal.SIGTERM)
        box(name).unlink()
    shim.memory(name, 90)
subprocess.Popen(["sh", "-c", f"sleep 3; {sys.executable} -c 'import sys; sys.path.insert(0, \"{ROOT}/shim\"); import shim; shim.memory(\"dgx1\", 118); shim.memory(\"dgx2\", 118)'"], start_new_session=True)
