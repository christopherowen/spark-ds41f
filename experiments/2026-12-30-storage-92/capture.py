"""Measure an already approved, running, isolated TP1 boot. No lifecycle operations."""
import argparse
import hashlib
import json
import socket
import subprocess
import threading
import time
from pathlib import Path

from collect import collect

ENGINE = "spark-ds41f-storage-92"
ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = ROOT / "experiments/2026-12-29-candidate-92"
RECEIPT = json.loads((CANDIDATE / "receipts/image-r7.json").read_text())
IMAGE = RECEIPT["image_id"]
PROFILE = Path(__file__).with_name("tp1.json")
PACKAGE = "packages/spark_ds41/spark_ds41"


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def identify(revision):
    if (run("git", "rev-parse", "HEAD") != revision or run("git", "status", "--porcelain")
            or run("git", "branch", "--show-current")):
        raise ValueError("use the exact clean detached revision")
    profile = json.loads(PROFILE.read_text())
    parent = ROOT / profile["extends"]["config"]
    tag = json.loads(parent.read_text())["set"]["container"]["image"]
    if tag != RECEIPT["tag"] or "image" in profile["set"]["container"]:
        raise ValueError("TP1 profile and recorded image disagree")
    info, = json.loads(run("docker", "inspect", ENGINE))
    if (info["Image"] != IMAGE or not info["State"]["Running"]
            or run("docker", "ps", "-q", "--no-trunc") != info["Id"]):
        raise ValueError("expected only the reserved TP1 engine")
    package = ROOT / PACKAGE
    if not any(Path(m["Source"]).resolve() == package and not m["RW"]
               and m["Destination"] == "/usr/local/lib/python3.14/dist-packages/spark_ds41"
               for m in info["Mounts"]):
        raise ValueError("missing read-only package mount")
    return dict(revision=revision, host=socket.gethostname(), container=info["Id"],
                image=IMAGE, boot=info["State"]["StartedAt"],
                profile=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
                package=run("git", "rev-parse", revision + ":" + PACKAGE))


def watch(stop, path):
    with path.open("x") as f:
        while not stop.is_set():
            mem = {s.split(":")[0]: int(s.split()[1])
                   for s in Path("/proc/meminfo").read_text().splitlines()}
            print(time.time_ns(), mem["MemAvailable"], mem["SwapTotal"] - mem["SwapFree"],
                  file=f, flush=True)
            stop.wait(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta = identify(args.revision)
    dest = args.output.resolve()
    if dest.is_relative_to(ROOT):
        raise ValueError("store evidence outside the checkout")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "boot.json").write_text(json.dumps(meta))
    stop = threading.Event()
    sampler = threading.Thread(target=watch, args=(stop, dest / "live.mem"), daemon=True)
    sampler.start()
    try:
        collect(args.prompts, dest / "client.json")
        if identify(args.revision) != meta:
            raise RuntimeError("boot changed during collection")
    finally:
        stop.set()
        sampler.join()
        with (dest / "engine.txt").open("xb") as f:
            subprocess.run(["docker", "logs", "--timestamps", meta["container"]], check=True,
                           stdout=f, stderr=subprocess.STDOUT)
    (dest / "done").touch(exist_ok=False)


if __name__ == "__main__":
    main()
