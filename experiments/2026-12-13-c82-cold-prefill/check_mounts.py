"""Check changed source mounts and run a profile's CPU test before taking TP4."""
import argparse
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE = Path("packages/spark_ds41/spark_ds41")
TARGETS = (
    "/opt/spark-ds41f/candidate/spark_ds41/spark_ds41/",
    "/usr/local/lib/python3.14/dist-packages/spark_ds41/",
)


def mounts(profile, base):
    sys.path.insert(0, str(ROOT))
    from spark_ds41f.config import read_cluster

    config = read_cluster(str(HERE.relative_to(ROOT) / profile))
    args = []
    actual = {}
    for source, dest, mode in config["container"]["mounts"]:
        # Resolve inherited code overlays without exposing model storage,
        # site directories or writable caches to the test container.
        if not dest.startswith(TARGETS):
            continue
        if not source.startswith("{checkout}/" + str(PACKAGE) + "/"):
            raise ValueError(f"{profile} requires a checkout source for {dest}")
        path = Path(source.format(checkout=ROOT)).resolve()
        if mode != "ro" or not path.is_file() or ROOT not in path.parents or dest in actual:
            raise ValueError(f"{profile} has an unexpected mount {source} -> {dest} ({mode})")
        actual[dest] = path.relative_to(ROOT)
        args.extend(["-v", f"{path}:{dest}:ro"])
    if base:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", base + "^{commit}"],
            cwd=ROOT, text=True,
        ).strip()
        paths = subprocess.check_output(
            ["git", "diff", "--name-only", "-z", rev, "HEAD", "--", str(PACKAGE)],
            cwd=ROOT, text=True,
        ).split("\0")
        missing = []
        for source in filter(None, paths):
            for prefix in TARGETS:
                dest = prefix + str(Path(source).relative_to(PACKAGE))
                if actual.get(dest) != Path(source):
                    missing.append(f"{source} -> {dest}")
        if missing:
            raise ValueError(
                f"{profile} omits changed package files since {rev}: " + ", ".join(missing)
            )
    return args, config["environment"]["SPARK_COLD_VARIANT"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="pinned local image digest")
    parser.add_argument("--base", help="check both package mounts for every source changed since this commit")
    parser.add_argument("--profile", default="span.json")
    parser.add_argument("--test", default="test_span.py")
    opts = parser.parse_args()
    for name in (opts.profile, opts.test):
        if Path(name).name != name or not (HERE / name).is_file():
            parser.error(f"Expected a file from {HERE.name}, got {name!r}")
    args, variant = mounts(opts.profile, opts.base)
    cmd = ["docker", "run", "--rm", "--pull=never", "--network", "none", "--cpus=2", "--memory=8g",
           "-v", f"{HERE}:/trial:ro", *args, "-e", "SPARK_COLD_VARIANT=" + variant,
           "-e", "TILELANG_DEFAULT_TARGET=cuda -arch=sm_121a",
           "--entrypoint", "sh", opts.image, "-ec",
           'cd /trial && export PYTHONPATH="/opt/spark-ds41f/candidate/vllm:$PYTHONPATH" '
           '&& exec python3 -B "$1"', "check", "/trial/" + opts.test]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
