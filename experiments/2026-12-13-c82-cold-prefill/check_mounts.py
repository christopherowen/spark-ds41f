"""Run CPU checks against the same read-only files used at serving time."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    profile = json.loads((here / "span.json").read_text())["set"]
    cmd = ["docker", "run", "--rm", "--network", "none", "--cpus=2", "--memory=8g",
           "-v", f"{here}:/trial:ro"]
    for source, dest, mode in profile["container"]["mounts"]:
        if (source, dest, mode) == ("{checkout}/cache", "/cache", "rw"):
            continue  # Isolate test caches inside this disposable container.
        path = Path(source.format(checkout=root))
        assert mode == "ro" and path.is_file() and root in path.parents
        cmd.extend(["-v", f"{path}:{dest}:ro"])
    cmd.extend(["-e", "SPARK_COLD_VARIANT=" + profile["environment"]["SPARK_COLD_VARIANT"],
                "-e", "TILELANG_DEFAULT_TARGET=cuda -arch=sm_121a",
                "--entrypoint", "sh", sys.argv[1], "-ec",
                'cd /trial && export PYTHONPATH="/opt/spark-ds41f/candidate/vllm:$PYTHONPATH" '
                '&& python3 -B test_span.py'])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
