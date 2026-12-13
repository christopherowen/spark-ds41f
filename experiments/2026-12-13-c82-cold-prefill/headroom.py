"""Sample host headroom while running a command on the reserved TP4 controller."""
import shlex
import subprocess
import sys
import time
from pathlib import Path


POLL = """
import select
import sys
import time
from pathlib import Path
for _ in range(900):
    info = {}
    for name in ("meminfo", "vmstat"):
        for line in Path("/proc", name).read_text().splitlines():
            k, v, *_ = line.split()
            if k in ("MemAvailable:", "SwapFree:", "pswpin", "pswpout"):
                info[k] = int(v)
    print(time.time_ns(), info["MemAvailable:"], info["SwapFree:"],
          info["pswpin"], info["pswpout"], flush=True)
    if select.select([sys.stdin], [], [], 1.0)[0]:
        break
"""


def monitor(root, label, cmd):
    processes = []
    try:
        for i in range(1, 5):
            out = root / (label + ".headroom." + str(i))
            with out.open("x") as f:
                p = subprocess.Popen(
                    ["ssh", "dgx" + str(i), "python3 -B -c " + shlex.quote(POLL)],
                    stdin=subprocess.PIPE, stdout=f,
                )
            processes.append(p)
        time.sleep(2)
        assert all(p.poll() is None for p in processes)
        return subprocess.run(cmd, check=False).returncode
    finally:
        for p in processes:
            p.stdin.close()
        result = [p.wait(timeout=10) for p in processes]
        assert not any(result), result


if __name__ == "__main__":
    raise SystemExit(monitor(Path(sys.argv[1]), sys.argv[2], sys.argv[3:]))
