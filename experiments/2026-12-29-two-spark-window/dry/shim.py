"""Stand-ins for dry.sh: shim.py NAME ARGS... NODE says whose turn it is; each node has $DRY_ROOT/NODE with its home, meminfo, images and containers."""
import json, os, re, signal, subprocess, sys, time
from pathlib import Path

ROOT, NODE, CASE = Path(os.environ["DRY_ROOT"]), os.environ["NODE"], os.environ["DRY_CASE"]
HOME = Path(os.environ["HOME"])
me = ROOT / NODE
OWN = "spark-ds41f-two-spark-window"
PACKAGE = "/usr/local/lib/python3.14/dist-packages/spark_ds41"


def alive(pid):
    try:
        os.kill(pid, 0)
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        return False


def memory(node, gib):
    with open(ROOT / node / "meminfo", "r+") as f:  # in place: the file is mounted over /proc/meminfo
        f.write(f"MemTotal:       127000000 kB\nMemFree:        {int(gib * 1000000):9d} kB\nMemAvailable:   {int(gib * 1048576):9d} kB\n")


def ssh(args):
    while args and args[0].startswith("-"):
        args = args[2:] if args[0] in ("-o", "-i", "-p", "-l") else args[1:]
    assert args[0] == "swank@dgx2-internal" and NODE == "dgx1", args
    command = " ".join(args[1:])
    inner = f'mount --bind "{ROOT}/dgx2/meminfo" /proc/meminfo; mount --bind "{ROOT}/dgx2/home" "{HOME}"; cd "{HOME}"; exec bash -c "$1"'
    os.environ["NODE"] = "dgx2"
    os.execv("/usr/bin/unshare", ["unshare", "-m", "bash", "-c", inner, "x", command])


def copy(tool, args):
    there = lambda a: str(ROOT / "dgx2/home" / a.split(":", 1)[1]) if a.startswith("swank@dgx2-internal:") and not a.split(":", 1)[1].startswith("/") else a.split(":", 1)[1] if a.startswith("swank@dgx2-internal:") else a
    args = [there(a) for a in args]
    if tool == "scp":
        subprocess.run(["cp", *[a for a in args if not a.startswith("-") and a != "BatchMode=yes"]], check=True)
    else:
        os.execv("/usr/bin/rsync", ["rsync", *args])


def docker(a):
    boxes, images = me / "containers", me / "images"
    box = lambda n: json.loads((boxes / n).read_text()) if (boxes / n).exists() else None
    if a[0] == "ps":
        for f in sorted(boxes.iterdir()):
            if ("-a" in a or "-aq" in a or alive(json.loads(f.read_text())["pid"])) and (not any("name=" in x for x in a) or OWN == f.name):
                print("c0ffee")
    elif a[:2] == ["image", "inspect"]:
        if not (images / a[2]).exists():
            print("Error: No such image", file=sys.stderr); sys.exit(1)
        print(json.dumps((images / a[2]).read_text()))
    elif a[0] == "save":
        print(a[1], (images / a[1]).read_text(), end="")
    elif a[0] == "load":
        name, text = sys.stdin.read().split(" ", 1); (images / name).write_text(text); print("Loaded image:", name)
    elif a[0] == "inspect":
        name = [x for i, x in enumerate(a[1:], 1) if not x.startswith("-") and a[i - 1] not in ("-f", "--format")][0]
        if not (b := box(name)):
            print("Error: No such object", file=sys.stderr); sys.exit(1)
        print((b["pid"] if alive(b["pid"]) else 0) if any("State.Pid" in x for x in a) else json.dumps(b["args"]) + " null")
    elif a[0] == "exec":
        b = box(a[1])
        assert b and alive(b["pid"]), "no such container"
        assert a[2:4] == ["sh", "-c"], a
        path = b["mounts"][PACKAGE]
        if CASE == "wrong" and NODE == "dgx2":
            subprocess.run(f"echo >> {path}/tilelang/moe.py", shell=True, check=True)
        sys.exit(subprocess.run(["sh", "-c", a[4].replace(PACKAGE, path)]).returncode)
    elif a[0] == "top":
        print("PID", box(a[1])["pid"], sep="\n")
    elif a[0] == "logs":
        print((me / "log").read_text(), end="")
    elif a[0] == "rm":
        pass
    elif a[0] == "run":
        text = " ".join(a); part = re.search(r"--name two-spark-tests-(\w+)", text)[1]
        own = HOME / "projects/two-spark-window"
        assert f"{own}/packages/spark_ds41/spark_ds41:{PACKAGE}:ro" in text and (images / a[a.index("--entrypoint") + 2]).exists(), text
        missing = [x for x in a if x.startswith("tests/") and not (own / "packages/spark_ds41" / x).exists()]
        if NODE == "dgx1" and part == "pool":  # from here on, this start and stop stand in for the checkout's
            subprocess.run(["mount", "--bind", ROOT / "shim/spark.py", own / "bin/spark"], check=True)
        bad = CASE == "badtest" and part == "window" or missing
        print("missing files:", missing) if missing else None
        print("1 failed, 11 passed in 2.00s" if bad else "12 passed in 2.00s"); sys.exit(1 if bad else 0)
    else:
        sys.exit(f"docker {a}")


if __name__ == "__main__":
    name, args = sys.argv[1], sys.argv[2:]
    if name == "ssh":
        ssh(args)
    elif name in ("scp", "rsync"):
        copy(name, args)
    elif name == "docker":
        docker(args)
    elif name == "sudo":
        args = args[1:] if args[0] == "-n" else args
        if CASE == "noguard" and NODE == "dgx2" and any("guard.py" in x for x in args) and args[0] != "pkill":
            sys.exit("sudo: a password is required")
        os.execvp(args[0], args)
    elif name == "hostname":
        print(NODE)
    elif name == "getconf":
        print(65536)
    elif name == "nvidia-smi":
        print("50, 2400")
    elif name == "nvme":
        print("temperature                             : 45 C\nThermal Management T1 Trans Count       : 0")
    elif name == "df":
        print(" Avail\n  500G")
