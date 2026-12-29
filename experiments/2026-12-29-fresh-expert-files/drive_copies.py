#!/usr/bin/env python3
"""Does the way a file was written, or its age, change how fast the drive reads it?

drive_copies.py write PREPARED OUT [--keep GIB]   copies every prepared layer file into OUT, one after another as the preparation writes them (a header page, then
                                                  writes of 16 MiB, direct); before and after them layer_020 in other ways. Stops before less than GIB (150) are free.
drive_copies.py read LOG FILE...                  reads whole experts of the files in turns and adds one JSON line a file to LOG: GB/s at 17, 34 and 102 reads of
                                                  1 MiB at a time, age, extents, when the node was started, and the drive's temperature before and after.
Reads and writes are direct, so the page cache plays no part. Compare only files of one call: a restart or a warm drive then meets all of them.
"""
import json, mmap, os, random, re, shutil, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

M, PAGE = 1 << 20, 4096


def temperature() -> list[float]:
    """Of the NVMe drive, in degrees, from its hwmon sensors (no rights needed)."""
    return [int(p.read_text()) / 1000 for d in Path("/sys/class/hwmon").glob("hwmon*") if (d / "name").read_text().strip() == "nvme" for p in sorted(d.glob("temp*_input"))]


def booted() -> str:
    """When the node was started, as uptime -s says, in UTC."""
    seconds = next(int(line.split()[1]) for line in open("/proc/stat") if line.startswith("btime"))
    return time.strftime("%m-%d %H:%M", time.gmtime(seconds))


def extents(path: Path) -> list[tuple[int, int, int]]:
    """(logical, physical, length) in blocks of 4 KiB."""
    text = subprocess.run(["filefrag", "-v", str(path)], capture_output=True, text=True, check=True).stdout
    return [(int(a), int(b), int(n)) for a, b, n in re.findall(r"^\s*\d+:\s*(\d+)\.\.\s*\d+:\s*(\d+)\.\.\s*\d+:\s*(\d+):", text, re.M)]


def copy(source: Path, target: Path, way: str) -> float:
    """preparation: a header page, then 16 MiB at a time from 4 KiB on. aligned: 16 MiB from 0 on. preallocated: the same after fallocate. parallel: 8 writers of 16 MiB pieces."""
    size, buffer = source.stat().st_size, 16 * M
    start = time.perf_counter()
    target.unlink(missing_ok=True)
    read, write = os.open(source, os.O_RDONLY | os.O_DIRECT), os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o644)
    if way == "preallocated":
        os.posix_fallocate(write, 0, size)
    first = PAGE if way == "preparation" else 0
    jobs = ([(0, PAGE)] if first else []) + [(at, min(buffer, size - at)) for at in range(first, size, buffer)]

    def one(job, held):
        at, n = job
        view = memoryview(held)[:n]
        assert os.preadv(read, [view], at) == n and os.pwritev(write, [view], at) == n

    if way == "parallel":
        buffers = [mmap.mmap(-1, buffer) for _ in range(8)]
        with ThreadPoolExecutor(8) as pool:
            for i in range(0, len(jobs), 8):
                list(pool.map(one, jobs[i : i + 8], buffers))
    else:
        held = mmap.mmap(-1, buffer)
        for job in jobs:
            one(job, held)
    os.fsync(write)
    os.close(read), os.close(write)
    return time.perf_counter() - start


def write(prepared: Path, out: Path, keep: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    layers = sorted(prepared.glob("*.bin"))
    middle = next(p for p in layers if p.name == "layer_020.bin")
    plan = [(middle, out / f"before-{way}.bin", way) for way in ("preparation", "aligned", "preallocated", "parallel")]
    plan += [(p, out / p.name, "preparation") for p in layers] + [(middle, out / "after-preparation.bin", "preparation")]
    with (out / "written.jsonl").open("a") as log:
        for source, target, way in plan:
            if shutil.disk_usage(out).free - source.stat().st_size < keep << 30:
                print("stopped: too little space", flush=True)
                break
            seconds = copy(source, target, way)
            row = {"at": time.strftime("%H:%M:%S", time.gmtime()), "file": target.name, "way": way, "GB/s": round(source.stat().st_size / seconds / 1e9, 2), "extents": len(extents(target)), "booted": booted(), "temperature": temperature()}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")


def read(log: Path, files: list[Path], turns: int = 60) -> None:
    before = temperature()
    fds = [os.open(f, os.O_RDONLY | os.O_DIRECT) for f in files]
    buffers = [mmap.mmap(-1, M) for _ in range(102)]
    rates = {depth: [[] for _ in files] for depth in (17, 34, 102)}
    chance = random.Random(time.time_ns())
    with ThreadPoolExecutor(102) as pool:
        for depth, rate in rates.items():
            for _ in range(turns):
                for i in chance.sample(range(len(files)), len(files)):
                    pages = files[i].stat().st_size // PAGE
                    jobs = []
                    for _ in range(depth // 17):
                        at = chance.randrange(0, pages - 18 * 256) * PAGE
                        jobs += [(at + k * M, len(jobs) + k) for k in range(17)]
                    start = time.perf_counter()
                    done = sum(pool.map(lambda job, fd=fds[i]: os.preadv(fd, [buffers[job[1]]], job[0]), jobs))
                    seconds = time.perf_counter() - start
                    assert done == len(jobs) * M
                    rate[i].append(done / seconds / 1e9)
    after = temperature()
    with log.open("a") as out:
        for i, path in enumerate(files):
            parts = extents(path)
            row = {
                "at": time.strftime("%m-%d %H:%M", time.gmtime()), "file": "/".join(path.parts[-2:]), "hours": round((time.time() - path.stat().st_mtime) / 3600, 2),
                **{f"GB/s {d}": round(statistics.median(r[i]), 2) for d, r in rates.items()}, **{f"mean {d}": round(statistics.mean(r[i]), 2) for d, r in rates.items()},
                "extents": len(parts), "in 2 MiB": round(sum(n for a, b, n in parts if (a - b) % 512 == 0) / sum(n for _, _, n in parts), 3), "booted": booted(), "temperature": [before, after],
            }
            print(json.dumps(row), flush=True)
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[5]) if len(sys.argv) > 5 else 150)
    else:
        read(Path(sys.argv[2]), [Path(f) for f in sys.argv[3:]])
