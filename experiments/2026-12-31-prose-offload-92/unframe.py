"""Validate and strip Docker's extra timestamp at each 16 KiB trace boundary."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

STAMP = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z ")
WIDTH = 16_384


def reassemble(line):
    if b"EXPERT_READ_TRACE {" not in line:
        return line, None
    match = STAMP.match(line)
    if not match:
        raise ValueError("missing Docker timestamp")
    stamp = match.group()
    block = WIDTH + len(stamp)
    body = line.removesuffix(b"\n")
    chunks = [body[i:i + block] for i in range(0, len(body), block)]
    if not all(c.startswith(stamp) for c in chunks):
        raise ValueError("not a repeated timestamp at the expected boundary")
    payload = b"".join(c[len(stamp):] for c in chunks)
    if stamp + stamp.join(payload[i:i + WIDTH] for i in range(0, len(payload), WIDTH)) != body:
        raise ValueError("could not reconstruct input")
    json.loads(payload.split(b"EXPERT_READ_TRACE ", 1)[1])
    return stamp + payload + line[len(body):], len(chunks) - 1


def materialize(src):
    dst = src.parent / "unframed"
    dst.mkdir()
    counts = Counter()
    sha = hashlib.sha256()
    clean = hashlib.sha256()
    for part in ("boot.json", "client.json", "live.mem", "done"):
        shutil.copyfile(src / part, dst / part)
    with (src / "engine.txt").open("rb") as f, (dst / "engine.txt").open("xb") as out:
        for line in f:
            sha.update(line)
            raw, n = reassemble(line)
            if n is not None:
                counts[n] += 1
            clean.update(raw)
            out.write(raw)
    assert counts
    print(json.dumps(dict(raw=sha.hexdigest(), clean=clean.hexdigest(), extra_headers_per_line=counts)))


if __name__ == "__main__":
    materialize(Path(sys.argv[1]))
