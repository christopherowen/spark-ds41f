"""Condense full trace checks. Run after the unchanged reducers have validated them."""
import hashlib
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe(path):
    dest = path / "trace.txt"
    if (path / "recovered.time").exists():
        assert not (path / "done.time").exists()
        assert "JSONDecodeError" in dest.read_text()
        dest = path / "trace-recovered.txt"
    else:
        assert (path / "done.time").exists()
    data = load(dest)
    assert len(data["steps"]) == 22
    assert data["coverage"]["gpu_ready"] == sum(data["steps"].values())
    output = dict(run=path.name, trace_sha256=digest(dest), steps=data["steps"], coverage=data["coverage"])
    if (path / "strip-frames.txt").exists():
        output["framing"] = load(path / "strip-frames.txt")
    if path.name.endswith("-read"):
        for field in ("totals", "microseconds"):
            output[field] = {k: v for k,v in data[field].items() if k.startswith(
                ("one-prose/6/", "one-prose/5/", "one-code/6/", "one-code/5/"))}
    return output


def pair(path):
    data = load(path)
    output = {k: data[k] for k in ("compact", "parallel", "host", "coverage")}
    output["sha256"] = digest(path)
    for field in ("layers", "mean_delta_us_per_layer"):
        output[field] = {k:v for k,v in data[field].items()
                         if k.startswith(("one-prose/6/", "one-prose/5/", "one-code/6/", "one-code/5/"))
                         and k.count("/")==2 and not k.split("/")[-1].startswith(("block_", "request_", "layer_", "depth_"))}
    return output


if __name__ == "__main__":
    for raw in sys.argv[1:]:
        path = Path(raw)
        print(json.dumps(probe(path) if path.is_dir() else pair(path), allow_nan=False))
