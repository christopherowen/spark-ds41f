#!/usr/bin/env python3
"""take_experts.py SNAPSHOT LAYER:EXPERT... > experts.tar   The six tensors of some routed experts, 17.9 MiB each, as the checkpoint holds them, with their
types and shapes in shapes.json. For counting on a machine without the checkpoint. Standard library only; drops what it read from the page cache."""
import io, json, os, struct, sys, tarfile

root = sys.argv[1]; index = json.load(open(root + "/model.safetensors.index.json"))["weight_map"]; headers, shapes = {}, {}
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
    def add(name, data):
        info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))
    for which in sys.argv[2:]:
        layer, expert = which.split(":")
        for part in ("w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"):
            name = f"layers.{layer}.ffn.experts.{expert}.{part}"; path = os.path.join(root, index[name])
            with open(path, "rb") as f:
                if path not in headers: n = struct.unpack("<Q", f.read(8))[0]; headers[path] = 8 + n, json.loads(f.read(n))
                base, meta = headers[path]; t = meta[name]; begin, end = t["data_offsets"]; f.seek(base + begin); data = f.read(end - begin)
                os.posix_fadvise(f.fileno(), base + begin, end - begin, os.POSIX_FADV_DONTNEED)
            shapes[name] = [t["dtype"], t["shape"]]; add(name, data)
    add("shapes.json", json.dumps(shapes).encode())
