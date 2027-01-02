"""Convert the pinned 1214 basis to GLP v4. See README for provenance."""

import hashlib
import io
import struct
import sys
from pathlib import Path

import torch

if not __debug__:
    raise RuntimeError("assertions required")
source, path = map(Path, sys.argv[1:])
torch.set_num_threads(1)
raw = source.read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297"
)
fix = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
b = fix["basis"]
assert (
    fix["layer"] == 15
    and b.shape == (2, 20480)
    and b.dtype == torch.float32
    and b.isfinite().all()
)
err = (b.double() @ b.double().T - torch.eye(2)).abs().max().item()
assert err < 1e-6
print("torch", torch.__version__, "basis", b.shape, "Gram max err", err)


def string(s):
    v = s.encode()
    return struct.pack("<Q", len(v)) + v


def field(x):
    if isinstance(x, str):
        return struct.pack("<I", 8) + string(x)
    return struct.pack(
        {int: "<II", float: "<If", bool: "<I?"}[type(x)],
        {int: 4, float: 6, bool: 7}[type(x)],
        x,
    )


def payload():
    data = b.numpy().astype("<f4").tobytes()
    meta = {
        "general.architecture": "controlvector",
        "general.base_model.0.name": "DeepSeek-V4.1-Flash-1214",
        "glp.spec_version": 4,
        "glp.mode": "project",
        "glp.rank": 2,
        "glp.layer_ids_zero_based": "15",
        "glp.hook_point": "residual_stream_post_layer",
        "glp.stream_convention": "concat",
        "glp.alpha_default": 1.0,
        "glp.clamp": "none",
        "glp.orthonormal": True,
        "glp.content_sha256": hashlib.sha256(data).hexdigest(),
    }
    header = b"GGUF" + struct.pack("<IQQ", 3, 2, len(meta))
    header += b"".join(string(k) + field(v) for k, v in meta.items())
    for i, name in enumerate(["direction.15", "direction.15.1"]):
        header += string(name) + struct.pack("<IQIQ", 1, 20480, 0, i * 81920)
    return header + b"\0" * (-len(header) % 32) + data


assert (
    hashlib.sha256(payload()).hexdigest()
    == "9758c26fb654642909e8bb6d3a1070f995b1bca816b493c84e0a3235702dbb43"
)
if not path.exists():
    with path.open("xb") as f:
        f.write(payload())
assert path.read_bytes() == payload()
