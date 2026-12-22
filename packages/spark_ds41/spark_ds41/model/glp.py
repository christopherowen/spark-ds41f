# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLP steering: a weightless control vector projected off the residual stream.

A GLP file (GGUF Layer Projection; github.com/msuiche/weightless, spec
docs/spec/GLP.md, versions 1–4) holds per-layer unit write directions
``direction.<N>`` (and ``direction.<N>.<j>`` for rank ``k > 1``), optional v4
oblique read probes ``probe.<N>`` / ``probe.<N>.<j>``, optional v2 alpha
multipliers (``glp.dir_scales``, ``glp.layer_scales``), and optional v4
half-space clamping (``glp.clamp``), affine reference biases
(``glp.layer_biases``), and explicit multi-copy stream conventions
(``glp.stream_convention``).

Steering applies in FP32 before layer N + 1 reads Engram:

    h <- h - sum_{j=0}^{k-1} alpha_{N,j} * phi(w_{N,j} . h - b_{N,j}) * v_{N,j}

where ``w = v`` when ``probe.*`` is absent, ``b = 0`` when ``glp.layer_biases``
is absent, ``phi(x) = x`` when ``glp.clamp = "none"``, and
``phi(x) = max(0, x - tau_{N,j})`` when ``glp.clamp = "relu"``:

- ``residual_stream_post_layer`` (spec v1/v2/v3/v4): layer N's write folded into
  the hyper-connection streams under the resolved stream convention
  (``per_stream`` for legacy v1–v3 files omitting ``glp.stream_convention``, or
  the declared v4 ``single`` / ``mean`` / ``per_stream`` / ``concat``, defaulting
  to ``mean`` when omitted on v4 multi-copy models);
- ``hc_fold_pre_engram`` (spec v3/v4): layer N's folded streams projected under
  the stream convention (default ``mean``), together with layer N's companion
  attention output writer (``attn._o_proj`` output) before its fold.

The layer's write alone (``ffn_out_pre_residual``) is a different site, and a
file for it is refused.

Off unless WEIGHTLESS_STEER_PATH names a file and WEIGHTLESS_STEER_MODEL the
served model name it steers; one without the other stops the boot. Off, the
model has no steering module and its forward is unchanged. The reader is
fail-closed: a file this runtime cannot apply exactly stops the boot rather than
serving unsteered or steering at another site. The file's own layers and
``glp.alpha_default`` are applied as they are, except that
``WEIGHTLESS_STEER_ALPHA``, when set, replaces ``glp.alpha_default`` as the
served alpha (any value that is not a positive finite number stops the boot).
``WEIGHTLESS_STEER_LAYERS`` is not honoured.

On, steering is a property of rows. Each covered layer runs TileLang launches
(``tilelang/glp.py``) that fold and project the rows ``GLPSteering.rows`` marks,
in place, and leave every other row untouched. Only the rows of requests made to
the steered model name are marked (``spark_ds41.direct_io.weightless``): one
engine serves the model and its steered variant side by side, and a request to
the other names gets the same bits as with steering off.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger
from spark_ds41.model import sp_prefill
from spark_ds41.tilelang import glp as tilelang_glp
from spark_ds41.tilelang.collectives import RankOrderParts

logger = init_logger(__name__)

HOOK_POINT = "residual_stream_post_layer"
FOLD_HOOK_POINT = "hc_fold_pre_engram"
SPEC_VERSION = 1
RANK_SPEC_VERSION = 2
FOLD_SPEC_VERSION = 3
V4_SPEC_VERSION = 4
SUPPORTED_SPEC_VERSIONS = (
    SPEC_VERSION,
    RANK_SPEC_VERSION,
    FOLD_SPEC_VERSION,
    V4_SPEC_VERSION,
)
HOOK_MIN_VERSIONS = {
    HOOK_POINT: SPEC_VERSION,
    FOLD_HOOK_POINT: FOLD_SPEC_VERSION,
}
CLAMP_MODES = ("none", "relu")
STREAM_CONVENTIONS = tilelang_glp.STREAM_CONVENTIONS
# A direction's norm / orthonormal Gram matrix / biorthogonal W V^T may differ
# from identity by float32 export rounding, no more.
UNIT_NORM_TOLERANCE = 1e-3
BIORTHOGONAL_TOLERANCE = 1e-3
PROBE_NORM_WARN_THRESHOLD = 4.0

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_F32 = 0
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_DIRECTION = re.compile(r"direction\.(\d+)(?:\.(\d+))?")
_PROBE = re.compile(r"probe\.(\d+)(?:\.(\d+))?")


@dataclass(frozen=True)
class GLPSpec:
    """Validated GLP v1–v4 payload and metadata."""

    directions: dict[int, np.ndarray]  # layer -> [rank, width] float32
    probes: dict[int, np.ndarray] | None  # layer -> [rank, width] float32 or None
    biases: dict[int, np.ndarray]  # layer -> [rank] float32
    taus: dict[int, np.ndarray]  # layer -> [rank] float32
    alpha_default: float | None
    dir_scales: tuple[float, ...]
    layer_scales: dict[int, float]
    rank: int
    width: int
    hook_point: str
    clamp: str
    stream_convention: str
    spec_version: int
    oblique: bool
    has_biases: bool
    has_taus: bool
    file_sha256: str
    content_sha256: str | None
    probe_sha256: str | None
    prefix_cache_salt: str
    base_model: str
    orientation_margins: dict[tuple[int, int], float] | None


class _Cursor:
    def __init__(self, path: str, data: bytes):
        self.path = path
        self.data = data
        self.offset = 0

    def bytes(self, size: int) -> bytes:
        if self.offset + size > len(self.data):
            raise ValueError(f"{self.path}: truncated GGUF at byte {self.offset}")
        raw = self.data[self.offset : self.offset + size]
        self.offset += size
        return raw

    def take(self, fmt: str):
        values = struct.unpack(fmt, self.bytes(struct.calcsize(fmt)))
        return values[0] if len(values) == 1 else values

    def string(self) -> str:
        try:
            return self.bytes(self.take("<Q")).decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{self.path}: GGUF string is not UTF-8") from None

    def value(self, kind: int):
        if kind == _GGUF_STRING:
            return self.string()
        if kind == _GGUF_ARRAY:
            item, count = self.take("<IQ")
            if item == _GGUF_ARRAY:
                raise ValueError(f"{self.path}: nested GGUF arrays are not supported")
            return [self.value(item) for _ in range(count)]
        if kind not in _GGUF_SCALARS:
            raise ValueError(f"{self.path}: unknown GGUF value type {kind}")
        return self.take(_GGUF_SCALARS[kind])


def read_gguf(path: str) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """A GGUF v3 file's metadata and tensors, which must be 1-D float32.

    Anything else, and any byte past the last tensor's alignment, is refused.
    """
    data = Path(path).read_bytes()
    cursor = _Cursor(path, data)
    if cursor.bytes(4) != _GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")
    version = cursor.take("<I")
    if version != _GGUF_VERSION:
        raise ValueError(f"{path}: GGUF version {version}, expected {_GGUF_VERSION}")
    tensor_count, key_count = cursor.take("<QQ")

    metadata: dict[str, object] = {}
    for _ in range(key_count):
        key = cursor.string()
        if key in metadata:
            raise ValueError(f"{path}: duplicate GGUF key {key!r}")
        metadata[key] = cursor.value(cursor.take("<I"))

    infos = []
    for _ in range(tensor_count):
        name = cursor.string()
        dims = cursor.take(f"<{cursor.take('<I')}Q")
        dims = (dims,) if isinstance(dims, int) else dims
        kind, offset = cursor.take("<IQ")
        if kind != _GGUF_F32:
            raise ValueError(f"{path}: tensor {name} is GGML type {kind}, not F32")
        if len(dims) != 1:
            raise ValueError(f"{path}: tensor {name} has shape {dims}, not 1-D")
        infos.append((name, dims[0], offset))

    alignment = metadata.get("general.alignment", 32)
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
        raise ValueError(f"{path}: general.alignment is {alignment!r}")
    base = -(-cursor.offset // alignment) * alignment
    tensors: dict[str, np.ndarray] = {}
    end = base
    for name, count, offset in infos:
        if name in tensors:
            raise ValueError(f"{path}: duplicate tensor {name}")
        start = base + offset
        if start % alignment or start + 4 * count > len(data):
            raise ValueError(f"{path}: tensor {name} lies outside the file")
        tensors[name] = np.frombuffer(data, "<f4", count, start).copy()
        end = max(end, start + 4 * count)
    if len(data) - end >= alignment:
        raise ValueError(
            f"{path}: {len(data) - end} unexpected bytes after the last tensor"
        )
    return metadata, tensors


def _layer_list(text: str, what: str) -> list[int]:
    try:
        return sorted(int(item) for item in text.split(",") if item.strip())
    except ValueError:
        raise ValueError(f"{what} is not a comma list of layer ids: {text!r}") from None


def _parse_finite_float(raw: str, what: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{what} has non-numeric value {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{what} has non-finite value {raw!r}")
    return value


def _parse_dir_scales(raw: object, rank: int, path: str) -> tuple[float, ...]:
    if not isinstance(raw, str):
        raise ValueError(f"{path}: glp.dir_scales must be a comma-separated string, got {raw!r}")
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if len(items) != rank:
        raise ValueError(
            f"{path}: glp.dir_scales has {len(items)} value(s), expected {rank} (glp.rank)"
        )
    return tuple(
        _parse_finite_float(item, f"{path}: glp.dir_scales") for item in items
    )


def _parse_layer_scales(
    raw: object, layers: set[int], path: str
) -> dict[int, float]:
    if not isinstance(raw, str):
        raise ValueError(
            f"{path}: glp.layer_scales must be a comma-separated L:m string, got {raw!r}"
        )
    out: dict[int, float] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(
                f"{path}: glp.layer_scales entry {entry!r} is not L:m"
            )
        lhs, rhs = entry.split(":", 1)
        try:
            layer = int(lhs.strip())
        except ValueError:
            raise ValueError(
                f"{path}: glp.layer_scales has invalid layer id {lhs!r}"
            ) from None
        if layer in out:
            raise ValueError(f"{path}: glp.layer_scales duplicates layer {layer}")
        if layer not in layers:
            raise ValueError(
                f"{path}: glp.layer_scales names layer {layer}, which has no direction tensor"
            )
        out[layer] = _parse_finite_float(rhs.strip(), f"{path}: glp.layer_scales")
    return out


def _parse_coord_map(
    raw: object,
    key: str,
    layers: set[int],
    rank: int,
    path: str,
    *,
    allow_layer_broadcast: bool = False,
    require_full_rank: bool = False,
) -> dict[tuple[int, int], float]:
    """Parse comma-separated ``L:v`` (rank 1) or ``L.j:v`` (rank k) entries."""
    if not isinstance(raw, str):
        raise ValueError(f"{path}: {key} must be a comma-separated string, got {raw!r}")
    out: dict[tuple[int, int], float] = {}
    touched_layers: dict[int, set[int]] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(f"{path}: {key} entry {entry!r} is missing ':'")
        lhs, rhs = entry.split(":", 1)
        coord = lhs.strip()
        value = _parse_finite_float(rhs.strip(), f"{path}: {key}")
        if "." in coord:
            l_str, j_str = coord.split(".", 1)
            try:
                layer = int(l_str)
                dir_idx = int(j_str)
            except ValueError:
                raise ValueError(
                    f"{path}: {key} has invalid coordinate {coord!r}"
                ) from None
            if layer not in layers:
                raise ValueError(
                    f"{path}: {key} names layer {layer}, which has no direction tensor"
                )
            if not 0 <= dir_idx < rank:
                raise ValueError(
                    f"{path}: {key} coordinate {coord!r} is outside rank 0..{rank - 1}"
                )
            if (layer, dir_idx) in out:
                raise ValueError(f"{path}: {key} duplicates coordinate {coord!r}")
            out[(layer, dir_idx)] = value
            touched_layers.setdefault(layer, set()).add(dir_idx)
        else:
            try:
                layer = int(coord)
            except ValueError:
                raise ValueError(
                    f"{path}: {key} has invalid layer id {coord!r}"
                ) from None
            if layer not in layers:
                raise ValueError(
                    f"{path}: {key} names layer {layer}, which has no direction tensor"
                )
            if rank > 1 and not allow_layer_broadcast:
                raise ValueError(
                    f"{path}: {key} entry {entry!r} must use L.j:v syntax for rank {rank}"
                )
            for dir_idx in range(rank):
                if (layer, dir_idx) in out:
                    raise ValueError(f"{path}: {key} duplicates layer {layer}")
                out[(layer, dir_idx)] = value
                touched_layers.setdefault(layer, set()).add(dir_idx)
    if require_full_rank and rank > 1:
        expected = set(range(rank))
        for layer, seen in sorted(touched_layers.items()):
            if seen != expected:
                raise ValueError(
                    f"{path}: {key} for layer {layer} covers directions "
                    f"{sorted(seen)}, must cover all 0..{rank - 1}"
                )
    return out


def _canonical_tensor_name(prefix: str, layer: int, dir_idx: int) -> str:
    return f"{prefix}.{layer}" if dir_idx == 0 else f"{prefix}.{layer}.{dir_idx}"


def compute_prefix_cache_salt(
    *,
    tensors: dict[str, np.ndarray],
    layers: list[int],
    rank: int,
    oblique: bool,
    hook_point: str,
    stream_convention: str,
    clamp: str,
    alpha: float | None,
    alpha_default: float | None,
    dir_scales: tuple[float, ...],
    layer_scales: dict[int, float],
    biases: dict[int, np.ndarray],
    taus: dict[int, np.ndarray],
) -> str:
    """KV prefix-cache salt covering every GLP v4 behavioural parameter
    (docs/spec/GLP.md, Reader conformance #16)."""
    digest = hashlib.sha256()
    header = {
        "hook_point": hook_point,
        "stream_convention": stream_convention,
        "clamp": clamp,
        "rank": rank,
        "oblique": oblique,
        "alpha": alpha,
        "alpha_default": alpha_default,
        "dir_scales": list(dir_scales),
        "layer_scales": {str(layer): layer_scales[layer] for layer in sorted(layer_scales)},
        "layer_biases": {
            str(layer): [float(x) for x in biases[layer]]
            for layer in sorted(biases)
            if np.any(biases[layer] != 0.0)
        },
        "layer_taus": {
            str(layer): [float(x) for x in taus[layer]]
            for layer in sorted(taus)
            if np.any(taus[layer] != 0.0)
        },
    }
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    for layer in layers:
        for dir_idx in range(rank):
            name = _canonical_tensor_name("direction", layer, dir_idx)
            digest.update(tensors[name].tobytes())
    if oblique:
        digest.update(b"\0probe\0")
        for layer in layers:
            for dir_idx in range(rank):
                name = _canonical_tensor_name("probe", layer, dir_idx)
                digest.update(tensors[name].tobytes())
    return digest.hexdigest()


def load_glp(
    path: str,
    num_layers: int,
    hidden_size: int,
    hc_mult: int = 4,
    *,
    alpha_override: float | None = None,
) -> GLPSpec:
    """Read and validate a GLP v1–v4 GGUF file (fail-closed per docs/spec/GLP.md)."""
    metadata, tensors = read_gguf(path)

    mode = metadata.get("glp.mode")
    if mode != "project":
        raise ValueError(
            f"{path}: glp.mode is {mode!r}; this runtime projects ('project') "
            "and never adds a control vector (an absent mode means 'add')"
        )

    version = metadata.get("glp.spec_version")
    if type(version) is not int or version not in SUPPORTED_SPEC_VERSIONS:
        raise ValueError(
            f"{path}: glp.spec_version is {version!r}; this reader implements "
            f"versions {', '.join(str(v) for v in SUPPORTED_SPEC_VERSIONS)}"
        )

    hook = metadata.get("glp.hook_point")
    if not isinstance(hook, str) or hook not in HOOK_MIN_VERSIONS:
        raise ValueError(
            f"{path}: glp.hook_point is {hook!r}; this runtime applies at "
            f"{HOOK_POINT} or {FOLD_HOOK_POINT} only"
        )
    if version < HOOK_MIN_VERSIONS[hook]:
        raise ValueError(
            f"{path}: glp.hook_point {hook!r} requires glp.spec_version "
            f">= {HOOK_MIN_VERSIONS[hook]}, not {version!r}"
        )

    rank = metadata.get("glp.rank", 1)
    if type(rank) is not int or rank < 1:
        raise ValueError(f"{path}: glp.rank is {rank!r}; expected integer >= 1")
    if rank > 1 and version < RANK_SPEC_VERSION:
        raise ValueError(
            f"{path}: glp.rank={rank} requires glp.spec_version >= {RANK_SPEC_VERSION}, "
            f"not {version}"
        )
    for scale_key in ("glp.dir_scales", "glp.layer_scales"):
        if scale_key in metadata and version < RANK_SPEC_VERSION:
            raise ValueError(
                f"{path}: {scale_key} requires glp.spec_version >= {RANK_SPEC_VERSION}, "
                f"not {version}"
            )

    # Version 4 metadata gates.
    for v4_key in (
        "glp.clamp",
        "glp.stream_convention",
        "glp.orientation_margin",
        "glp.layer_biases",
        "glp.probe_sha256",
        "glp.clamp_tau",
        "glp.layer_taus",
    ):
        if v4_key in metadata and version < V4_SPEC_VERSION:
            raise ValueError(
                f"{path}: {v4_key} requires glp.spec_version >= {V4_SPEC_VERSION}, "
                f"not {version}"
            )

    clamp = metadata.get("glp.clamp", "none")
    if not isinstance(clamp, str) or clamp not in CLAMP_MODES:
        raise ValueError(
            f"{path}: glp.clamp is {clamp!r}; expected one of {CLAMP_MODES}"
        )

    declared_conv = metadata.get("glp.stream_convention")
    if declared_conv is not None:
        if not isinstance(declared_conv, str) or declared_conv not in STREAM_CONVENTIONS:
            raise ValueError(
                f"{path}: glp.stream_convention is {declared_conv!r}; expected one of "
                f"{STREAM_CONVENTIONS}"
            )
        if hook == FOLD_HOOK_POINT and declared_conv == "concat":
            raise ValueError(
                f"{path}: glp.stream_convention='concat' is incompatible with "
                f"glp.hook_point={FOLD_HOOK_POINT!r} (the companion attention writer "
                f"has width {hidden_size}, not {hc_mult * hidden_size})"
            )

    derived_at = metadata.get("glp.derived_at", hook)
    if derived_at != hook:
        logger.warning(
            "%s: transferred vector, derived at %s and applied at %s",
            path,
            derived_at,
            hook,
        )

    alpha = metadata.get("glp.alpha_default")
    if alpha is not None and (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
    ):
        raise ValueError(f"{path}: glp.alpha_default is {alpha!r}")
    alpha = float(alpha) if alpha is not None else None

    # Parse direction.* and probe.* tensors.
    raw_dirs: dict[int, dict[int, np.ndarray]] = {}
    raw_probes: dict[int, dict[int, np.ndarray]] = {}
    min_layer = 0 if (version >= V4_SPEC_VERSION and hook == HOOK_POINT) else 1

    for name, values in tensors.items():
        d_match = _DIRECTION.fullmatch(name)
        p_match = None if d_match is not None else _PROBE.fullmatch(name)
        if d_match is None and p_match is None:
            raise ValueError(
                f"{path}: tensor {name} is not a direction.<layer>[.<dir>] or "
                "probe.<layer>[.<dir>]"
            )
        is_probe = p_match is not None
        match = p_match if is_probe else d_match
        if is_probe and version < V4_SPEC_VERSION:
            raise ValueError(
                f"{path}: {name} requires glp.spec_version >= {V4_SPEC_VERSION}, "
                f"not {version}"
            )
        layer = int(match.group(1))
        if match.group(2) is not None:
            dir_idx = int(match.group(2))
            if dir_idx == 0:
                raise ValueError(
                    f"{path}: tensor {name} must omit '.0' for direction index 0"
                )
        else:
            dir_idx = 0
        if not min_layer <= layer < num_layers:
            if layer == 0:
                raise ValueError(
                    f"{path}: {name} is outside layers 1..{num_layers - 1} "
                    "(direction.0 cannot be expressed)"
                )
            raise ValueError(
                f"{path}: {name} is outside layers {min_layer}..{num_layers - 1}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: {name} is not finite")
        bucket = raw_probes if is_probe else raw_dirs
        bucket.setdefault(layer, {})[dir_idx] = values

    if not raw_dirs:
        raise ValueError(f"{path}: no direction tensors")

    # Resolve width and stream_convention.
    widths = {
        arr.size for per_layer in raw_dirs.values() for arr in per_layer.values()
    }
    if len(widths) != 1:
        raise ValueError(f"{path}: inconsistent direction widths {sorted(widths)}")
    width = next(iter(widths))
    if declared_conv is not None:
        stream_convention = declared_conv
        expected_width = (
            hc_mult * hidden_size if stream_convention == "concat" else hidden_size
        )
        if width != expected_width:
            raise ValueError(
                f"{path}: direction width {width} does not match "
                f"glp.stream_convention={stream_convention!r} width {expected_width}"
            )
    else:
        if width != hidden_size:
            raise ValueError(
                f"{path}: direction has width {width}, not {hidden_size} "
                "(glp.stream_convention is required when width != hidden_size)"
            )
        if hook == FOLD_HOOK_POINT or version >= V4_SPEC_VERSION:
            stream_convention = "mean"
        else:
            stream_convention = "per_stream"

    # Validate rank completeness, unit norm, and orthonormality for direction.*.
    expected_dirs = list(range(rank))
    oblique = bool(raw_probes)
    directions: dict[int, np.ndarray] = {}
    for layer in sorted(raw_dirs):
        js = raw_dirs[layer]
        if sorted(js) != expected_dirs:
            raise ValueError(
                f"{path}: layer {layer} has direction indices {sorted(js)}, "
                f"expected {expected_dirs} (glp.rank={rank})"
            )
        rows_list: list[np.ndarray] = []
        for j in expected_dirs:
            arr = js[j]
            norm = float(np.linalg.norm(arr.astype(np.float64)))
            if abs(norm - 1.0) > UNIT_NORM_TOLERANCE:
                tname = _canonical_tensor_name("direction", layer, j)
                raise ValueError(f"{path}: {tname} has norm {norm:.6f}, not 1")
            if rank == 1 and not oblique:
                rows_list.append((arr.astype(np.float64) / norm).astype(np.float32))
            else:
                rows_list.append(arr.astype(np.float32))
        mat = np.stack(rows_list, axis=0)  # [rank, width]
        directions[layer] = mat

    if rank > 1:
        if metadata.get("glp.orthonormal") is not True:
            raise ValueError(
                f"{path}: rank-{rank} vector requires glp.orthonormal=true"
            )
        eye = np.eye(rank, dtype=np.float64)
        for layer, mat in directions.items():
            mat64 = mat.astype(np.float64)
            err = float(np.abs(mat64 @ mat64.T - eye).max())
            if err > UNIT_NORM_TOLERANCE:
                raise ValueError(
                    f"{path}: layer {layer} basis is not orthonormal "
                    f"(max |V V^T - I| = {err:.6f} > {UNIT_NORM_TOLERANCE})"
                )

    # Validate probe.* (oblique projection) if present.
    probes: dict[int, np.ndarray] | None = None
    if oblique:
        if sorted(raw_probes) != sorted(directions):
            raise ValueError(
                f"{path}: probe.* layers {sorted(raw_probes)} do not match "
                f"direction.* layers {sorted(directions)} (mixed orthogonal/oblique "
                "files are refused)"
            )
        probes = {}
        eye = np.eye(rank, dtype=np.float64)
        for layer in sorted(directions):
            pjs = raw_probes[layer]
            if sorted(pjs) != expected_dirs:
                raise ValueError(
                    f"{path}: layer {layer} probe indices {sorted(pjs)} do not match "
                    f"direction indices {expected_dirs}"
                )
            p_rows: list[np.ndarray] = []
            for j in expected_dirs:
                arr = pjs[j]
                tname = _canonical_tensor_name("probe", layer, j)
                if arr.size != width:
                    raise ValueError(
                        f"{path}: {tname} has width {arr.size}, expected {width}"
                    )
                norm = float(np.linalg.norm(arr.astype(np.float64)))
                if norm == 0.0:
                    raise ValueError(f"{path}: {tname} is all-zero")
                if norm > PROBE_NORM_WARN_THRESHOLD:
                    logger.warning(
                        "%s: %s has large probe norm %.4f (> %.1f)",
                        path,
                        tname,
                        norm,
                        PROBE_NORM_WARN_THRESHOLD,
                    )
                p_rows.append(arr.astype(np.float32))
            pmat = np.stack(p_rows, axis=0)
            vmat64 = directions[layer].astype(np.float64)
            pmat64 = pmat.astype(np.float64)
            biorth_err = float(np.abs(pmat64 @ vmat64.T - eye).max())
            if biorth_err > BIORTHOGONAL_TOLERANCE:
                raise ValueError(
                    f"{path}: layer {layer} probe/direction pair is not biorthogonal "
                    f"(max |W V^T - I| = {biorth_err:.6f} > {BIORTHOGONAL_TOLERANCE})"
                )
            probes[layer] = pmat
    elif "glp.probe_sha256" in metadata:
        raise ValueError(
            f"{path}: glp.probe_sha256 is present without any probe.* tensors"
        )

    layer_set = set(directions)
    sorted_layers = sorted(directions)

    # Cross-check layer_ids_zero_based.
    declared = metadata.get("glp.layer_ids_zero_based")
    if declared is not None and _layer_list(str(declared), path) != sorted_layers:
        raise ValueError(
            f"{path}: glp.layer_ids_zero_based {declared!r} disagrees with the "
            f"direction tensors {sorted_layers}; re-export the file"
        )

    # Parse v2 scales.
    dir_scales = (
        _parse_dir_scales(metadata["glp.dir_scales"], rank, path)
        if "glp.dir_scales" in metadata
        else (1.0,) * rank
    )
    layer_scales = (
        _parse_layer_scales(metadata["glp.layer_scales"], layer_set, path)
        if "glp.layer_scales" in metadata
        else {}
    )

    # Parse v4 layer_biases.
    biases: dict[int, np.ndarray] = {
        layer: np.zeros((rank,), dtype=np.float32) for layer in sorted_layers
    }
    has_biases = False
    if "glp.layer_biases" in metadata:
        bias_map = _parse_coord_map(
            metadata["glp.layer_biases"],
            "glp.layer_biases",
            layer_set,
            rank,
            path,
            allow_layer_broadcast=False,
            require_full_rank=True,
        )
        for (layer, j), val in bias_map.items():
            biases[layer][j] = np.float32(val)
            if val != 0.0:
                has_biases = True

    # Parse experimental v4 clamp_tau / layer_taus (fail closed on negative or non-relu).
    taus: dict[int, np.ndarray] = {
        layer: np.zeros((rank,), dtype=np.float32) for layer in sorted_layers
    }
    has_taus = False
    if "glp.clamp_tau" in metadata or "glp.layer_taus" in metadata:
        if clamp != "relu":
            raise ValueError(
                f"{path}: glp.clamp_tau / glp.layer_taus require glp.clamp='relu', "
                f"not {clamp!r}"
            )
    if "glp.clamp_tau" in metadata:
        raw_tau = metadata["glp.clamp_tau"]
        if (
            isinstance(raw_tau, bool)
            or not isinstance(raw_tau, (int, float))
            or not math.isfinite(float(raw_tau))
            or float(raw_tau) < 0.0
        ):
            raise ValueError(
                f"{path}: glp.clamp_tau is {raw_tau!r}; tau must be finite and >= 0"
            )
        tau_val = float(raw_tau)
        for layer in sorted_layers:
            taus[layer].fill(np.float32(tau_val))
        if tau_val > 0.0:
            has_taus = True
    if "glp.layer_taus" in metadata:
        tau_map = _parse_coord_map(
            metadata["glp.layer_taus"],
            "glp.layer_taus",
            layer_set,
            rank,
            path,
            allow_layer_broadcast=True,
            require_full_rank=False,
        )
        for (layer, j), val in tau_map.items():
            if val < 0.0:
                raise ValueError(
                    f"{path}: glp.layer_taus has negative tau {val} at layer {layer}.{j}"
                )
            taus[layer][j] = np.float32(val)
            if val > 0.0:
                has_taus = True

    # Validate v4 orientation_margin (or warn when absent under clamp=relu).
    orientation_margins: dict[tuple[int, int], float] | None = None
    if "glp.orientation_margin" in metadata:
        margin_map = _parse_coord_map(
            metadata["glp.orientation_margin"],
            "glp.orientation_margin",
            layer_set,
            rank,
            path,
            allow_layer_broadcast=False,
            require_full_rank=False,
        )
        for (layer, j), margin in sorted(margin_map.items()):
            if margin <= 0.0:
                raise ValueError(
                    f"{path}: glp.orientation_margin at layer {layer}.{j} is "
                    f"{margin}; every orientation margin must be > 0"
                )
        orientation_margins = margin_map
    elif clamp == "relu":
        logger.warning(
            "%s: glp.clamp='relu' without glp.orientation_margin attestation; "
            "row sign orientation cannot be verified from tensors alone",
            path,
        )

    # Verify content_sha256 (grouped canonical order: directions || probes) and probe_sha256.
    content_sha256 = metadata.get("glp.content_sha256")
    if content_sha256 is not None:
        if not isinstance(content_sha256, str) or not content_sha256:
            raise ValueError(f"{path}: glp.content_sha256 is {content_sha256!r}")
        digest = hashlib.sha256()
        for layer in sorted_layers:
            for j in range(rank):
                digest.update(
                    tensors[_canonical_tensor_name("direction", layer, j)].tobytes()
                )
        if oblique:
            for layer in sorted_layers:
                for j in range(rank):
                    digest.update(
                        tensors[_canonical_tensor_name("probe", layer, j)].tobytes()
                    )
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != content_sha256.lower():
            raise ValueError(
                f"{path}: glp.content_sha256 {content_sha256!r} disagrees with "
                f"direction/probe tensors ({actual_sha256})"
            )
        content_sha256 = content_sha256.lower()

    probe_sha256 = metadata.get("glp.probe_sha256")
    if probe_sha256 is not None:
        if not isinstance(probe_sha256, str) or not probe_sha256:
            raise ValueError(f"{path}: glp.probe_sha256 is {probe_sha256!r}")
        p_digest = hashlib.sha256()
        for layer in sorted_layers:
            for j in range(rank):
                p_digest.update(
                    tensors[_canonical_tensor_name("probe", layer, j)].tobytes()
                )
        actual_probe_sha256 = p_digest.hexdigest()
        if actual_probe_sha256 != probe_sha256.lower():
            raise ValueError(
                f"{path}: glp.probe_sha256 {probe_sha256!r} disagrees with "
                f"probe tensors ({actual_probe_sha256})"
            )
        probe_sha256 = probe_sha256.lower()

    file_sha256 = _file_sha256(path)
    served_alpha = alpha_override if alpha_override is not None else alpha
    prefix_cache_salt = compute_prefix_cache_salt(
        tensors=tensors,
        layers=sorted_layers,
        rank=rank,
        oblique=oblique,
        hook_point=hook,
        stream_convention=stream_convention,
        clamp=clamp,
        alpha=served_alpha,
        alpha_default=alpha,
        dir_scales=dir_scales,
        layer_scales=layer_scales,
        biases=biases,
        taus=taus,
    )
    base_model = (
        f"{metadata.get('general.base_model.0.name')}"
        f"@{metadata.get('general.base_model.0.version')}"
    )
    logger.info(
        "GLP file %s: sha256=%s content_sha256=%s spec_version=%d rank=%d "
        "directions=%d layers=%s hook=%s stream=%s clamp=%s oblique=%s "
        "biases=%s alpha_default=%s base=%s salt=%s",
        path,
        file_sha256[:16],
        content_sha256[:16] if content_sha256 else "none",
        version,
        rank,
        len(directions),
        sorted_layers,
        hook,
        stream_convention,
        clamp,
        oblique,
        has_biases,
        alpha,
        base_model,
        prefix_cache_salt[:16],
    )
    return GLPSpec(
        directions=directions,
        probes=probes,
        biases=biases,
        taus=taus,
        alpha_default=alpha,
        dir_scales=dir_scales,
        layer_scales=layer_scales,
        rank=rank,
        width=width,
        hook_point=hook,
        clamp=clamp,
        stream_convention=stream_convention,
        spec_version=version,
        oblique=oblique,
        has_biases=has_biases,
        has_taus=has_taus,
        file_sha256=file_sha256,
        content_sha256=content_sha256,
        probe_sha256=probe_sha256,
        prefix_cache_salt=prefix_cache_salt,
        base_model=base_model,
        orientation_margins=orientation_margins,
    )


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _alpha_override(raw: str | None) -> float | None:
    """The served alpha ``WEIGHTLESS_STEER_ALPHA`` asks for, or None when unset."""
    if raw is None:
        return None
    try:
        alpha = float(raw)
    except ValueError:
        raise ValueError(
            f"WEIGHTLESS_STEER_ALPHA is not a number: {raw!r}"
        ) from None
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(
            f"WEIGHTLESS_STEER_ALPHA is {raw!r}; the served alpha must be a "
            "positive finite number"
        )
    return alpha


def read_glp(
    path: str, num_layers: int, hidden_size: int, hc_mult: int = 4
) -> tuple[dict[int, np.ndarray], float | None]:
    """The file's unit directions by layer, and its ``glp.alpha_default``.

    For rank-1 files, each layer entry is 1-D ``[width]``; for rank-k files,
    each layer entry is 2-D ``[rank, width]``.

    Refuses whatever this reader cannot apply exactly (spec, Reader
    conformance): another mode, spec version, hook point, clamp mode, or stream
    convention; non-orthonormal rank-k bases; non-biorthogonal oblique probes;
    negative taus or non-positive orientation margins; a layer outside the model;
    a direction/probe of wrong width or not finite; or a layer list / content
    digest that disagrees with the tensors.
    """
    spec = load_glp(path, num_layers, hidden_size, hc_mult)
    if spec.rank == 1:
        dirs = {layer: mat[0] for layer, mat in spec.directions.items()}
    else:
        dirs = dict(spec.directions)
    return dirs, spec.alpha_default


class GLPSteering(nn.Module):
    """Steers the marked rows of a covered layer's outputs, in place."""

    def __init__(
        self,
        directions: torch.Tensor,
        alpha: float,
        hc_mult: int,
        layers: list[int],
        max_tokens: int,
        *,
        hook_point: str = HOOK_POINT,
        stream_convention: str | None = None,
        clamp: str = "none",
        probes: torch.Tensor | None = None,
        biases: torch.Tensor | None = None,
        taus: torch.Tensor | None = None,
        layer_alphas: torch.Tensor | None = None,
        prefix_cache_salt: str | None = None,
    ):
        super().__init__()
        if hook_point not in HOOK_MIN_VERSIONS:
            raise ValueError(f"Unsupported GLP hook_point {hook_point!r}")
        if clamp not in CLAMP_MODES:
            raise ValueError(f"Unsupported GLP clamp {clamp!r}")
        if stream_convention is None:
            stream_convention = (
                "mean" if hook_point == FOLD_HOOK_POINT else "per_stream"
            )
        if stream_convention not in STREAM_CONVENTIONS:
            raise ValueError(f"Unsupported GLP stream_convention {stream_convention!r}")
        if hook_point == FOLD_HOOK_POINT and stream_convention == "concat":
            raise ValueError(
                f"GLP hook_point {hook_point!r} does not support stream_convention='concat'"
            )
        if directions.ndim == 2:
            num_layers, dir_width = directions.shape
            rank = 1
        elif directions.ndim == 3:
            num_layers, rank, dir_width = directions.shape
        else:
            raise ValueError(
                f"GLP directions must be 2-D or 3-D, got {list(directions.shape)}"
            )
        if stream_convention == "concat":
            if dir_width % hc_mult != 0:
                raise ValueError(
                    f"GLP concat direction width {dir_width} is not divisible by "
                    f"hc_mult {hc_mult}"
                )
            hidden_size = dir_width // hc_mult
        else:
            hidden_size = dir_width

        self.hc_mult = hc_mult
        self.rank = rank
        self.dir_width = dir_width
        self.hidden_size = hidden_size
        self.hook_point = hook_point
        self.stream_convention = stream_convention
        self.clamp = clamp
        self.clamp_relu = clamp == "relu"
        self.mean_streams = stream_convention == "mean"
        self.steer_attn_enabled = hook_point == FOLD_HOOK_POINT
        self.oblique = probes is not None
        self.prefix_cache_salt = prefix_cache_salt

        # Per-layer, per-direction alphas; when layer_alphas is omitted, every
        # covered layer uses the scalar `alpha`.
        if layer_alphas is None:
            eff_alphas = torch.zeros((num_layers, rank), dtype=torch.float32)
            for layer in layers:
                eff_alphas[layer].fill_(alpha)
            self._uses_scalar_alpha = rank == 1
        else:
            eff_alphas = layer_alphas.to(dtype=torch.float32)
            if eff_alphas.shape != (num_layers, rank):
                raise ValueError(
                    f"GLP layer_alphas shape {list(eff_alphas.shape)} != "
                    f"({num_layers}, {rank})"
                )
            self._uses_scalar_alpha = False

        # Conformance #10: alpha = 0 is a strict no-op (no hooks/launches).
        active_layers = [
            layer
            for layer in layers
            if bool((eff_alphas[layer] != 0.0).any())
        ]
        self._noop = len(active_layers) == 0
        self.layers = frozenset(active_layers)

        # Registered non-persistent buffers so state_dict() stays empty and
        # captured CUDA graphs read GPU buffer addresses.
        self.register_buffer("directions", directions, persistent=False)
        if probes is not None:
            if probes.shape != directions.shape:
                raise ValueError(
                    f"GLP probes shape {list(probes.shape)} != directions shape "
                    f"{list(directions.shape)}"
                )
            self.register_buffer("probes", probes, persistent=False)
        else:
            self.probes = None

        bias_buf = (
            torch.zeros((num_layers, rank), dtype=torch.float32)
            if biases is None
            else biases.to(dtype=torch.float32)
        )
        if bias_buf.shape != (num_layers, rank):
            raise ValueError(
                f"GLP biases shape {list(bias_buf.shape)} != ({num_layers}, {rank})"
            )
        tau_buf = (
            torch.zeros((num_layers, rank), dtype=torch.float32)
            if taus is None
            else taus.to(dtype=torch.float32)
        )
        if tau_buf.shape != (num_layers, rank):
            raise ValueError(
                f"GLP taus shape {list(tau_buf.shape)} != ({num_layers}, {rank})"
            )
        self.has_biases = bool((bias_buf != 0.0).any() or (tau_buf != 0.0).any())
        # Under ReLU, max(0, (w.h - b) - tau) == max(0, w.h - (b + tau)); under
        # clamp='none', taus are strictly 0 so read_biases == biases exactly.
        read_biases = bias_buf + tau_buf if self.clamp_relu else bias_buf
        self.register_buffer("biases", bias_buf, persistent=False)
        self.register_buffer("taus", tau_buf, persistent=False)
        self.register_buffer("read_biases", read_biases, persistent=False)
        self.register_buffer("layer_alphas", eff_alphas, persistent=False)

        # A tensor, not a Python float, which would be a graph constant.
        self.register_buffer(
            "alpha", torch.tensor([alpha], dtype=torch.float32), persistent=False
        )
        # The step's row marks (int32, 0 or 1): the model state marks the rows of
        # requests made to the steered model name, in place before every step, so
        # a captured graph reads the replayed step's.
        self.register_buffer(
            "rows", torch.zeros(max_tokens, dtype=torch.int32), persistent=False
        )
        # True when the current step schedules at least one steered request (or
        # during standalone CUDA-graph capture); eager steps and unsteered
        # specialized CUDA graphs skip the per-layer glp_steer launches.
        self.step_active: bool = True
        self.capture_enabled: bool | None = None

    def _is_legacy_v1(self) -> bool:
        return (
            self.hook_point == HOOK_POINT
            and self.stream_convention == "per_stream"
            and self.rank == 1
            and not self.clamp_relu
            and not self.oblique
            and not self.has_biases
            and self._uses_scalar_alpha
        )

    def _is_legacy_v3(self) -> bool:
        return (
            self.hook_point == FOLD_HOOK_POINT
            and self.stream_convention == "mean"
            and self.rank == 1
            and not self.clamp_relu
            and not self.oblique
            and not self.has_biases
            and self._uses_scalar_alpha
        )

    def _should_launch(self) -> bool:
        if self._noop:
            return False
        if self.capture_enabled is not None:
            return self.capture_enabled
        if self.step_active:
            return True
        return bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )

    def declare_kernels(self) -> None:
        """The steering of the model's streams, for a layer's write and, when
        sequence-parallel steps hand it on unreduced, for the ranks' parts."""
        if self._noop:
            return
        worlds = [1]
        if sp_prefill.unreduced_enabled():
            from vllm.distributed import get_tensor_model_parallel_world_size

            world = get_tensor_model_parallel_world_size()
            if world > 1:
                worlds.append(world)
        if self._is_legacy_v1():
            tilelang_glp.declare(self.hc_mult, self.hidden_size, tuple(worlds))
        elif self._is_legacy_v3():
            tilelang_glp.declare(
                self.hc_mult,
                self.hidden_size,
                tuple(worlds),
                mean_streams=True,
            )
        else:
            tilelang_glp.declare(
                self.hc_mult,
                self.hidden_size,
                tuple(worlds),
                stream_convention=self.stream_convention,
                rank=self.rank,
                clamp_relu=self.clamp_relu,
                include_write=self.steer_attn_enabled,
            )

    def step_rows(self, num_tokens: int) -> torch.Tensor:
        """The marks of a step's ``num_tokens`` rows, a view of ``rows``."""
        if num_tokens > self.rows.shape[0]:
            raise ValueError(
                f"GLP steering marks at most {self.rows.shape[0]} rows, "
                f"not {num_tokens}"
            )
        return self.rows[:num_tokens]

    def _layer_alpha(self, layer: int) -> torch.Tensor:
        return self.alpha if self._uses_scalar_alpha else self.layer_alphas[layer]

    def steer_attn(
        self,
        layer: int,
        hidden_states,
        rows: torch.Tensor | None,
    ) -> None:
        """Steer layer ``layer``'s attention write in place when ``hook_point``
        is ``hc_fold_pre_engram``."""
        if not self.steer_attn_enabled or layer not in self.layers or rows is None:
            return
        if isinstance(hidden_states, RankOrderParts):
            if not self._should_launch():
                return
            hidden_states.finish()
            parts = (
                hidden_states.sum().unsqueeze(0)
                if hidden_states.addend is not None
                or hidden_states.packed.ndim != 3
                else hidden_states.packed
            )
        else:
            parts = hidden_states.unsqueeze(0)
        tokens = rows.shape[0]
        if (
            parts.dtype != torch.bfloat16
            or parts.shape[1:] != (tokens, self.hidden_size)
        ):
            raise ValueError(
                f"GLP attention steering takes [world, T, {self.hidden_size}] "
                f"BF16 writes with a mark per row, not write {list(parts.shape)} "
                f"{parts.dtype} and marks {list(rows.shape)}"
            )
        if not self._should_launch():
            return
        alpha_buf = self._layer_alpha(layer)
        if self._is_legacy_v3():
            tilelang_glp.glp_steer_write(
                parts,
                rows,
                self.directions[layer],
                alpha_buf,
            )
        else:
            tilelang_glp.glp_steer_write(
                parts,
                rows,
                self.directions[layer],
                alpha_buf,
                probe=None if self.probes is None else self.probes[layer],
                bias=self.read_biases[layer] if self.has_biases else None,
                clamp_relu=self.clamp_relu,
            )

    def steer(
        self,
        layer: int,
        hidden_states,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        rows: torch.Tensor,
    ) -> None:
        """Steer layer ``layer``'s outputs in the rows ``rows`` marks.

        A marked row's write is folded into its streams and projected, and the
        result left as its ``residual``, with ``res_mix`` the identity and
        ``post_mix`` zero, so the next layer's fold gives it back. Other rows, and
        every row of a layer the file does not cover, are untouched.
        """
        if layer not in self.layers:
            return
        if isinstance(hidden_states, RankOrderParts):
            if not self._should_launch():
                return
            hidden_states.finish()
            parts = (
                hidden_states.sum().unsqueeze(0)
                if hidden_states.addend is not None
                or hidden_states.packed.ndim != 3
                else hidden_states.packed
            )
        else:
            parts = hidden_states.unsqueeze(0)
        tokens = residual.shape[0]
        if (
            residual.dtype != torch.bfloat16
            or residual.shape[1:] != (self.hc_mult, self.hidden_size)
            or parts.shape[1:] != (tokens, self.hidden_size)
            or rows.shape != (tokens,)
        ):
            raise ValueError(
                f"GLP steering takes [T, {self.hc_mult}, {self.hidden_size}] "
                f"BF16 streams with a write and a mark per row, not streams "
                f"{list(residual.shape)} {residual.dtype}, write {list(parts.shape)} "
                f"and marks {list(rows.shape)}"
            )
        if not self._should_launch():
            return
        alpha_buf = self._layer_alpha(layer)
        if self._is_legacy_v1():
            tilelang_glp.glp_steer(
                parts,
                residual,
                post_mix,
                res_mix,
                rows,
                self.directions[layer],
                alpha_buf,
            )
        elif self._is_legacy_v3():
            tilelang_glp.glp_steer(
                parts,
                residual,
                post_mix,
                res_mix,
                rows,
                self.directions[layer],
                alpha_buf,
                True,
            )
        else:
            tilelang_glp.glp_steer(
                parts,
                residual,
                post_mix,
                res_mix,
                rows,
                self.directions[layer],
                alpha_buf,
                probe=None if self.probes is None else self.probes[layer],
                bias=self.read_biases[layer] if self.has_biases else None,
                stream_convention=self.stream_convention,
                clamp_relu=self.clamp_relu,
            )


def glp_steering(
    num_layers: int, hidden_size: int, hc_mult: int, max_tokens: int
) -> GLPSteering | None:
    """The steering WEIGHTLESS_STEER_PATH and WEIGHTLESS_STEER_MODEL ask for, or
    None when neither is set."""
    path, model = envs.WEIGHTLESS_STEER_PATH, envs.WEIGHTLESS_STEER_MODEL
    if path is None and model is None:
        return None
    if path is None or model is None:
        raise ValueError(
            "GLP steering needs both WEIGHTLESS_STEER_PATH (the GLP file) and "
            "WEIGHTLESS_STEER_MODEL (the served model name it steers), not "
            f"WEIGHTLESS_STEER_PATH={path!r} and WEIGHTLESS_STEER_MODEL={model!r}"
        )
    override = _alpha_override(envs.WEIGHTLESS_STEER_ALPHA)
    spec = load_glp(
        path, num_layers, hidden_size, hc_mult, alpha_override=override
    )
    if spec.alpha_default is None:
        raise ValueError(f"{path}: no glp.alpha_default")
    alpha = override if override is not None else spec.alpha_default
    layers = sorted(spec.directions)

    if spec.rank == 1:
        stack = torch.zeros((num_layers, spec.width), dtype=torch.float32)
        for layer in layers:
            stack[layer] = torch.from_numpy(spec.directions[layer][0])
        probe_stack = None
        if spec.probes is not None:
            probe_stack = torch.zeros((num_layers, spec.width), dtype=torch.float32)
            for layer in layers:
                probe_stack[layer] = torch.from_numpy(spec.probes[layer][0])
    else:
        stack = torch.zeros((num_layers, spec.rank, spec.width), dtype=torch.float32)
        for layer in layers:
            stack[layer] = torch.from_numpy(spec.directions[layer])
        probe_stack = None
        if spec.probes is not None:
            probe_stack = torch.zeros(
                (num_layers, spec.rank, spec.width), dtype=torch.float32
            )
            for layer in layers:
                probe_stack[layer] = torch.from_numpy(spec.probes[layer])

    bias_stack = torch.zeros((num_layers, spec.rank), dtype=torch.float32)
    tau_stack = torch.zeros((num_layers, spec.rank), dtype=torch.float32)
    for layer in layers:
        bias_stack[layer] = torch.from_numpy(spec.biases[layer])
        tau_stack[layer] = torch.from_numpy(spec.taus[layer])

    has_scales = any(s != 1.0 for s in spec.dir_scales) or any(
        s != 1.0 for s in spec.layer_scales.values()
    )
    layer_alphas: torch.Tensor | None = None
    if spec.rank > 1 or has_scales:
        layer_alphas = torch.zeros((num_layers, spec.rank), dtype=torch.float32)
        dir_scales_t = torch.tensor(spec.dir_scales, dtype=torch.float32)
        for layer in layers:
            layer_scale = spec.layer_scales.get(layer, 1.0)
            layer_alphas[layer] = float(alpha * layer_scale) * dir_scales_t

    logger.info(
        "GLP steering on (%s, spec_version=%d, rank=%d, stream=%s, clamp=%s, "
        "oblique=%s): alpha=%s (alpha_default=%s, source=%s), layers=%d %s, "
        "file_sha256=%s, content_sha256=%s, salt=%s, requests to %r",
        spec.hook_point,
        spec.spec_version,
        spec.rank,
        spec.stream_convention,
        spec.clamp,
        spec.oblique,
        alpha,
        spec.alpha_default,
        "override" if override is not None else "file",
        len(layers),
        layers,
        spec.file_sha256[:16],
        spec.content_sha256[:16] if spec.content_sha256 else "none",
        spec.prefix_cache_salt[:16],
        model,
    )
    return GLPSteering(
        stack,
        alpha,
        hc_mult,
        layers,
        max_tokens,
        hook_point=spec.hook_point,
        stream_convention=spec.stream_convention,
        clamp=spec.clamp,
        probes=probe_stack,
        biases=bias_stack if spec.has_biases else None,
        taus=tau_stack if spec.has_taus else None,
        layer_alphas=layer_alphas,
        prefix_cache_salt=spec.prefix_cache_salt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check a GLP file against this runtime's reader without serving."
    )
    parser.add_argument("path")
    parser.add_argument("--num-layers", type=int, default=40)
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--hc-mult", type=int, default=4)
    args = parser.parse_args()
    metadata, _ = read_gguf(args.path)
    override = _alpha_override(envs.WEIGHTLESS_STEER_ALPHA)
    spec = load_glp(
        args.path,
        args.num_layers,
        args.hidden_size,
        args.hc_mult,
        alpha_override=override,
    )
    alpha = override if override is not None else spec.alpha_default
    for key in sorted(metadata):
        print(f"{key} = {metadata[key]!r}")
    print(
        f"directions: {len(spec.directions)}, rank {spec.rank}, width {spec.width}, "
        f"layers {sorted(spec.directions)}, hook {spec.hook_point}, "
        f"spec_version {spec.spec_version}, stream {spec.stream_convention}, "
        f"clamp {spec.clamp}, oblique {spec.oblique}, biases {spec.has_biases}, "
        f"alpha {alpha} (default {spec.alpha_default}), "
        f"file_sha256 {spec.file_sha256}, salt {spec.prefix_cache_salt}"
    )


if __name__ == "__main__":
    main()
