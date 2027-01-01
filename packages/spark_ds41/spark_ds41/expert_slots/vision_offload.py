# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-demand fast NVMe offload for the DeepSeek-V4.1 vision tower and aligner.

When expert offloading is active (TP1/TP2 on 128 GB GB10), keeping the BF16
vision tower and aligner resident consumes 925.6 MiB (TP1) / 463.4 MiB (TP2)
during text-only serving (~54 permanent routed expert slots). This module
serializes the rank's ready-to-run sharded ``vision`` + ``aligner`` parameters
into one 4 KiB-aligned sequential binary file at load time, releases the GPU
weights (0 MiB resident while idle), and streams them back on demand via
pipelined ``O_DIRECT`` ``io_uring`` ``READ_FIXED`` + overlapped H2D copy
(~14.5 GB/s on Gen5 NVMe) with strict 0-ULP bit-exactness.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import mmap
import os
import struct
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .cache import (
    PAGE_BYTES,
    _align_up,
    _fadvise_dontneed_fd,
    alloc_pinned_aligned,
)

logger = logging.getLogger(__name__)

VISION_PACK_MAGIC = b"DS41VIS1"
VISION_PACK_VERSION = 1
VISION_PACK_HEADER_BYTES = PAGE_BYTES
_TENSOR_ALIGN_BYTES = 256
_SPOT_SLICE_BYTES = 4096

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
}


@dataclass(frozen=True)
class _VisionParamSpec:
    owner_key: str
    full_name: str
    parent: nn.Module
    attr_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    nbytes: int


def _resolve_owner_attr(root: nn.Module, name: str) -> tuple[nn.Module, str]:
    parts = name.split(".")
    cur: nn.Module = root
    for part in parts[:-1]:
        cur = getattr(cur, part)
    return cur, parts[-1]


def _collect_specs(
    vision: nn.Module, aligner: nn.Module
) -> tuple[list[_VisionParamSpec], int, torch.device]:
    specs: list[_VisionParamSpec] = []
    cursor = 0
    device: torch.device | None = None
    for owner_key, root in (("vision", vision), ("aligner", aligner)):
        for full_name, param in root.named_parameters():
            if param.is_meta:
                continue
            if device is None:
                device = param.device
            t = param.detach()
            nbytes = int(t.numel()) * int(t.element_size())
            offset = _align_up(cursor, _TENSOR_ALIGN_BYTES)
            parent, attr = _resolve_owner_attr(root, full_name)
            specs.append(
                _VisionParamSpec(
                    owner_key=owner_key,
                    full_name=f"{owner_key}.{full_name}",
                    parent=parent,
                    attr_name=attr,
                    shape=tuple(int(d) for d in t.shape),
                    dtype=t.dtype,
                    offset=offset,
                    nbytes=nbytes,
                )
            )
            cursor = offset + nbytes
    body_bytes = _align_up(max(PAGE_BYTES, cursor), PAGE_BYTES)
    return specs, body_bytes, (device or torch.device("cpu"))


def _compute_spot_digest_from_params(specs: list[_VisionParamSpec]) -> str:
    h = hashlib.sha256()
    if not specs:
        return h.hexdigest()
    sample_indices = sorted({0, len(specs) // 3, (2 * len(specs)) // 3, len(specs) - 1})
    for idx in sample_indices:
        sp = specs[idx]
        p = getattr(sp.parent, sp.attr_name)
        flat = p.detach().contiguous().view(torch.uint8).reshape(-1)
        head = flat[: min(_SPOT_SLICE_BYTES, flat.numel())].cpu().numpy().tobytes()
        tail = (
            flat[max(0, flat.numel() - _SPOT_SLICE_BYTES) :].cpu().numpy().tobytes()
        )
        h.update(sp.full_name.encode("utf-8"))
        h.update(struct.pack("<QQ", sp.offset, sp.nbytes))
        h.update(head)
        h.update(tail)
    return h.hexdigest()


def _compute_spot_digest_from_file(
    fd: int, specs: list[_VisionParamSpec]
) -> str:
    h = hashlib.sha256()
    if not specs:
        return h.hexdigest()
    sample_indices = sorted({0, len(specs) // 3, (2 * len(specs)) // 3, len(specs) - 1})
    for idx in sample_indices:
        sp = specs[idx]
        head_len = min(_SPOT_SLICE_BYTES, sp.nbytes)
        tail_len = min(_SPOT_SLICE_BYTES, sp.nbytes)
        head = os.pread(fd, head_len, VISION_PACK_HEADER_BYTES + sp.offset)
        tail_off = VISION_PACK_HEADER_BYTES + sp.offset + max(0, sp.nbytes - tail_len)
        tail = os.pread(fd, tail_len, tail_off)
        h.update(sp.full_name.encode("utf-8"))
        h.update(struct.pack("<QQ", sp.offset, sp.nbytes))
        h.update(head)
        h.update(tail)
    return h.hexdigest()


def _build_header(manifest: dict[str, Any]) -> bytes:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    max_payload = VISION_PACK_HEADER_BYTES - len(VISION_PACK_MAGIC) - 4
    if len(payload) > max_payload:
        # Compact manifest by omitting per-tensor names if ever huge; hash still binds layout.
        slim = {
            "version": manifest["version"],
            "tp_size": manifest["tp_size"],
            "tp_rank": manifest["tp_rank"],
            "body_bytes": manifest["body_bytes"],
            "layout_sha256": manifest["layout_sha256"],
            "spot_sha256": manifest["spot_sha256"],
        }
        payload = json.dumps(slim, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header = VISION_PACK_MAGIC + struct.pack("<I", len(payload)) + payload
    if len(header) > VISION_PACK_HEADER_BYTES:
        raise ValueError("vision pack header exceeds 4 KiB")
    return header + b"\x00" * (VISION_PACK_HEADER_BYTES - len(header))


def _read_header(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    fd = -1
    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        raw = os.pread(fd, VISION_PACK_HEADER_BYTES, 0)
        if len(raw) < len(VISION_PACK_MAGIC) + 4:
            return None
        if raw[: len(VISION_PACK_MAGIC)] != VISION_PACK_MAGIC:
            return None
        (plen,) = struct.unpack("<I", raw[len(VISION_PACK_MAGIC) : len(VISION_PACK_MAGIC) + 4])
        if plen <= 0 or len(VISION_PACK_MAGIC) + 4 + plen > VISION_PACK_HEADER_BYTES:
            return None
        return json.loads(
            raw[len(VISION_PACK_MAGIC) + 4 : len(VISION_PACK_MAGIC) + 4 + plen].decode("utf-8")
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    finally:
        if fd >= 0:
            _fadvise_dontneed_fd(fd)
            with contextlib.suppress(OSError):
                os.close(fd)


class VisionTowerOffloader:
    """Fast on-demand NVMe offload for ``vision`` + ``aligner`` parameters."""

    def __init__(
        self,
        vision: nn.Module,
        aligner: nn.Module,
        *,
        cache_dir: Path | str,
        tp_size: int = 1,
        tp_rank: int = 0,
        checkpoint_key: str = "",
    ) -> None:
        self.vision = vision
        self.aligner = aligner
        self.cache_dir = Path(cache_dir)
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self.checkpoint_key = str(checkpoint_key)

        self._specs, self.body_bytes, self.device = _collect_specs(vision, aligner)
        layout_desc = [
            (sp.full_name, sp.shape, _DTYPE_TO_NAME.get(sp.dtype, str(sp.dtype)), sp.offset, sp.nbytes)
            for sp in self._specs
        ]
        self._layout_sha256 = hashlib.sha256(
            json.dumps(layout_desc, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        key_tag = hashlib.sha256(
            f"{self.checkpoint_key}:{self._layout_sha256}".encode("utf-8")
        ).hexdigest()[:16]
        self.pack_path = (
            self.cache_dir / f"vision_tower_tp{self.tp_size}_r{self.tp_rank}_{key_tag}.bin"
        )
        self._empty_placeholders: dict[torch.dtype, torch.Tensor] = {}
        self._offloaded: bool = False
        self._materialize_depth: int = 0
        self._active_backing: torch.Tensor | None = None
        self.last_load_ms: float = 0.0
        self.load_count: int = 0

    @property
    def is_offloaded(self) -> bool:
        return self._offloaded

    @property
    def total_param_bytes(self) -> int:
        return sum(sp.nbytes for sp in self._specs)

    def _empty_for(self, dtype: torch.dtype) -> torch.Tensor:
        t = self._empty_placeholders.get(dtype)
        if t is None:
            t = torch.empty((0,), dtype=dtype, device=self.device)
            self._empty_placeholders[dtype] = t
        return t

    def _verify_existing_pack(self, spot_sha: str) -> bool:
        if not self.pack_path.is_file():
            return False
        try:
            st = self.pack_path.stat()
        except OSError:
            return False
        if st.st_size != VISION_PACK_HEADER_BYTES + self.body_bytes:
            return False
        hdr = _read_header(self.pack_path)
        if not hdr:
            return False
        if (
            hdr.get("version") != VISION_PACK_VERSION
            or hdr.get("tp_size") != self.tp_size
            or hdr.get("tp_rank") != self.tp_rank
            or hdr.get("body_bytes") != self.body_bytes
            or hdr.get("layout_sha256") != self._layout_sha256
            or hdr.get("spot_sha256") != spot_sha
        ):
            return False
        fd = -1
        try:
            fd = os.open(str(self.pack_path), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            disk_spot = _compute_spot_digest_from_file(fd, self._specs)
            return disk_spot == spot_sha
        except OSError:
            return False
        finally:
            if fd >= 0:
                _fadvise_dontneed_fd(fd)
                with contextlib.suppress(OSError):
                    os.close(fd)

    def _write_pack_file(self, spot_sha: str) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": VISION_PACK_VERSION,
            "tp_size": self.tp_size,
            "tp_rank": self.tp_rank,
            "body_bytes": self.body_bytes,
            "layout_sha256": self._layout_sha256,
            "spot_sha256": spot_sha,
        }
        header = _build_header(manifest)
        tmp_path = self.pack_path.parent / f"{self.pack_path.name}.tmp.{os.getpid()}"

        bounce_cap = 16 * 1024 * 1024
        mm = mmap.mmap(-1, bounce_cap)
        mm_view = memoryview(mm)
        fd = -1
        used_odirect = False
        o_direct_flag = getattr(os, "O_DIRECT", 0)
        try:
            if o_direct_flag:
                try:
                    fd = os.open(
                        str(tmp_path),
                        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | o_direct_flag | os.O_CLOEXEC,
                        0o644,
                    )
                    used_odirect = True
                except OSError:
                    fd = -1
            if fd < 0:
                fd = os.open(
                    str(tmp_path),
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC,
                    0o644,
                )

            buf_pos = 0

            def _flush_full_pages(*, final: bool = False) -> None:
                nonlocal buf_pos, fd, used_odirect
                if buf_pos == 0:
                    return
                if final:
                    rem = buf_pos % PAGE_BYTES
                    if rem:
                        pad = PAGE_BYTES - rem
                        mm_view[buf_pos : buf_pos + pad] = b"\x00" * pad
                        buf_pos += pad
                    write_len = buf_pos
                else:
                    write_len = (buf_pos // PAGE_BYTES) * PAGE_BYTES
                if write_len == 0:
                    return
                written = 0
                while written < write_len:
                    try:
                        n = os.write(fd, mm_view[written:write_len])
                    except OSError as exc:
                        if used_odirect and exc.errno == errno.EINVAL:
                            cur_off = os.lseek(fd, 0, os.SEEK_CUR)
                            os.close(fd)
                            fd = os.open(
                                str(tmp_path),
                                os.O_WRONLY | os.O_CLOEXEC,
                                0o644,
                            )
                            os.lseek(fd, cur_off, os.SEEK_SET)
                            used_odirect = False
                            continue
                        raise
                    if n <= 0:
                        raise OSError(f"short write to {tmp_path}")
                    written += n
                tail_len = buf_pos - write_len
                if tail_len > 0:
                    mm_view[:tail_len] = mm_view[write_len:buf_pos]
                buf_pos = tail_len

            def _append_bytes(data: memoryview | bytes) -> None:
                nonlocal buf_pos
                mv = memoryview(data)
                pos = 0
                total = len(mv)
                while pos < total:
                    space = bounce_cap - buf_pos
                    if space == 0:
                        _flush_full_pages(final=False)
                        space = bounce_cap - buf_pos
                    take = min(space, total - pos)
                    mm_view[buf_pos : buf_pos + take] = mv[pos : pos + take]
                    buf_pos += take
                    pos += take
                    if buf_pos == bounce_cap:
                        _flush_full_pages(final=False)
                mv.release()

            _append_bytes(header)
            body_written = 0
            for sp in self._specs:
                if sp.offset > body_written:
                    _append_bytes(b"\x00" * (sp.offset - body_written))
                    body_written = sp.offset
                p = getattr(sp.parent, sp.attr_name)
                raw = p.detach().contiguous().view(torch.uint8).reshape(-1).cpu().numpy()
                _append_bytes(memoryview(raw))
                body_written += sp.nbytes
                del raw
            if self.body_bytes > body_written:
                _append_bytes(b"\x00" * (self.body_bytes - body_written))
            _flush_full_pages(final=True)

            if not used_odirect:
                os.fsync(fd)
                _fadvise_dontneed_fd(fd)
            os.close(fd)
            fd = -1
            os.replace(tmp_path, self.pack_path)
        except Exception:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
        finally:
            mm_view.release()
            mm.close()

    def _unbind_to_empty(self) -> None:
        for sp in self._specs:
            p = getattr(sp.parent, sp.attr_name)
            p.data = self._empty_for(sp.dtype)
        for mod in (self.vision, self.aligner):
            if hasattr(mod, "_workspace"):
                mod._workspace = None

    def offload_to_disk(self) -> int:
        """Serialize vision + aligner parameters to disk and release GPU memory.

        Returns the number of parameter bytes released.
        """
        if self._offloaded or not self._specs:
            return 0
        spot_sha = _compute_spot_digest_from_params(self._specs)
        if not self._verify_existing_pack(spot_sha):
            self._write_pack_file(spot_sha)
        freed = self.total_param_bytes
        self._unbind_to_empty()
        self.vision._vision_offloaded = True
        self.aligner._vision_offloaded = True
        self._offloaded = True
        if self.device.type == "cuda" and torch.cuda.is_available():
            from spark_ds41.worker.mem_utils import reclaim_uma_memory

            reclaim_uma_memory(self.device, synchronize=True)
        logger.info(
            "Offloaded vision tower + aligner to %s (%.1f MiB released; 0 MiB resident while idle)",
            self.pack_path,
            freed / (1024.0 * 1024.0),
        )
        return freed

    def _read_into_buffer(self, dst: torch.Tensor) -> None:
        from . import _native
        from .cache import GlobalExpertSlotPool

        mod = _native.load()
        use_cuda = dst.is_cuda and torch.cuda.is_available()
        stream_ptr = int(torch.cuda.current_stream(dst.device).cuda_stream) if use_cuda else 0

        # Reuse idle GlobalExpertSlotPool._meta_staging_host when available so we
        # pay zero extra pinned bounce allocation latency/RAM during vision loads.
        bounce_host: torch.Tensor | None = None
        owned_bounce = False
        pool = GlobalExpertSlotPool.get_active_pool()
        if pool is not None and pool._allocated:
            pool.wait_all_pending()
            pool.sync_copies()
            ms = getattr(pool, "_meta_staging_host", None)
            if (
                ms is not None
                and ms.numel() * ms.element_size() >= 4 * 1024 * 1024
                and (ms.data_ptr() % PAGE_BYTES) == 0
            ):
                bounce_host = ms

        if bounce_host is None:
            want_bytes = min(32 * 1024 * 1024, self.body_bytes)
            want_bytes = _align_up(max(PAGE_BYTES, want_bytes), PAGE_BYTES)
            bounce_host, _ = alloc_pinned_aligned(
                (want_bytes,), torch.uint8, device=self.device
            )
            owned_bounce = True

        try:
            avail = int(bounce_host.numel()) * int(bounce_host.element_size())
            slot_bytes = 1024 * 1024
            if avail < slot_bytes * 4:
                slot_bytes = max(PAGE_BYTES, (avail // 4 // PAGE_BYTES) * PAGE_BYTES)
            n_slots = min(32, max(1, avail // slot_bytes))
            mod.read_file_uring_pipelined(
                str(self.pack_path),
                int(dst.data_ptr()),
                int(bounce_host.data_ptr()),
                int(VISION_PACK_HEADER_BYTES),
                int(self.body_bytes),
                int(slot_bytes),
                int(n_slots),
                1 if use_cuda else 0,
                int(stream_ptr),
            )
        finally:
            if owned_bounce:
                del bounce_host

    @contextlib.contextmanager
    def materialize(self) -> Iterator[None]:
        """Temporarily load vision + aligner weights from NVMe for one multimodal
        forward pass, then release them back to 0 MiB immediately upon exit."""
        if not self._offloaded or not self._specs:
            yield
            return
        if self._materialize_depth > 0:
            self._materialize_depth += 1
            try:
                yield
            finally:
                self._materialize_depth -= 1
            return

        from .cache import GlobalExpertSlotPool

        pool = GlobalExpertSlotPool.get_active_pool()
        if pool is not None:
            pool.before_images()
        t0 = time.perf_counter()
        backing = torch.empty((self.body_bytes,), dtype=torch.uint8, device=self.device)
        try:
            self._read_into_buffer(backing)
            for sp in self._specs:
                p = getattr(sp.parent, sp.attr_name)
                p.data = backing[sp.offset : sp.offset + sp.nbytes].view(sp.dtype).view(sp.shape)
            if (
                getattr(self.vision, "_kernels", None) is not None
                and getattr(self.vision, "_workspace", None) is None
            ):
                from spark_ds41.model.tilelang_vision import _VisionWorkspace

                self.vision._workspace = _VisionWorkspace(
                    self.vision.config,
                    self.vision.capacity,
                    self.device,
                    local_heads=self.vision.local_heads,
                    local_inter=self.vision.local_inter,
                    sharded=self.vision.tp_size > 1,
                )
            if (
                getattr(self.aligner, "_kernels", None) is not None
                and getattr(self.aligner, "_workspace", None) is None
            ):
                from spark_ds41.model.tilelang_vision import _AlignerWorkspace

                self.aligner._workspace = _AlignerWorkspace(
                    self.aligner.hidden_size,
                    self.aligner.out_dim,
                    self.aligner.local_out_dim,
                    self.aligner.downsample_ratio,
                    self.aligner.merged_capacity,
                    self.device,
                    sharded=self.aligner.tp_size > 1,
                )
            self._active_backing = backing
            self._materialize_depth = 1
            self.last_load_ms = (time.perf_counter() - t0) * 1e3
            self.load_count += 1
            yield
        finally:
            self._materialize_depth = 0
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()
            self._unbind_to_empty()
            self._active_backing = None
            del backing
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if pool is not None:
                pool.after_images()
