# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-identity validation for rank-compacted ``264-v1`` packed Engram tables.

Two checkpoints of the same architecture (such as ``DeepSeek-V4.1-Flash-1017`` and
``DeepSeek-V4.1-Flash-1214``) have identical Engram table shapes and therefore produce
identical ``expected_bytes`` for ``engram-layer{id}-tp{tp}-rank{rank}.packed``. Size-only
reuse checks silently map the previous checkpoint's packed Engram rows into the new model.

Validation combines:
1. A sidecar source stamp (``<packed_path>.source.json``) recording the resolved weight and
   scale file identities (realpath, byte size, mtime_ns, byte offset) and owned column ranges.
2. Deterministic ``pread`` spot checks across every owned column segment (boundary and
   interior rows at their ``15``-rows-per-``4096``-byte-page physical offsets, plus the final
   page's zero padding), which catches stale pre-stamp ``.packed`` files and corrupted
   prepacked files in under a millisecond without reading the multi- tens-of-GB table.
"""

from __future__ import annotations

from contextlib import suppress
import json
import os
from typing import Sequence

ROW_BYTES = 256
SCALE_BYTES = 8
PACKED_ROW_BYTES = ROW_BYTES + SCALE_BYTES
PACKED_ROWS_PER_PAGE = 15
PACKED_PAGE_BYTES = 4096
SOURCE_STAMP_FORMAT = "engram-264-v1-source-v1"


def stamp_path_for(packed_path: str) -> str:
    return f"{packed_path}.source.json"


def packed_row_byte_offset(phys_row: int) -> int:
    """Byte offset of compacted row ``phys_row`` in a ``264-v1`` paged file."""
    return (phys_row // PACKED_ROWS_PER_PAGE) * PACKED_PAGE_BYTES + (
        phys_row % PACKED_ROWS_PER_PAGE
    ) * PACKED_ROW_BYTES


def source_stamp(
    weight_path: str,
    weight_offset: int,
    scale_path: str,
    scale_offset: int,
    owned_starts: Sequence[int],
    owned_rows: Sequence[int],
) -> dict:
    w_real = os.path.realpath(weight_path)
    s_real = os.path.realpath(scale_path)
    w_st = os.stat(w_real)
    s_st = os.stat(s_real)
    return {
        "format": SOURCE_STAMP_FORMAT,
        "weight": {
            "realpath": w_real,
            "size": int(w_st.st_size),
            "mtime_ns": int(w_st.st_mtime_ns),
            "offset": int(weight_offset),
        },
        "scale": {
            "realpath": s_real,
            "size": int(s_st.st_size),
            "mtime_ns": int(s_st.st_mtime_ns),
            "offset": int(scale_offset),
        },
        "owned_starts": [int(x) for x in owned_starts],
        "owned_rows": [int(x) for x in owned_rows],
    }


def write_source_stamp(packed_path: str, stamp: dict) -> None:
    dst = stamp_path_for(packed_path)
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(stamp, fh, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except Exception:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def prepare_for_repack(packed_path: str) -> None:
    """Remove any stale stamp and stale packed table before repacking so 1 TB hosts
    do not hold two copies of a 35-105 GB table while writing the replacement."""
    with suppress(FileNotFoundError):
        os.unlink(stamp_path_for(packed_path))
    with suppress(FileNotFoundError):
        os.unlink(packed_path)


def _pread_exact(fd: int, length: int, offset: int) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < length:
        piece = os.pread(fd, length - len(chunks), offset + len(chunks))
        if not piece:
            return None
        chunks.extend(piece)
    return bytes(chunks)


def packed_sample_matches_sources(
    packed_path: str,
    expected_bytes: int,
    weight_path: str,
    weight_offset: int,
    scale_path: str,
    scale_offset: int,
    owned_starts: Sequence[int],
    owned_rows: Sequence[int],
) -> bool:
    try:
        if not os.path.isfile(packed_path) or os.path.getsize(packed_path) != expected_bytes:
            return False
    except OSError:
        return False
    if expected_bytes == 0:
        return sum(int(r) for r in owned_rows) == 0

    w_fd = s_fd = p_fd = -1
    try:
        w_fd = os.open(weight_path, os.O_RDONLY)
        s_fd = os.open(scale_path, os.O_RDONLY)
        p_fd = os.open(packed_path, os.O_RDONLY)
        phys_base = 0
        for start_raw, count_raw in zip(owned_starts, owned_rows):
            start = int(start_raw)
            count = int(count_raw)
            if count < 0 or start < 0:
                return False
            if count == 0:
                continue
            probes = sorted({0, count // 4, count // 2, (3 * count) // 4, count - 1})
            for local_r in probes:
                global_r = start + local_r
                phys_r = phys_base + local_r
                wb = _pread_exact(w_fd, ROW_BYTES, int(weight_offset) + global_r * ROW_BYTES)
                sb = _pread_exact(s_fd, SCALE_BYTES, int(scale_offset) + global_r * SCALE_BYTES)
                pb = _pread_exact(p_fd, PACKED_ROW_BYTES, packed_row_byte_offset(phys_r))
                if wb is None or sb is None or pb is None or pb != wb + sb:
                    return False
            phys_base += count

        last_page_rows = phys_base % PACKED_ROWS_PER_PAGE
        if last_page_rows > 0:
            pad_off = (phys_base // PACKED_ROWS_PER_PAGE) * PACKED_PAGE_BYTES + (
                last_page_rows * PACKED_ROW_BYTES
            )
            pad_len = PACKED_PAGE_BYTES - last_page_rows * PACKED_ROW_BYTES
            pad = _pread_exact(p_fd, pad_len, pad_off)
            if pad != bytes(pad_len):
                return False
        return True
    except OSError:
        return False
    finally:
        for fd in (p_fd, s_fd, w_fd):
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)


def can_reuse_packed_table(
    packed_path: str,
    expected_bytes: int,
    weight_path: str,
    weight_offset: int,
    scale_path: str,
    scale_offset: int,
    owned_starts: Sequence[int],
    owned_rows: Sequence[int],
    *,
    check_stamp: bool = True,
) -> bool:
    want_stamp: dict | None = None
    stamp_file = stamp_path_for(packed_path)
    has_stamp = False
    if check_stamp:
        try:
            want_stamp = source_stamp(
                weight_path,
                weight_offset,
                scale_path,
                scale_offset,
                owned_starts,
                owned_rows,
            )
        except OSError:
            return False
        if os.path.isfile(stamp_file):
            has_stamp = True
            try:
                with open(stamp_file, encoding="utf-8") as fh:
                    got_stamp = json.load(fh)
            except (OSError, ValueError):
                return False
            if got_stamp != want_stamp:
                return False

    if not packed_sample_matches_sources(
        packed_path,
        expected_bytes,
        weight_path,
        weight_offset,
        scale_path,
        scale_offset,
        owned_starts,
        owned_rows,
    ):
        return False

    if check_stamp and not has_stamp and want_stamp is not None:
        with suppress(OSError):
            write_source_stamp(packed_path, want_stamp)
    return True
