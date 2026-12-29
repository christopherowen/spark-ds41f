# SPDX-License-Identifier: Apache-2.0
"""Prepared experts with packed tiles: the same experts in fewer bytes for the drive to read.

``_packed.h`` describes the packed form. A layer's packed file stands beside its prepared one, which stays as it is::

    page 0           header: PACKED_MAGIC, version, length of the JSON text, the text
    from page 1      the tables (PACKED_ENTRIES of 16 bits), then for each expert the pages where its parts begin and at the end where the last one ends
                     (32 bits each), then a CRC-32 of each expert
    from a new page  the experts, each: the pieces of its W13 tiles, their metadata, the pieces of its W2 tiles, their metadata

``python3 -m spark_ds41.expert_slots.packed FOLDER`` writes the packed files for the prepared ones of a folder and compares every expert with what it was made from.
"""
from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import sys
import time
import zlib

import numpy as np

from . import _native

PAGE = 4096
PIECE = 1 << 20
TABLES, BITS, GROUP, CHUNK = 4, 12, 32, 128  # as in _packed.h
PACKED_MAGIC = b"DS41EXPZ"
PACKED_VERSION = 1
SUFFIX = ".packed"
UNPACK_BATCH, UNPACK_BLOCKS = 8, 16  # as in _reader.c
UNPACK_PIECES = 16  # of GPU memory for packed bytes
UNPACK_MOST = 4  # pieces in one launch
# A visit to a layer reads the packed file from that many missing experts on. With one or two the GPU has no
# idle time to unpack in: layer 20 took 0.2 to 0.3 ms longer (2026-12-29).
PACKED_FROM = 3

# Reads pieces as unpack_piece in _packed.h does. Every block of threads has the tables in shared memory.
KERNEL = r"""
struct Batch { const unsigned *in[BATCH], *tables[BATCH]; uint4 *out[BATCH]; unsigned chunks[BATCH]; };
extern "C" __global__ void unpack_tiles(Batch batch) {
    __shared__ unsigned table[(TABLES << BITS) / 2];
    const unsigned which = blockIdx.x / BLOCKS, chunks = batch.chunks[which], first = blockIdx.x % BLOCKS * blockDim.x;
    if (first >= chunks) return;
    const unsigned *piece = batch.in[which], *tables = batch.tables[which];
    uint4 *out = batch.out[which];
    for (unsigned i = threadIdx.x; i < (TABLES << BITS) / 2; i += blockDim.x) table[i] = tables[i];
    __syncthreads();
    const unsigned short *entries = (const unsigned short *)table;
    const unsigned *firsts = piece + 1, shortest = piece[0];
    const unsigned short *names = (const unsigned short *)(firsts + (chunks + GROUP - 1) / GROUP);
    const unsigned char *longer = (const unsigned char *)(names + chunks);
    const unsigned *codes = (const unsigned *)longer + (chunks + 3) / 4;
    // A packed piece is at least a page smaller than its plain bytes: a damaged one sends no thread behind those.
    const unsigned last = 8 * (chunks * CHUNK - PAGE - (unsigned)((const char *)codes - (const char *)piece));
    for (unsigned c = first + threadIdx.x; c < chunks; c += BLOCKS * blockDim.x) {
        unsigned head = names[c], group = c / GROUP * GROUP, at = firsts[c / GROUP] + (c - group) * shortest;
        // The lengths before this one in the group, four at a time.
        for (unsigned i = group; i < c; i += 4) {
            unsigned four = *(const unsigned *)(longer + i);
            if (c - i < 4) four &= (1u << 8 * (c - i)) - 1;
            at += (four & 255) + (four >> 8 & 255) + (four >> 16 & 255) + (four >> 24);
        }
        if (at > last) at = last;
        unsigned word = at >> 5, low = codes[word], high = codes[word + 1];
        at &= 31;
        for (unsigned b = 0; b < 8; b++) {
            const unsigned short *t = entries + (((head >> 2 * b) & 3) << BITS);
            unsigned four[4];
            for (unsigned k = 0; k < 4; k++) {
                unsigned bytes = 0;
                for (unsigned half = 0; half < 2; half++) {
                    unsigned w = __funnelshift_r(low, high, at), e = t[w & ((1 << BITS) - 1)], n = e >> 8, f = t[(w >> n) & ((1 << BITS) - 1)];
                    bytes |= ((e & 255) | (f & 255) << 8) << 16 * half;
                    at += n + (f >> 8);
                    if (at >= 32) { at -= 32; word++; low = high; high = codes[word + 1]; }
                }
                four[k] = bytes;
            }
            out[c * 8 + b] = make_uint4(four[0], four[1], four[2], four[3]);
        }
    }
}
"""


def one_zero(tiles: np.ndarray) -> np.ndarray:
    """The tiles with every -0 (code 8) as +0 (code 0)."""
    tiles = np.where((tiles & 0x0F) == 0x08, tiles & 0xF0, tiles)
    return np.where((tiles & 0xF0) == 0x80, tiles & 0x0F, tiles).astype(np.uint8)


def code_lengths(counts: np.ndarray, limit: int = BITS) -> np.ndarray:
    """Lengths of the best prefix code of at most ``limit`` bits (package-merge); 0 for a byte that never occurs."""
    items = sorted((float(c), (i,)) for i, c in enumerate(counts) if c > 0)
    level: list = []
    for _ in range(limit):
        pairs = [(a[0] + b[0], a[1] + b[1]) for a, b in zip(level[::2], level[1::2], strict=False)]
        level = sorted(items + pairs)
    out = np.zeros(len(counts), np.int64)
    for _, members in level[: 2 * len(items) - 2]:
        np.add.at(out, list(members), 1)
    return out


def fit_tables(tiles: np.ndarray, keep_sign: bool = False, rounds: int = 8) -> np.ndarray:
    """The tables for tiles like these: each block of 16 bytes goes to the code that makes it shortest, each code is then the best for its blocks."""
    blocks = (tiles if keep_sign else one_zero(tiles)).reshape(-1, 16)
    possible = np.arange(256, dtype=np.uint8)
    possible = np.bincount(possible if keep_sign else one_zero(possible), minlength=256) > 0
    size = ((blocks & 7).astype(np.int16) + (blocks >> 4 & 7)).sum(1)
    names = np.empty(len(blocks), np.int64)
    names[np.argsort(size, kind="stable")] = np.arange(len(blocks)) * TABLES // len(blocks)
    for _ in range(rounds):
        counts = np.bincount((names[:, None] * 256 + blocks).ravel(), minlength=TABLES * 256).reshape(TABLES, 256)
        lengths = np.stack([code_lengths(np.where(possible, c + 0.01, 0)) for c in counts]).astype(np.uint8)
        names = lengths[:, blocks].sum(2, dtype=np.uint16).argmin(0)
    entries = np.zeros((TABLES, 1 << BITS), np.uint16)
    for table, long in zip(entries, lengths, strict=True):
        code = 0
        for bits in range(1, BITS + 1):
            for byte in np.flatnonzero(long == bits):
                first = int(format(code >> (BITS - bits), f"0{bits}b")[::-1], 2)  # the first bit lowest
                table[first :: 1 << bits] = byte | bits << 8
                code += 1 << (BITS - bits)
        assert code == 1 << BITS
    return entries


@dataclass(frozen=True)
class PackedFile:
    path: Path
    entries: np.ndarray  # the tables
    at: np.ndarray  # pages where the parts begin
    sums: np.ndarray
    info: dict


def _pieces(nbytes: int) -> int:
    return -(-nbytes // PIECE)


def open_packed(prepared: Path | str) -> PackedFile | None:
    """The packed file of a prepared one, if there is one made from it."""
    prepared = Path(prepared)
    path = prepared.with_name(prepared.name + SUFFIX)
    if not path.exists():
        return None
    with path.open("rb") as file:
        head = file.read(PAGE)
        version, length = struct.unpack_from("<II", head, 8)
        if head[:8] != PACKED_MAGIC or version != PACKED_VERSION:
            return None
        info = json.loads(head[16 : 16 + length])
        if info["made_from"] != made_from(prepared):
            return None
        entries = np.fromfile(file, np.uint16, TABLES << BITS)
        at = np.fromfile(file, np.uint32, info["num_experts"] * info["parts"] + 1)
        sums = np.fromfile(file, np.uint32, info["num_experts"])
    if path.stat().st_size != int(at[-1]) * PAGE:
        return None
    return PackedFile(path, entries, at, sums, info)


def made_from(prepared: Path) -> str:
    """What names a prepared file's content: its header holds the checkpoint's key and every size, its end the CRC of its rows."""
    with prepared.open("rb") as file:
        head = file.read(PAGE)
        file.seek(-min(PAGE, prepared.stat().st_size), os.SEEK_END)
        return f"{zlib.crc32(head):08x}-{zlib.crc32(file.read()):08x}-{prepared.stat().st_size}"


def write_packed(prepared: Path | str, *, keep_sign: bool = False, workers: int | None = None, sample: int = 6) -> PackedFile:
    """Pack a prepared file, and unpack every expert again to compare it."""
    reader = _native.load()
    prepared, workers = Path(prepared), workers or os.cpu_count() or 1
    with prepared.open("rb") as file:
        head = file.read(PAGE)
    info = json.loads(head[16 : 16 + struct.unpack_from("<I", head, 12)[0]])
    count, stride = info["num_experts"], info["expert_stride"]
    roles = [(info[f"{role}_tiles_slot_bytes"], info[f"{role}_meta_aligned_bytes"]) for role in ("w13", "w2")]
    parts = sum(_pieces(tiles) + 1 for tiles, _ in roles)
    plain = np.memmap(prepared, np.uint8, "r", PAGE, (count, stride))
    # Every eighth 4 KiB of some experts' tiles.
    some = [
        plain[e, start : start + tiles].reshape(-1, PAGE)[::8]
        for e in np.linspace(0, count - 1, min(sample, count)).astype(int)
        for start, tiles in ((0, roles[0][0]), (sum(roles[0]), roles[1][0]))
    ]
    entries = fit_tables(np.concatenate(some), keep_sign)
    table = entries.tobytes()

    def pack(expert: int) -> tuple[bytes, list[int], int]:
        data = np.array(plain[expert])
        out, sizes, start, end = np.zeros(stride, np.uint8), [], 0, 0
        again = np.empty(PIECE, np.uint8)
        for tiles, meta in roles:
            source = data[start : start + tiles]
            used = reader.pack_tiles(table, not keep_sign, source, out[end : end + tiles])
            for i, nbytes in enumerate(used):
                whole = source[i * PIECE : (i + 1) * PIECE]
                back = again[: len(whole)]
                reader.unpack_tiles(table, out[end : end + nbytes], back)
                if not np.array_equal(back, whole if keep_sign or nbytes == len(whole) else one_zero(whole)):
                    raise RuntimeError(f"expert {expert} of {prepared} is not the same after packing")
                end += nbytes
            start += tiles
            out[end : end + meta] = data[start : start + meta]
            start, end = start + meta, end + meta
            sizes += [*used, meta]
        body = out[:end].tobytes()
        return body, sizes, zlib.crc32(body)

    target = prepared.with_name(prepared.name + SUFFIX)
    begin = -(-(PAGE + len(table) + 4 * (count * parts + 1) + 4 * count) // PAGE)
    at, sums = np.zeros(count * parts + 1, np.uint32), np.zeros(count, np.uint32)
    at[0] = begin
    staging = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        with staging.open("wb") as file, ThreadPoolExecutor(workers) as pool:
            file.seek(begin * PAGE)
            done = 0
            for first in range(0, count, 2 * workers):
                for body, sizes, crc in pool.map(pack, range(first, min(count, first + 2 * workers))):
                    file.write(body)
                    at[done * parts + 1 : (done + 1) * parts + 1] = at[done * parts] + np.cumsum(sizes) // PAGE
                    sums[done] = crc
                    done += 1
            text = json.dumps({
                "made_from": made_from(prepared), "num_experts": count, "parts": parts, "sign_of_zero": keep_sign,
                "plain_bytes": count * stride, "packed_bytes": int(at[-1] - begin) * PAGE,
            }).encode()
            file.seek(0)
            file.write(PACKED_MAGIC + struct.pack("<II", PACKED_VERSION, len(text)) + text)
            file.seek(PAGE)
            file.write(table + at.tobytes() + sums.tobytes())
            file.flush()
            os.fsync(file.fileno())
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    packed = open_packed(prepared)
    assert packed is not None
    return packed


_function: int | None = None


def unpack_function() -> int:
    """The kernel that unpacks a piece, compiled once for the GPU of this process."""
    global _function
    if _function is not None:
        return _function
    import torch

    major, minor = torch.cuda.get_device_capability()
    rtc, cuda = ctypes.CDLL("libnvrtc.so.13"), ctypes.CDLL("libcuda.so.1")
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    options = [f"-DTABLES={TABLES}".encode(), f"-DBITS={BITS}".encode(), f"-DGROUP={GROUP}".encode(), f"-DCHUNK={CHUNK}".encode(), f"-DPAGE={PAGE}".encode(),
        f"-DBATCH={UNPACK_BATCH}".encode(), f"-DBLOCKS={UNPACK_BLOCKS}".encode(), f"--gpu-architecture=sm_{major}{minor}".encode()]
    rtc.nvrtcCreateProgram(ctypes.byref(program), KERNEL.encode(), b"unpack_tiles.cu", 0, None, None)
    if rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options)):
        rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(log.value.decode())
    rtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    image = ctypes.create_string_buffer(size.value)
    rtc.nvrtcGetCUBIN(program, image)
    rtc.nvrtcDestroyProgram(ctypes.byref(program))
    torch.zeros(1, device="cuda")  # a current context
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    code = cuda.cuModuleLoadData(ctypes.byref(module), image) or cuda.cuModuleGetFunction(ctypes.byref(function), module, b"unpack_tiles")
    if code or function.value is None:
        raise RuntimeError(f"loading the kernel that unpacks tiles failed with CUDA error {code}")
    _function = function.value
    return _function


def main() -> None:
    folder = Path(sys.argv[1])
    files = sorted(p for p in folder.rglob("*.bin") if p.open("rb").read(8) == b"DS41EXPK")
    plain = packed = 0
    start = time.perf_counter()
    for path in files:
        done = open_packed(path) or write_packed(path, keep_sign="--keep-sign" in sys.argv)
        plain += done.info["plain_bytes"]
        packed += done.info["packed_bytes"]
        print(f"{path.name}: {100 * (1 - done.info['packed_bytes'] / done.info['plain_bytes']):.2f}% smaller; {plain / 1e9:.1f} GB in {time.perf_counter() - start:.0f} s", flush=True)
    print(f"{len(files)} files, {plain / 1e9:.1f} to {packed / 1e9:.1f} GB, {100 * (1 - packed / max(plain, 1)):.2f}% smaller")


if __name__ == "__main__":
    main()
