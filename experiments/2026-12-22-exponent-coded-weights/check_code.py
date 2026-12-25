#!/usr/bin/env python3
"""CPU check of the exponent code: both decoders return every byte of the source.

Compiles host_check.cpp with the system C++ compiler. No GPU and no checkpoint.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from exponent_code import FIXED, TILE, decode, encode, from_lanes

HERE = Path(__file__).resolve().parent


def quantized(values: np.ndarray) -> np.ndarray:
    """E4M3 bytes of ``values`` with one power-of-two scale per 32x32 block."""
    n, k = values.shape
    blocks = values.reshape(n // 32, 32, k // 32, 32)
    top = np.abs(blocks).max((1, 3), keepdims=True)
    scaled = (blocks / 2.0 ** np.ceil(np.log2(top / 448))).reshape(n, k)
    size = np.abs(scaled)
    exponent = np.clip(np.floor(np.log2(np.maximum(size, 1e-30))), -6, 8)
    mantissa = np.round(size / 2.0**exponent * 8)
    carry = mantissa == 16
    exponent, mantissa = exponent + carry, np.where(carry, 8, mantissa)
    normal = mantissa >= 8
    bits = np.where(normal, (exponent + 7) * 8 + mantissa - 8, mantissa).astype(np.uint8)
    return bits | ((scaled < 0).astype(np.uint8) << 7)


def cases(rng):
    yield "every byte value, uniform", rng.integers(0, 256, (64, 512), np.uint8)
    yield "each byte value alone", np.repeat(np.arange(256, dtype=np.uint8), TILE).reshape(-1, 128)
    # Eight tiles of the seven coded exponents, then tiles of the rarest: all escapes.
    common = (rng.integers(1, 8, (64, 1024)) << 3).astype(np.uint8)
    rare = (rng.integers(9, 16, (8, 1024)) << 3).astype(np.uint8) | 0x87
    yield "tiles of escapes only", np.concatenate([common, rare])
    # The last tile is all tags 3 but its first weight, so 31 lanes own 64 code bits
    # each, starting at bit 31 of a word: the widest read.
    skew = np.repeat([1, 2, 3, 4, 5, 6, 7], [9000, 8000, 7000, 6000, 1, 1, 1]).astype(np.uint8)
    longest = np.concatenate([np.resize(skew, 63 * TILE), [3], np.resize([5, 6, 7], TILE - 1)])
    yield "longest codes", (longest.astype(np.uint8) << 3).reshape(-1, 128)
    yield "one exponent", np.full((8, 128), 0x38, np.uint8)
    yield "gaussian weights", quantized(rng.standard_normal((512, 2048)))
    yield "student-t weights", quantized(rng.standard_t(5, (512, 2048)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run(
            [args.cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
             str(HERE / "host_check.cpp"), "-o", str(tmp / "check")],
            check=True,
        )
        for name, weight in cases(np.random.default_rng(7)):
            coded = encode(weight)
            head = np.array([len(coded.fixed), len(coded.tail), coded.lut], np.uint32)
            parts = (head, coded.fixed, coded.offsets, coded.tail)
            (tmp / "in").write_bytes(b"".join(p.tobytes() for p in parts))
            subprocess.run([str(tmp / "check"), str(tmp / "in"), str(tmp / "out")], check=True)
            lanes = np.fromfile(tmp / "out", np.uint8).reshape(-1, 32, 32)
            if not np.array_equal(from_lanes(lanes, weight.shape), weight):
                raise SystemExit(f"{name}: the register decoder changed a byte")
            if not np.array_equal(decode(coded), weight):
                raise SystemExit(f"{name}: the reference decoder changed a byte")
            results.append({"case": name, "bytes": int(weight.size),
                            "stored_share": round(coded.nbytes / weight.size, 4)})
            print(json.dumps(results[-1]))
    if args.out:
        with args.out.open("x") as out:
            out.write(json.dumps({"tile_fixed_share": FIXED / TILE, "cases": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
