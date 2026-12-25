#!/usr/bin/env python3
"""Paired GB10 screen: weights streamed into registers raw and exponent-coded.

Run only in a reserved lab window. It reads real checkpoint tiles, checks that the
GPU decoder returns every byte, then times both arms with the same grid, order of
tiles and consumer. The consumer is a hash, not a GEMM, so a pass here is
permission to build the GEMM and says nothing yet about serving.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np

from collect_weights import collect, family
from exponent_code import TILE, encode, from_lanes, to_lanes

HERE = Path(__file__).resolve().parent
SOURCES = ("probe.py", "probe.cu", "exponent_code.py", "exponent_code.h")
ROWS, COLS = 5120, 2048  # one rank's WO-B weight, 10 MiB


def matrices(snapshot, revision, count, seed=41):
    """``count`` WO-B-sized matrices, each of one real tensor's 128x128 tiles in a
    random order: the bytes repeat, the exponent statistics are the tensor's."""
    samples = {}
    for sample in collect(snapshot, revision, 64, 3)["samples"]:
        if family(sample["name"]) == "engram_table":
            continue
        raw = base64.b64decode(sample["data_base64"], validate=True)
        if hashlib.sha256(raw).hexdigest() != sample["sha256"]:
            raise ValueError("checkpoint sample hash mismatch")
        tile = np.frombuffer(raw, np.uint8).reshape(128, 128)
        samples.setdefault(sample["name"], []).append(tile)
    rng = np.random.default_rng(seed)
    names = rng.permutation(sorted(samples)).tolist()
    for i in range(count):
        name = names[i % len(names)]
        tiles = np.stack(samples[name])
        grid = tiles[rng.integers(0, len(tiles), (ROWS // 128, COLS // 128))]
        yield name, grid.transpose(0, 2, 1, 3).reshape(ROWS, COLS)


def ratio_interval(raw, coded, seed=41):
    """Bootstrap 95% interval of the median coded time over the median raw time."""
    rng = random.Random(seed)
    ratios = sorted(
        statistics.median(rng.choices(coded, k=len(coded)))
        / statistics.median(rng.choices(raw, k=len(raw)))
        for _ in range(2000)
    )
    return [ratios[49], ratios[1949]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--matrices", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.matrices * ROWS * COLS < 5 * 24 * 2**20:
        parser.error("the matrices must hold at least five times the 24 MiB L2")
    if args.out.exists():
        parser.error("refusing to overwrite an earlier run")

    import torch
    from torch.utils.cpp_extension import load

    if torch.cuda.get_device_capability() != (12, 1):
        raise SystemExit("this screen is for GB10 (SM121)")
    hashes = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in SOURCES}
    result = {"command": sys.argv, "torch": torch.__version__, "cuda": torch.version.cuda,
              "model_revision": args.revision, "sources_sha256": hashes, "gpu_byte_exact": False}
    key = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()[:12]
    module = load(name=f"exponent_coded_{key}", sources=[str(HERE / "probe.cu")],
                  extra_include_paths=[str(HERE)], extra_cflags=["-O3", "-std=c++17"],
                  extra_cuda_cflags=["-O3", "-std=c++17"])

    def cuda(array):
        # Offsets and words fit int32 bit for bit; torch reads them as signed.
        array = array.view(np.int32) if array.dtype == np.uint32 else array
        return torch.from_numpy(np.ascontiguousarray(array).copy()).cuda()

    k_tiles, tiles = COLS // 128, ROWS * COLS // TILE
    arms, inputs, stored = {"raw": [], "coded": []}, [], 0
    # Every byte value and both tail limits, then the checkpoint's weights.
    rng = np.random.default_rng(5)
    fixture = rng.integers(0, 256, (ROWS, COLS), np.uint8)
    fixture[: ROWS // 2] = (np.minimum(rng.geometric(0.4, (ROWS // 2, COLS)), 15) << 3).astype(np.uint8)
    everything = [("fixture", fixture), *matrices(args.snapshot, args.revision, args.matrices)]
    out = torch.empty(ROWS * COLS, dtype=torch.uint8, device="cuda")
    for name, weight in everything:
        code, lanes = encode(weight), to_lanes(weight)
        raw = (cuda(lanes.reshape(-1)),)
        coded = (cuda(code.fixed.reshape(-1)), cuda(code.offsets), cuda(code.tail), code.lut)
        for run, operands in ((module.raw, raw), (module.coded, coded)):
            out.fill_(0xA5)
            run(*operands, k_tiles, 4, out, True)
            got = out.cpu().numpy().reshape(lanes.shape)
            if not np.array_equal(from_lanes(got, weight.shape), weight):
                raise SystemExit(f"{name}: the GPU changed a byte")
        if name != "fixture":
            arms["raw"].append(raw)
            arms["coded"].append(coded)
            stored += code.nbytes
            inputs.append({"tensor": name, "stored_share": code.nbytes / weight.size})
    result.update(gpu_byte_exact=True, inputs=inputs, bytes_a_replay=args.matrices * ROWS * COLS,
                  stored_share=stored / (args.matrices * ROWS * COLS), timings=[])

    for warps in (2, 4, 8):
        sums = {arm: torch.empty(tiles // k_tiles * 32, dtype=torch.int32, device="cuda") for arm in arms}
        graphs = {}
        for arm, operands in arms.items():
            run = getattr(module, arm)
            for each in operands:  # the hashes of every matrix agree between the arms
                run(*each, k_tiles, warps, sums[arm], False)
            graphs[arm] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[arm]):
                for each in operands:
                    run(*each, k_tiles, warps, sums[arm], False)
        for raw, coded in zip(arms["raw"], arms["coded"]):
            module.raw(*raw, k_tiles, warps, sums["raw"], False)
            module.coded(*coded, k_tiles, warps, sums["coded"], False)
            if not torch.equal(sums["raw"], sums["coded"]):
                raise SystemExit("the two arms consumed different weights")
        warm = time.monotonic()
        while time.monotonic() - warm < 2:
            for graph in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
        order = [arm for arm in arms for _ in range(args.rounds)]
        random.Random(warps).shuffle(order)
        ms = {arm: [] for arm in arms}
        for arm in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            ms[arm].append(start.elapsed_time(end))
        median = {arm: statistics.median(values) for arm, values in ms.items()}
        result["timings"].append({
            "warps_a_block": warps, "ms": ms, "median_ms": median,
            "weights_GBs": {a: result["bytes_a_replay"] / (m * 1e6) for a, m in median.items()},
            "coded_over_raw": median["coded"] / median["raw"],
            "coded_over_raw_ci95": ratio_interval(ms["raw"], ms["coded"]),
        })
    # The gate: at the raw arm's best grid, coded must be faster beyond the interval.
    best_raw = min(result["timings"], key=lambda t: t["median_ms"]["raw"])
    best_coded = min(result["timings"], key=lambda t: t["median_ms"]["coded"])
    interval = ratio_interval(best_raw["ms"]["raw"], best_coded["ms"]["coded"])
    result["best_coded_over_best_raw"] = best_coded["median_ms"]["coded"] / best_raw["median_ms"]["raw"]
    result["best_coded_over_best_raw_ci95"] = interval
    result["passes_gate"] = interval[1] < 1
    with args.out.open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print("EXPONENT_CODED_RESULT " + json.dumps(result, sort_keys=True))
    print("1 passed (byte exact; timings recorded)")


if __name__ == "__main__":
    main()
