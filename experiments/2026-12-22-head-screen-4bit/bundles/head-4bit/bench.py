#!/usr/bin/env python3
"""A 4-bit vocabulary screen against the 8-bit one: how many rows survive, and how fast.

Survivors, on head inputs saved from served traffic (capture/), for each rank's real
32,320-row shard. A step reads the whole screen table, then every row that any of the
step's tokens still needs. The designs:

- ``8bit``: the serving table and bound;
- ``4bit``: one 4-bit code a weight and one residual norm a row;
- ``4bit_blocks``: the same codes with a residual norm for each of 16 column blocks;
- ``4bit_then_8bit``: ``4bit_blocks``, then a second 4-bit plane of the survivors, then
  full precision for what is left.

Each is judged against this rank's best score (``rank``: what greedy steps use) and the
best of all ranks (``all``: what sampled steps use). MB is the slowest rank's.

Speed: both screens' cold-L2 time at each tile height, on rank 0's shard.

Exit 0 when no design dropped a true best row and the 4-bit kernel's bounds match a
PyTorch reference. The bar on MB and time is read from the lines by hand (README.md).
"""

import json
import os
import statistics
import sys
from pathlib import Path

import tilelang.language as T
import torch
from safetensors import safe_open

from screen4 import build_table, certified_bound, codes_and_values, screen4_vocab_greedy_partials
from spark_ds41.tilelang.vocab import (
    build_screen_weights,
    pack_bf16_weight,
    row_tile,
    screen_tile_config,
    screen_vocab_greedy_partials,
)

RANKS, BLOCKS = 4, 16
MAX_CALLS, BATCH_ROWS = 2400, 512
TIMED_ROWS, REPEATS = (1, 6, 16, 32, 64, 96), 25
BANDS = ((1, 4), (5, 16), (17, 127))
DESIGNS = ("8bit", "4bit", "4bit_blocks", "4bit_then_8bit")
DEVICE = "cuda"


def load_head() -> torch.Tensor:
    snapshot = Path(os.environ["DS41F_SNAPSHOT"])
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(key for key in ("head.weight", "lm_head.weight") if key in files)
    with safe_open(snapshot / files[name], framework="pt", device="cpu") as shard:
        return shard.get_tensor(name).clone().to(device=DEVICE, dtype=torch.bfloat16)


def load_calls() -> list[torch.Tensor]:
    calls = []
    for path in sorted(Path("/head-inputs").glob("head-inputs-*.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["shard"] > 0:  # the first shard holds the warm-up
            calls += saved["calls"]
    if not calls:
        raise SystemExit("no captured head inputs in /head-inputs")
    stride = max(1, len(calls) // MAX_CALLS)
    return calls[::stride][:MAX_CALLS]


class Shard:
    """One rank's rows in FP32, with each design's approximate weights and bounds."""

    def __init__(self, weight: torch.Tensor):
        self.exact = weight.float()
        norm = torch.linalg.vector_norm(self.exact, dim=1)
        q8, scale8, self.bound8, self.tol = build_screen_weights(pack_bf16_weight(weight.clone()))
        magnitude = (q8 & 127).float() / 128.0 * scale8[:, None]
        self.w8 = torch.where(q8 >= 128, -magnitude, magnitude)
        chunks = [codes_and_values(part)[2] for part in self.exact.split(1024)]
        self.w4 = torch.cat(chunks)
        residual = self.exact - self.w4
        self.bound4 = certified_bound(torch.linalg.vector_norm(residual, dim=1), norm)
        self.block4 = torch.linalg.vector_norm(
            residual.view(len(residual), BLOCKS, -1), dim=2
        )
        self.slack = norm * 5e-4 + 1e-7
        second = torch.cat([codes_and_values(part)[2] for part in residual.split(1024)])
        self.w44 = self.w4 + second
        self.bound44 = certified_bound(torch.linalg.vector_norm(residual - second, dim=1), norm)

    def score(self, x: torch.Tensor) -> dict:
        """Upper bounds of every design and the exact score its best guess gives the cut."""
        xn = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        blocks = torch.linalg.vector_norm(x.view(len(x), BLOCKS, -1), dim=2)
        exact = x @ self.exact.T
        v8, v4, v44 = x @ self.w8.T, x @ self.w4.T, x @ self.w44.T

        def cut(v):
            best = v.argmax(dim=1, keepdim=True)
            return exact.gather(1, best) - xn * self.tol[best]

        whole = v4 + xn * self.bound4
        block = v4 + (blocks @ self.block4.T) * 1.0005 + xn * self.slack
        return {
            "exact": exact,
            "8bit": (v8 + xn * self.bound8, cut(v8)),
            "4bit": (whole, cut(v4)),
            "4bit_blocks": (torch.minimum(whole, block), cut(v4)),
            "second": v44 + xn * self.bound44,
        }


def survivors(head: torch.Tensor, calls: list[torch.Tensor]) -> bool:
    n, k = head.shape[0] // RANKS, head.shape[1]
    shards = [Shard(head[r * n : (r + 1) * n]) for r in range(RANKS)]
    full_row, table8, table4 = k * 3 // 2, n * k, n * (k // 2 + 8)
    records = {(cut, band): [] for cut in ("rank", "all") for band in BANDS}
    dropped = 0
    start = 0
    while start < len(calls):
        stop, rows = start, 0
        while stop < len(calls) and (stop == start or rows + len(calls[stop]) <= BATCH_ROWS):
            rows += len(calls[stop])
            stop += 1
        batch = calls[start:stop]
        x = torch.cat(batch).to(DEVICE).float()
        spans, at = [], 0
        for call in batch:
            spans.append((at, at + len(call)))
            at += len(call)
        scored = [shard.score(x) for shard in shards]
        for cut_name in ("rank", "all"):
            alive = {design: [] for design in DESIGNS}
            for s in scored:
                for design in DESIGNS[:3]:
                    cut = s[design][1]
                    if cut_name == "all":
                        cut = torch.stack([o[design][1] for o in scored]).amax(0)
                    alive[design].append(s[design][0] >= cut)
                    if design == "4bit_blocks":
                        alive["4bit_then_8bit"].append(alive[design][-1] & (s["second"] >= cut))
                if cut_name == "rank":
                    best = s["exact"].argmax(dim=1, keepdim=True)
                    dropped += sum(int((~alive[d][-1].gather(1, best)).sum()) for d in DESIGNS)
            for lo, hi in spans:
                band = next((b for b in BANDS if b[0] <= hi - lo <= b[1]), None)
                if band is None:
                    continue
                union = {
                    design: [int(a[lo:hi].any(0).sum()) for a in alive[design]] for design in DESIGNS
                }
                first = union["4bit_blocks"]
                mb = {
                    "8bit": max(table8 + u * full_row for u in union["8bit"]),
                    "4bit": max(table4 + u * full_row for u in union["4bit"]),
                    "4bit_blocks": max(
                        table4 + n * 4 * BLOCKS + u * full_row for u in first
                    ),
                    "4bit_then_8bit": max(
                        table4 + n * 4 * BLOCKS + a * k // 2 + b * full_row
                        for a, b in zip(first, union["4bit_then_8bit"])
                    ),
                }
                records[cut_name, band].append(
                    ({d: max(u) for d, u in union.items()}, {d: v / 1e6 for d, v in mb.items()})
                )
        start = stop
    for (cut_name, band), steps in records.items():
        if not steps:
            print(json.dumps({"case": "survivors", "cut": cut_name, "rows": band, "steps": 0}))
            continue
        out = {"case": "survivors", "cut": cut_name, "rows": band, "steps": len(steps)}
        for design in DESIGNS:
            left = sorted(step[0][design] for step in steps)
            out[design] = {
                "rows_left_p50": left[len(left) // 2],
                "rows_left_p90": left[int(len(left) * 0.9)],
                "mb_mean": round(statistics.fmean(step[1][design] for step in steps), 1),
            }
        print(json.dumps(out), flush=True)
    print(json.dumps({"case": "certificate", "true_best_rows_dropped": dropped}), flush=True)
    return dropped == 0


def speed(weight: torch.Tensor, calls: list[torch.Tensor]) -> bool:
    n, k = weight.shape
    q8, scale8, bound8, _ = build_screen_weights(pack_bf16_weight(weight.clone()))
    q4, scale4, bound4 = build_table(weight)
    values = torch.cat([codes_and_values(part.float())[2] for part in weight.split(1024)])
    norm = torch.linalg.vector_norm(weight.float(), dim=1)
    pool = torch.cat(calls)[: 4 * max(TIMED_ROWS)].to(DEVICE)
    pool = pool.repeat((max(TIMED_ROWS) + len(pool) - 1) // len(pool), 1)
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)
    correct = True
    for rows in TIMED_ROWS:
        x = pool[:rows].contiguous()
        tile = row_tile(rows)
        config = screen_tile_config(tile, k)
        tiles = (n + config["block_N"] - 1) // config["block_N"]
        x_norm = torch.linalg.vector_norm(x.float(), dim=1)
        cut_cols = torch.full((rows,), -1, dtype=torch.int32, device=DEVICE)
        values_out = torch.empty((rows, tiles), dtype=torch.float32, device=DEVICE)
        index_out = torch.empty((rows, tiles), dtype=torch.int32, device=DEVICE)
        tile_max = torch.empty((rows, tiles), dtype=torch.float32, device=DEVICE)
        upper = torch.empty((rows, n), dtype=torch.float32, device=DEVICE)
        screens = {
            "8bit": (screen_vocab_greedy_partials, (q8, scale8, bound8)),
            "4bit": (screen4_vocab_greedy_partials, (q4, scale4, bound4)),
        }
        launch = {}
        for name, (factory, table) in screens.items():
            kernel = factory(n, k, block_M=tile, out_dtype=T.float32, **config)
            launch[name] = lambda kernel=kernel, table=table: kernel(
                x, *table, x_norm, cut_cols, values_out, index_out, tile_max, upper, n
            )
        launch["4bit"]()
        reference = x.float() @ values.T + x_norm[:, None] * bound4
        error = ((upper - reference).abs() / (x_norm[:, None] * norm)).max().item()
        correct &= error < 5e-4
        samples = {name: [] for name in launch}
        for repeat in range(REPEATS + 1):
            for name in list(launch)[:: 1 if repeat % 2 else -1]:
                flush.zero_()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                launch[name]()
                end.record()
                torch.cuda.synchronize()
                if repeat:
                    samples[name].append(begin.elapsed_time(end) * 1e3)
        median = {name: statistics.median(s) for name, s in samples.items()}
        print(json.dumps({
            "case": "speed", "rows": rows, "tile": tile,
            "us": {name: round(v, 1) for name, v in median.items()},
            "us_min_max": {name: [round(min(s), 1), round(max(s), 1)] for name, s in samples.items()},
            "8bit_over_4bit": round(median["8bit"] / median["4bit"], 3),
            "largest_bound_error": error,
        }), flush=True)
    return correct


def main() -> int:
    torch.cuda.set_device(0)
    calls = load_calls()
    head = load_head()
    print(json.dumps({"case": "inputs", "steps": len(calls), "tokens": sum(map(len, calls)),
                      "head": list(head.shape)}), flush=True)
    with torch.inference_mode():
        certified = survivors(head, calls)
        torch.cuda.empty_cache()
        correct = speed(head[: head.shape[0] // RANKS].contiguous(), calls)
    return 0 if certified and correct else 1


if __name__ == "__main__":
    sys.exit(main())
