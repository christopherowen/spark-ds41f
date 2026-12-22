#!/usr/bin/env python3
"""Does a gather load return the right rows on this GPU, and is it as fast as our copies?

Both ways fill the same tile from the same rows: 96 rows by 128 bytes, in the swizzled
layout the block-scaled multiply reads.

- ``copies``: 768 copies of 16 bytes, as the gate/up kernel does today;
- ``gather``: 24 gathers of four rows each.

First every byte of every tile is compared with the source, for the row lists prefill
makes (ascending, no repeats) and for random ones with repeats. Then the same loads are
timed without the comparison, two tiles in flight, from memory and from a warm L2.

One JSON line per case; exit 0 when no byte was wrong.
"""

import json
import statistics
import sys

import tilelang
import tilelang.language as T
import torch
from gather4 import WIDTH, gather4
from tilelang.layout import make_swizzled_layout

from spark_ds41.tilelang.moe import _WS_GATE_UP_PASS_CONFIGS

HIDDEN, TILE = 5120, 96
EXPERTS, TILES_PER_EXPERT = 384, 3  # 110,592 row reads: 18,432 tokens, six experts each
REPEATS, CHECKS = 15, 10
DEVICE = "cuda"


@tilelang.jit(pass_configs=_WS_GATE_UP_PASS_CONFIGS)
def load_tiles(K: int, gather: bool, check: bool):
    steps = K // WIDTH
    assert steps % 2 == 0
    timed = not check
    rows, tiles = T.dynamic("rows, tiles")

    @T.prim_func
    def load_tiles_96(
        Src: T.Tensor((rows, K), T.uint8),
        Order: T.Tensor((tiles, TILE), T.int32),
        Wrong: T.Tensor((tiles, 128), T.int32),
    ):
        with T.Kernel(tiles, threads=128) as (t,):
            tile = T.alloc_shared((2, TILE, WIDTH), T.uint8)
            T.annotate_layout({tile: make_swizzled_layout(tile)})
            full = T.alloc_barrier([128, 128])
            mine = T.alloc_local((6,), T.int32)
            wrong = T.alloc_var(T.int32)
            wrong = 0
            tx = T.get_thread_binding()
            if gather:
                for c in T.unroll(4):
                    mine[c] = Order[t, T.min(tx, TILE // 4 - 1) * 4 + c]
            else:
                for c in T.unroll(6):
                    mine[c] = Order[t, (c * 128 + tx) // 8]
            for ko in T.serial(steps):
                s = ko % 2
                phase = (ko // 2) & 1
                if timed and (ko >= 2):
                    T.barrier_wait(full[s], phase ^ 1)
                if gather:
                    if tx == 0:
                        T.mbarrier_expect_tx(full[s], TILE * WIDTH)
                    if tx < TILE // 4:
                        gather4(
                            Src, tile, s, tx * 4, ko * WIDTH,
                            [mine[0], mine[1], mine[2], mine[3]], full[s],
                        )
                    T.barrier_arrive(full[s])
                else:
                    for c in T.unroll(6):
                        seg = c * 128 + tx
                        T.ptx_cp_async(
                            T.access_ptr(tile[s, seg // 8, seg % 8 * 16], "w", 16),
                            T.access_ptr(Src[mine[c], ko * WIDTH + seg % 8 * 16], "r", 16),
                            16,
                        )
                    T.cp_async_barrier_noinc(full[s])
                if check:
                    T.barrier_wait(full[s], phase)
                    for r in T.serial(TILE):
                        if tile[s, r, tx] != Src[Order[t, r], ko * WIDTH + tx]:
                            wrong = wrong + 1
                    T.sync_threads()
            if timed:
                for stage in T.unroll(2):
                    T.barrier_wait(full[stage], (steps // 2 - 1) & 1)
            Wrong[t, tx] = wrong

    return load_tiles_96


def orders(rows, gen):
    """Row lists of every tile: as prefill makes them, and random with repeats."""
    noise = torch.rand((EXPERTS, rows), generator=gen, device=DEVICE)
    routed = noise.topk(TILES_PER_EXPERT * TILE, dim=-1).indices.sort(dim=-1).values
    random = torch.randint(0, rows, (EXPERTS * TILES_PER_EXPERT, TILE), generator=gen, device=DEVICE)
    random[:, 4:8] = random[:, 4:5]  # one row four times in a gather
    random[:, 0], random[:, 95] = rows - 1, 0
    return {name: order.reshape(-1, TILE).to(torch.int32).contiguous()
            for name, order in (("routed", routed), ("random", random))}


def main() -> int:
    torch.cuda.set_device(0)
    gen = torch.Generator(device=DEVICE).manual_seed(88)
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)
    ways = {"copies": False, "gather": True}
    checks = {way: load_tiles(HIDDEN, gather, True) for way, gather in ways.items()}
    timed = {way: load_tiles(HIDDEN, gather, False) for way, gather in ways.items()}
    total = 0
    for rows, cold in ((18432, True), (2048, False)):  # 94 MB, and 10 MB that stays in the L2
        src = torch.randint(0, 256, (rows, HIDDEN), generator=gen, device=DEVICE, dtype=torch.uint8)
        lists = orders(rows, gen)
        wrong = torch.empty((EXPERTS * TILES_PER_EXPERT, 128), dtype=torch.int32, device=DEVICE)
        for name, order in lists.items():
            bad = dict.fromkeys(ways, 0)
            for _ in range(CHECKS):
                for way, kernel in checks.items():
                    wrong.fill_(-1)  # a tile that never ran must not read as correct
                    flush.zero_()
                    kernel(src, order, wrong)
                    bad[way] += int(torch.where(wrong < 0, 1, wrong).sum().item())
            total += sum(bad.values())
            print(json.dumps({"case": "bytes", "rows": rows, "order": name,
                              "wrong_bytes": bad}), flush=True)

        samples = {way: [] for way in ways}
        for repeat in range(REPEATS + 1):
            for way in list(ways) if repeat % 2 else list(ways)[::-1]:
                if cold:
                    flush.zero_()
                else:
                    timed[way](src, lists["routed"], wrong)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                timed[way](src, lists["routed"], wrong)
                end.record()
                torch.cuda.synchronize()
                if repeat:  # the first round warms descriptors
                    samples[way].append(start.elapsed_time(end) * 1e3)
        median = {way: statistics.median(s) for way, s in samples.items()}
        loaded = EXPERTS * TILES_PER_EXPERT * TILE * HIDDEN
        print(json.dumps({
            "case": "speed", "rows": rows, "l2": "cold" if cold else "warm",
            "us": {way: round(v, 1) for way, v in median.items()},
            "us_min_max": {way: [round(min(s), 1), round(max(s), 1)] for way, s in samples.items()},
            "gb_per_s": {way: round(loaded / v / 1e3, 1) for way, v in median.items()},
        }), flush=True)
        del src, lists, wrong
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
