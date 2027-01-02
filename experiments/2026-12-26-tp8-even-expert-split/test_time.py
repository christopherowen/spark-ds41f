# SPDX-License-Identifier: Apache-2.0
"""Time of the two decode kernels over a cold L2, with a rank's zeros computed and left
in memory (``half_slab``). Reports; fails only when the clock is unusable.

The scale codes hold one exception in a hundred, an assumption: a checkpoint's rate is its
own. The routes are random over the model's 384 experts.
"""

import statistics

import torch
from spark_ds41.model.expert_split import expert_split, fill_tails
from spark_ds41.tilelang.linear import cast_mxfp8
from spark_ds41.tilelang.moe import workspace_bytes
from tests.kernels.moe.test_deepseek_v41_tilelang_moe import (
    LIMIT,
    _experts,
    _gen,
    _plan,
    _routes,
)

DEVICE = "cuda"
HIDDEN, TOPK, UNIQUE, COPIES = 5120, 6, 64, 6
ROWS = [6, 24, 48, 96, 192]
REPEATS = 40
FLUSH_BYTES = 128 << 20  # several times the L2
NOISE = 1.5  # percent
KERNELS = ("decode_w13_1bit", "decode_w2_1bit")


def _scales(shape, seed):
    gen = _gen(seed)
    codes = torch.randint(118, 120, shape, generator=gen, device=DEVICE)
    rare = torch.rand(shape, generator=gen, device=DEVICE) < 0.01
    return torch.where(rare, 121, codes).to(torch.uint8)


def _record(plan):
    calls = {}
    for name in KERNELS:
        kernel = getattr(plan, name)

        def launch(*args, name=name, kernel=kernel):
            calls[name] = (kernel, args)
            return kernel(*args)

        setattr(plan, name, launch)
    return calls


def test_time():
    split = expert_split(2304, 8, 0)
    w13, w13_sf, _ = _experts(UNIQUE, 2 * split.stored, HIDDEN, 1)
    w2, w2_sf, _ = _experts(UNIQUE, HIDDEN, split.stored, 2)
    w13_sf, w2_sf = _scales(w13_sf.shape, 21), _scales(w2_sf.shape, 22)
    fill_tails(split, w13, w13_sf, w2, w2_sf)
    raw = [t.repeat(COPIES, 1, 1) for t in (w13, w13_sf, w2, w2_sf)]
    config = {
        "swiglu_limit": LIMIT,
        "world_size": 8,
        "idx_dtypes": (torch.int32,),
        "max_rows": max(ROWS),
    }
    plans = {
        name: _plan(UNIQUE * COPIES, TOPK, HIDDEN, split.stored, **config, **kw)
        for name, kw in (("320", {}), ("288", {"half_slab": True}))
    }
    weights = plans["320"].prepare_weights(*raw)
    del raw
    records = {name: _record(plan) for name, plan in plans.items()}
    cases = {"320": "320", "288": "288", "320-again": "320"}
    flush = torch.zeros(FLUSH_BYTES, dtype=torch.uint8, device=DEVICE)
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    table = []
    for rows in ROWS:
        x = (
            torch.randn((rows, HIDDEN), generator=_gen(3), device=DEVICE) * 0.5
        ).bfloat16()
        shared = torch.randn(
            (rows, HIDDEN), generator=_gen(5), device=DEVICE
        ).bfloat16()
        ids, route_weights = _routes(rows, UNIQUE * COPIES, TOPK, 4 + rows, torch.int32)
        outs, keep = {}, []
        for name, plan in plans.items():
            outs[name] = torch.empty_like(x)
            keep.append(
                torch.empty(
                    workspace_bytes(plan.workspace_specs(rows, ids.dtype)),
                    dtype=torch.uint8,
                    device=DEVICE,
                )
            )
            plan.run(
                cast_mxfp8(x), ids, route_weights, weights, outs[name], keep[-1], shared
            )
        want = outs["320"].clone()
        times = {name: [] for name in cases}
        names = list(cases)
        for turn in range(REPEATS + 2):
            for name in names[turn % 3 :] + names[: turn % 3]:
                record = records[cases[name]]
                flush.add_(1)
                torch.cuda.synchronize()
                marks[0].record()
                for mark, kernel in zip(marks[1:], KERNELS, strict=True):
                    launch, args = record[kernel]
                    launch(*args)
                    mark.record()
                torch.cuda.synchronize()
                if turn >= 2:
                    times[name].append(
                        [marks[i].elapsed_time(marks[i + 1]) * 1e3 for i in range(2)]
                    )
        assert torch.equal(outs["320"], want) and torch.equal(outs["288"], want)
        us = {
            name: [statistics.median(c) for c in (*zip(*t, strict=True), map(sum, t))]
            for name, t in times.items()
        }
        change = {
            name: [100 * (a / b - 1) for a, b in zip(us[name], us["320"], strict=True)]
            for name in names
        }
        table.append({"rows": rows, "us": us, "change_percent": change})
        print(
            f"\nTIME {rows:3d} rows (w13, w2, both): "
            + "; ".join(
                f"{name} "
                + ", ".join(
                    f"{u:.1f} us ({c:+.1f}%)"
                    for u, c in zip(us[name], change[name], strict=True)
                )
                for name in names
            ),
            flush=True,
        )
    gains = [
        -statistics.mean(r["change_percent"]["288"][i] for r in table) for i in range(3)
    ]
    noise = max(abs(r["change_percent"]["320-again"][2]) for r in table)
    print(
        f"MEAN 288 faster by: w13 {gains[0]:.1f}%, w2 {gains[1]:.1f}%, both {gains[2]:.1f}%; "
        f"the two 320 readings differ by at most {noise:.1f}%",
        flush=True,
    )
    assert noise <= NOISE, "the clock is unusable"
