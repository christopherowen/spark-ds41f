#!/usr/bin/env python3
"""The prefill down-projection with and without weight reuse between tiles.

- ``today``: ``moe_w2_l2_ticket_band`` as the image's serving plan declares it;
- ``reuse``: the same kernel with ``dyn_b_evict`` (this checkout's moe.py, mounted).

TP4 rank shapes: 384 experts, hidden 5,120, 576 inner columns, six experts a token,
ten column bands, the FP32 accumulator kept in L2 as in serving. Both arms get one
layout and must write the same bytes in every one of CHECKS runs. The L2 is flushed
before each timed pass and the arms take turns.

One JSON line per case; exit 0 when every output matched. The speed bar is read from
the lines by hand (README.md).
"""

import importlib.util
import json
import statistics
import sys

import torch

from pipeline_bench import CHECKS, DEVICE, E, HIDDEN, INTER, REPEATS, TILE, TOPK, routes
from spark_ds41.tilelang import moe as image_moe
from spark_ds41.tilelang import prepare
from spark_ds41.tilelang.gemm import scale_words
from spark_ds41.tilelang.linear import _calls
from vllm.config import VllmConfig, set_current_vllm_config

ROWS = (18432, 16384, 9216)  # the evict-first tier starts at 5,384 rows
WORLD = 4


def changed_kernel():
    """``moe_w2_l2_ticket_band`` of the mounted moe.py, beside the image's own."""
    name = "spark_ds41.tilelang.moe_weight_reuse"
    spec = importlib.util.spec_from_file_location(name, "/b/moe_weight_reuse.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.moe_w2_l2_ticket_band


def even_routes(rows, gen):
    """Six distinct experts a row, every expert equally likely."""
    ids = torch.rand((rows, E), generator=gen, device=DEVICE).topk(TOPK, dim=-1).indices
    weights = torch.rand((rows, TOPK), generator=gen, device=DEVICE) + 0.1
    return ids.to(torch.int32).contiguous(), weights.float().contiguous()


def down_weights(gen):
    packed = torch.randint(
        0, 256, (E, HIDDEN, INTER // 2), generator=gen, device=DEVICE, dtype=torch.uint8
    )
    shape = (E, HIDDEN, INTER // 32)
    exps = 119 + torch.randint(0, 2, shape, generator=gen, device=DEVICE, dtype=torch.uint8)
    odd = torch.rand(shape, generator=gen, device=DEVICE) < 0.002
    return packed, torch.where(odd, exps + 3, exps)


def main() -> int:
    torch.cuda.set_device(0)
    device = torch.device(DEVICE, 0)
    gen = torch.Generator(device=DEVICE).manual_seed(88)
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)
    matched = True
    with set_current_vllm_config(VllmConfig()):
        plan = image_moe.MoeExpertsV41Plan(
            E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, world_size=WORLD,
            idx_dtypes=(torch.int32,),
        )
        dispatch = plan.tall_dispatch[torch.int32]
        function, args, kwargs = plan.kernels()["tall_down_l2_ticket"]
        fn_name = getattr(function, "__name__", None) or getattr(
            getattr(function, "func", None), "__name__", None
        )
        assert fn_name == "moe_w2_l2_ticket_band", function
        assert not kwargs.get("dyn_b_evict"), "the image already reuses weights"
        prepare.declare(lambda: _calls(dispatch.kernels()), bind=dispatch.bind)
        kernels = {
            "today": function(*args, **kwargs),
            "reuse": changed_kernel()(*args, **{**kwargs, "dyn_b_evict": True}),
        }
        packed, exps = down_weights(gen)
        weights = plan._present_weight(
            plan.prepare_weight(packed, exps, gate_up=False), device
        )
        del packed, exps
        torch.cuda.empty_cache()
        bands = plan._l2_ticket_bands
        band_n = HIDDEN // bands

        for rows in ROWS:
            for routing, draw in (("skewed", routes), ("even", even_routes)):
                ids, route_weights = draw(rows, gen)
                specs = dispatch.workspace_specs(rows)
                buffers = image_moe.carve(
                    torch.empty(
                        image_moe.workspace_bytes(specs), dtype=torch.uint8, device=DEVICE
                    ),
                    specs,
                )
                layout = dispatch.dispatch(ids, route_weights, buffers, rank_by_expert=True)
                tiles = dispatch.tiles(rows) * TILE
                # Finite FP8 values (no 0x7f / 0xff) under ordinary scales.
                hq = torch.randint(0, 127, (tiles, INTER), generator=gen, device=DEVICE, dtype=torch.uint8)
                hq |= torch.randint(0, 2, hq.shape, generator=gen, device=DEVICE, dtype=torch.uint8) << 7
                h_sf = torch.randint(
                    119, 127, (tiles, 4 * scale_words(INTER)), generator=gen, device=DEVICE, dtype=torch.uint8
                )
                shared = torch.randn((rows, HIDDEN), generator=gen, device=DEVICE).bfloat16()
                accumulator, tickets, counters = plan._ensure_l2_ticket_buffers(
                    rows, bands * (band_n // 256), device
                )
                local = rows // WORLD
                send = torch.empty((bands, WORLD, local, band_n), dtype=torch.bfloat16, device=DEVICE)
                own = torch.empty((bands, local, band_n), dtype=torch.bfloat16, device=DEVICE)

                def run(arm):
                    stream = torch.cuda.current_stream(device).cuda_stream
                    counters.zero_()
                    image_moe._set_l2_persist_window(
                        0, stream, accumulator.data_ptr(), accumulator.nbytes, True
                    )
                    for band in range(bands):
                        kernels[arm](
                            hq.view(torch.float8_e4m3fn), h_sf.view(torch.uint32), *weights,
                            layout["order"], layout["tile_expert"], layout["num_tiles"],
                            shared, accumulator, tickets, counters, send[band], own[band],
                            band, 1, 0, WORLD, local, 0,
                        )
                    image_moe._reset_l2_persist_window(0, stream)

                def output(arm):
                    send.view(torch.uint8).fill_(0xAB)
                    own.view(torch.uint8).fill_(0xAB)
                    flush.zero_()
                    run(arm)
                    return send.view(torch.uint8).clone(), own.view(torch.uint8).clone()

                reference = output("today")
                differs = {
                    arm: sum(
                        not all(torch.equal(a, b) for a, b in zip(output(arm), reference))
                        for _ in range(CHECKS)
                    )
                    for arm in kernels
                }
                matched &= not any(differs.values())
                del reference

                samples = {arm: [] for arm in kernels}
                for repeat in range(REPEATS + 1):
                    for arm in list(kernels) if repeat % 2 else list(kernels)[::-1]:
                        flush.zero_()
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        run(arm)
                        end.record()
                        torch.cuda.synchronize()
                        if repeat:  # the first round warms descriptors
                            samples[arm].append(start.elapsed_time(end) * 1e3)
                used = int(layout["num_tiles"].item())
                experts = layout["tile_expert"][:used]
                followed = int((experts[1:] == experts[:-1]).sum().item())
                slab_mb = HIDDEN * INTER / 2 / 1e6
                median = {arm: statistics.median(s) for arm, s in samples.items()}
                print(json.dumps({
                    "case": "down", "rows": rows, "routing": routing,
                    "tiles": used, "tiles_followed_by_the_same_expert": followed,
                    "weights_mb": {
                        "read_by_every_tile": round(used * slab_mb),
                        "read_once_an_expert": round((used - followed) * slab_mb),
                    },
                    "runs_with_different_bytes": differs,
                    "us": {arm: round(v, 1) for arm, v in median.items()},
                    "us_min_max": {
                        arm: [round(min(s), 1), round(max(s), 1)] for arm, s in samples.items()
                    },
                    "faster_than_today_pct": round(100 * (median["today"] / median["reuse"] - 1), 2),
                }), flush=True)
                del hq, h_sf, shared, send, own, buffers, layout
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
