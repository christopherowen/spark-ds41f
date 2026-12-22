#!/usr/bin/env python3
"""Gate/up of the routed experts at prefill chunk sizes: today's kernel against others.

- ``today``: ``moe_ws_gate_up_fused_96`` as the serving plan declares it;
- ``pipeline``: gate_up_pipeline.py (resident workers, overlapped loads).

``main`` also takes builders with today's signature, for tests of other variants.

TP4 rank shapes: 384 experts, hidden 5,120, 1,152 gate/up rows, six experts a token,
with a skewed expert popularity so many experts end in a part-filled tile. All arms get
the same layout from the plan's own dispatch and must write the same bytes, padding
included, in every one of CHECKS runs. A pass flushes the L2 before each timed launch
and the arms take turns, so drift reaches all of them alike.

One JSON line per row count; exit 0 when every output matched. The speed bar is read
from the lines by hand (README.md).
"""

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import torch

from gate_up_pipeline import gate_up_pipeline
from spark_ds41.tilelang import prepare
from spark_ds41.tilelang.gemm import scale_words
from spark_ds41.tilelang.linear import _calls, cast_mxfp8
from spark_ds41.tilelang.moe import MoeExpertsV41Plan, carve, workspace_bytes
from vllm.config import VllmConfig, set_current_vllm_config

E, TOPK, HIDDEN, INTER, TILE = 384, 6, 5120, 576, 96
ROWS = (18432, 9216, 4608, 512)
REPEATS, CHECKS = 15, 10
DEVICE = "cuda"


def gate_up_weights(gen):
    packed = torch.randint(
        0, 256, (E, 2 * INTER, HIDDEN // 2), generator=gen, device=DEVICE, dtype=torch.uint8
    )
    # Two neighbouring exponents cover nearly every group; one in 500 is an exception.
    shape = (E, 2 * INTER, HIDDEN // 32)
    exps = 119 + torch.randint(0, 2, shape, generator=gen, device=DEVICE, dtype=torch.uint8)
    odd = torch.rand(shape, generator=gen, device=DEVICE) < 0.002
    return packed, torch.where(odd, exps + 3, exps)


def routes(rows, gen):
    """Six distinct experts a row, drawn by a lognormal popularity (Gumbel top-k)."""
    popularity = torch.randn((E,), generator=gen, device=DEVICE)
    noise = torch.rand((rows, E), generator=gen, device=DEVICE).clamp_(1e-9, 1 - 1e-7)
    ids = (popularity - torch.log(-torch.log(noise))).topk(TOPK, dim=-1).indices
    weights = torch.rand((rows, TOPK), generator=gen, device=DEVICE) + 0.1
    return ids.to(torch.int32).contiguous(), weights.float().contiguous()


def report_code(since):
    """Local-memory instructions (register spills) of the kernels compiled by this run."""
    tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not Path(tool).exists():
        print(json.dumps({"case": "code", "note": "no cuobjdump in the image"}), flush=True)
        return
    for cubin in Path(os.environ["TILELANG_CACHE_DIR"]).rglob("kernel.cubin"):
        if cubin.stat().st_mtime < since:
            continue
        sass = subprocess.run([tool, "-sass", str(cubin)], capture_output=True, text=True).stdout
        for name in sorted(set(re.findall(r"Function\s*:\s*(\S+)", sass))):
            if "gate_up" in name:
                print(json.dumps({"case": "code", "kernel": name,
                                  "spill_loads": sass.count("LDL"),
                                  "spill_stores": sass.count("STL"),
                                  "lines": sass.count("\n")}), flush=True)


def main(variants=None) -> int:
    torch.cuda.set_device(0)
    began = time.time()
    gen = torch.Generator(device=DEVICE).manual_seed(88)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)
    counter = torch.zeros((1,), dtype=torch.uint32, device=DEVICE)
    matched = True
    with set_current_vllm_config(VllmConfig()):
        plan = MoeExpertsV41Plan(
            E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, world_size=4, idx_dtypes=(torch.int32,)
        )
        dispatch = plan.tall_dispatch[torch.int32]
        function, args, kwargs = plan.kernels()["tall_gate_up"]
        assert function.__name__ == "moe_ws_gate_up_fused_96", function
        # Only what this test launches is compiled, not the whole plan.
        prepare.declare(lambda: _calls(dispatch.kernels()), bind=dispatch.bind)
        kernels = {
            name: build(*args, **kwargs)
            for name, build in {"today": function, **(variants or {})}.items()
        }
        pipeline = gate_up_pipeline(
            2 * INTER, HIDDEN, topk=TOPK, num_sms=sms, swiglu_limit=10.0
        )
        report_code(began)
        packed, exps = gate_up_weights(gen)
        weights = plan._present_weight(
            plan.prepare_weight(packed, exps, gate_up=True), torch.device(DEVICE)
        )
        del packed, exps
        torch.cuda.empty_cache()

        for rows in ROWS:
            x = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=DEVICE) * 0.5).bfloat16())
            ids, route_weights = routes(rows, gen)
            specs = dispatch.workspace_specs(rows)
            buffers = carve(
                torch.empty(workspace_bytes(specs), dtype=torch.uint8, device=DEVICE), specs
            )
            layout = dispatch.dispatch(ids, route_weights, buffers, rank_by_expert=True)
            tiles = dispatch.tiles(rows) * TILE
            hq = torch.empty((tiles, INTER), dtype=torch.float8_e4m3fn, device=DEVICE)
            h_sf = torch.empty((tiles, 4 * scale_words(INTER)), dtype=torch.uint8, device=DEVICE)
            common = (
                x.values, x.scales.view(torch.uint32), *weights,
                layout["order"], layout["tile_expert"], layout["layout_weights"], hq, h_sf,
            )

            def run_pipeline():
                counter.zero_()
                pipeline(*common, layout["num_tiles"], counter)

            arms = {
                **{name: partial(kernel, *common) for name, kernel in kernels.items()},
                "pipeline": run_pipeline,
            }

            def output(arm):
                hq.view(torch.uint8).fill_(0xAB)
                h_sf.fill_(0xAB)
                flush.zero_()
                arms[arm]()
                return hq.view(torch.uint8).clone(), h_sf.clone()

            reference = output("today")
            differs = {
                arm: sum(
                    not all(torch.equal(a, b) for a, b in zip(output(arm), reference))
                    for _ in range(CHECKS)
                )
                for arm in arms
            }
            matched &= not any(differs.values())

            samples = {arm: [] for arm in arms}
            for repeat in range(REPEATS + 1):
                order = list(arms) if repeat % 2 else list(arms)[::-1]
                for arm in order:
                    flush.zero_()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    arms[arm]()
                    end.record()
                    torch.cuda.synchronize()
                    if repeat:  # the first round warms descriptors
                        samples[arm].append(start.elapsed_time(end) * 1e3)
            used = int(layout["num_tiles"].item())
            half = int((layout["order"].view(-1, TILE)[:used, TILE // 2] < 0).sum().item())
            median = {arm: statistics.median(s) for arm, s in samples.items()}
            print(json.dumps({
                "case": "gate_up", "rows": rows, "tiles": used, "half_tiles": half,
                "runs_with_different_bytes": differs,
                "us": {arm: round(v, 1) for arm, v in median.items()},
                "us_min_max": {arm: [round(min(s), 1), round(max(s), 1)] for arm, s in samples.items()},
                "faster_than_today_pct": {
                    arm: round(100 * (median["today"] / v - 1), 2) for arm, v in median.items()
                },
            }), flush=True)
            del x, common, hq, h_sf, buffers, layout, reference
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
