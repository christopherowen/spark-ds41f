#!/usr/bin/env python3
"""usage: window_bench.py OUT.json SPARKS     The WO window with the real WO-A and WO-B kernels, by the fill's pace, for a rank of 1, 2, 3 or 4 Sparks.

The bench of 2026-12-23-prefetch-probe-gating (its notes hold here too) with other arms and one repair. One window on two streams, from a cold L2:

    side stream   [ prefetch of WO-A's and WO-B's weights ]
    main stream   [ latency-bound stand-in ][ WO-A ][ WO-B ]

There the arm `landed` loaded the window with the four-block timer, which delivers about half of it, and so understated what a fill can gain. Here it is loaded twice
with a slow schedule. The old bench also emptied the L2 with that timer; here every line of the flush is read.

"before": the prefetch of the base commit with 4 blocks (as served) and 1. "now": this commit's, by its rate in GB/s. Random weights, the image's kernels. Outputs are
compared with those of a window without a prefetch. Exit 1: some bytes differ. Exit 2: the bench did not measure what it claims to."""

import importlib.util
import json
import statistics
import sys

import torch
from stand_ins import WALKERS, spin_kernel, walk_kernel
from torch import nn

from spark_ds41.tilelang import l2_prefetch_base as l2pf
from spark_ds41.tilelang import l2_prefetch_kernel as now
from spark_ds41.tilelang.wo import TileLangWOProjection
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.v1.worker.workspace import use_preallocated_workspace

DEVICE = "cuda"
SPARKS = int(sys.argv[2])
# 64 heads of 512 in 8 groups, rank 1,024 a group, hidden 5,120. Three Sparks hold 3, 3 and 2 groups; this is a rank with 3.
GROUPS = {1: 8, 2: 4, 3: 3, 4: 2}[SPARKS]
HEADS, HEAD_DIM, RANK, HIDDEN = 8 * GROUPS, 512, 1024, 5120
LAYERS = max(2, -(-76 // (9 * GROUPS)))  # at least 76 MB, three times the L2
CHUNK = 65536
ROWS = (1, 6, 16) if SPARKS < 3 else (1, 6, 16, 32)
GAPS_US = (8, 25, 60)
RATES = (180, 200, 220, 240)
ARMS = ("none", "landed", "before", "before-again", "before-1-block", *(f"now-{r}" for r in RATES))
REPEATS = 45  # five times each order of the nine arms
SPIN_NS = 2_000_000
FILL_ROWS = 6


def budget(rows):
    """The shapes' WO window: 15 MB, 18 on two Sparks; at 17 to 32 rows 12, 10 on four."""
    return 1_000_000 * ((10 if SPARKS == 4 else 12) if 17 <= rows <= 32 else 18 if SPARKS == 2 else 15)


def launcher(path, blocks, name, **constants):
    """The prefetch kernel of a module file, loaded for itself, with other values for its constants."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key, value in constants.items():
        assert hasattr(module, key), key
        setattr(module, key, value)
    return module.compile_launcher(blocks, 32, CHUNK)


def block32(n, k, gen):
    layer = nn.Module()
    layer.weight = (torch.randn((n, k), generator=gen, device=DEVICE) * 2).to(torch.float8_e4m3fn)
    exps = torch.randint(118, 123, (n // 32, k // 32), generator=gen, device=DEVICE)
    layer.weight_scale_inv = exps.to(torch.uint8).view(torch.float8_e8m0fnu)
    return layer


class Marked:
    """WO-A, followed on its stream by an event if one is set."""

    def __init__(self, wo_a, stream):
        self._wo_a, self._stream, self.event = wo_a, stream, None

    def __getattr__(self, name):
        return getattr(self._wo_a, name)

    def __call__(self, *args):
        self._wo_a(*args)
        if self.event is not None:
            self.event.record(self._stream)


class Bench:
    def __init__(self):
        gen = torch.Generator(device=DEVICE).manual_seed(88)
        self.main, self.side = torch.cuda.Stream(), torch.cuda.Stream()
        self.device = torch.device(DEVICE, 0)
        before = {n: launcher("/w/l2_prefetch_kernel_before.py", n, f"fill_before_{n}") for n in (4, 1)}
        self.slow = launcher(now.__file__, 4, "fill_slow", _FILL_GB_S=140)
        self.launch = {
            "none": None,
            "landed": None,
            "before": before[4],
            "before-again": before[4],
            "before-1-block": before[1],
            **{f"now-{r}": launcher(now.__file__, 4, f"fill_now_{r}", _FILL_GB_S=r) for r in RATES},
        }
        self.spin, self.spun = spin_kernel(), torch.zeros(1, dtype=torch.int32, device=DEVICE)

        self.layers = []
        for _ in range(LAYERS):
            wo = TileLangWOProjection(
                block32(GROUPS * RANK, HEADS // GROUPS * HEAD_DIM, gen),
                block32(HIDDEN, GROUPS * RANK, gen),
                groups=GROUPS,
            )
            wo.declare_kernels()
            segments = wo.l2_segments()
            plans = {b: l2pf.make_plan(segments, b, self.device)[0] for b in {budget(r) for r in ROWS}}
            wo.a = Marked(wo.a, self.main)
            self.layers.append((wo, plans))
        self.scratch = torch.empty(32 << 20, dtype=torch.uint8, device=DEVICE)
        self.inputs, self.out = {}, {}
        for rows in ROWS:
            o = torch.randn((rows, HEADS * HEAD_DIM), generator=gen, device=DEVICE).bfloat16()
            # WO-A's input as the attention kernels hand it over: MXFP8 values and scales.
            _, values, scales = self.layers[0][0].a._cast_input(o)
            self.inputs[rows] = (values, scales)
            self.out[rows] = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=DEVICE)

        blocks = torch.cuda.get_device_properties(0).multi_processor_count
        order = torch.randperm(16 << 20, generator=gen, device=DEVICE).to(torch.int32)
        self.table = torch.empty_like(order)
        self.table[order.long()] = order.roll(-1)
        self.walk = walk_kernel(blocks)
        self.walked = torch.zeros((blocks, WALKERS), dtype=torch.int32, device=DEVICE)

        # 64 MB: the L2 is left holding these lines, clean and at the priority the prefetched
        # weights had, so no earlier sample's weights stay behind. The slow schedule loads them all.
        self.flush = torch.zeros(16 << 20, dtype=torch.float32, device=DEVICE)
        self.flush_plan = l2pf.L2PrefetchPlan(
            [l2pf.tensor_segment("flush", self.flush)], self.device
        )
        self.flushed = torch.zeros((), dtype=torch.float32, device=DEVICE)
        self.taken = self.late = 0
        self.wrong = {}
        self.reference = {}
        torch.cuda.synchronize()  # all of this was made on the default stream

    def project(self, layer, rows):
        with use_preallocated_workspace(self.scratch):
            self.layers[layer][0](self.inputs[rows], self.out[rows])

    def sample(self, arm, rows, steps=0, *, parts=False, after_fill=False):
        """Microseconds of one window, or None if the host was late.

        ``parts`` adds events between the kernels (they stop a kernel from starting under
        the one before it, so the total comes from samples without them). ``after_fill``
        makes the main stream wait for the prefetch kernel's end.
        """
        layer = self.taken % LAYERS
        self.taken += 1
        wo, plans = self.layers[layer]
        launch, plan = self.launch[arm], plans[budget(rows)]
        event = lambda: torch.cuda.Event(enable_timing=True)
        start, filled, walked, wo_a, end = (event() for _ in range(5))
        with torch.cuda.stream(self.main):
            self.out[rows].fill_(float("nan"))
            self.slow(self.flush_plan.segs, self.main.cuda_stream)
            torch.sum(self.flush, dim=0, out=self.flushed)
            if arm == "landed":
                for _ in range(2):
                    self.slow(plan.segs, self.main.cuda_stream)
            self.spin(self.spun, SPIN_NS)
            start.record(self.main)
            if launch is not None:
                self.side.wait_event(start)
                launch(plan.segs, self.side.cuda_stream)
                filled.record(self.side)
                if after_fill:
                    self.main.wait_event(filled)
            if steps:
                self.walk(self.table, self.walked, steps)
                if parts:
                    walked.record(self.main)
            wo.a.event = wo_a if parts else None
            self.project(layer, rows)
            end.record(self.main)
            late = start.query()
        torch.cuda.synchronize()
        wo.a.event = None
        self.check(arm, layer, rows, steps)
        if late:
            self.late += 1
            return None
        us = lambda a, b: a.elapsed_time(b) * 1e3
        times = {"chain": us(start, end)}
        if launch is not None:
            times["fill"] = us(start, filled)
            if after_fill:
                times["after"] = us(filled, end)
        if parts:
            times.update(walk=us(start, walked), wo_a=us(walked, wo_a), wo_b=us(wo_a, end))
        return times

    def check(self, arm, layer, rows, steps):
        """Every sample's outputs against the first ones, which no prefetch ran beside."""
        results = {("wo", layer, rows): self.out[rows].view(torch.uint8)}
        if steps:
            results["walk", steps] = self.walked
        for key, value in results.items():
            if key not in self.reference:
                assert arm == "none", f"no reference for {key}"
                self.reference[key] = value.clone()
                torch.cuda.synchronize()  # before the next sample overwrites it
            elif not torch.equal(value, self.reference[key]):
                self.wrong[arm] = self.wrong.get(arm, 0) + 1

    def times(self, arms, rows, steps=0, **kind):
        """Each time an arm, the arms taking turns in rotating order."""
        taken_us = {arm: {} for arm in arms}
        for repeat in range(REPEATS):
            shift = repeat % len(arms)
            order = [*arms[shift:], *arms[:shift]]
            for arm in order if repeat % 2 else order[::-1]:
                for _ in range(5):
                    taken = self.sample(arm, rows, steps, **kind)
                    if taken is not None:
                        break
                else:
                    raise RuntimeError("the host cannot queue a window within the spin")
                for name, value in taken.items():
                    taken_us[arm].setdefault(name, []).append(value)
        spread = {
            arm: [round(v, 1) for v in statistics.quantiles(t["chain"], n=10)[::8]]
            for arm, t in taken_us.items()
        }
        return (
            {arm: {n: center(v) for n, v in t.items()} for arm, t in taken_us.items()},
            spread,
        )


def center(values):
    """Mean of the middle 60%: steadier than a median where the clock ticks coarsely."""
    cut = len(values) // 5
    return statistics.fmean(sorted(values)[cut : len(values) - cut])


RECORDS = []


def show(record):
    RECORDS.append(record)
    print(json.dumps(record), flush=True)


def rounded(table):
    return {arm: {n: round(v, 1) for n, v in t.items()} for arm, t in table.items()}


def main() -> int:
    torch.cuda.set_device(0)
    with set_current_vllm_config(VllmConfig()):
        bench = Bench()
        show({"case": "plan", "mb": {b: p.describe() for b, p in bench.layers[0][1].items()}})

        # Compile and load everything, and take each layer's reference without a prefetch.
        for rows in ROWS:
            for _ in range(LAYERS):
                bench.sample("none", rows)
            for arm in ARMS:
                bench.sample(arm, rows)

        # How long the walk takes a step, then the steps of each gap.
        probe = 200
        bench.sample("none", 1, probe)
        walk = bench.times(("none",), 1, probe, parts=True)[0]["none"]["walk"]
        gaps = {gap: max(1, round(gap / (walk / probe))) for gap in GAPS_US}
        show({"case": "walk", "ns_a_step": round(1e3 * walk / probe), "steps": gaps})

        # Has the data landed when the kernel ends? WO right after it, against "landed".
        fill, _ = bench.times(ARMS, FILL_ROWS, after_fill=True)
        cold, landed = fill["none"]["chain"], fill["landed"]["chain"]
        show({
            "case": "fill", "rows": FILL_ROWS, "cold_us": round(cold, 1), "landed_us": round(landed, 1),
            "us": rounded({arm: t for arm, t in fill.items() if "fill" in t}),
        })

        chain, wo_a = {}, {}
        for rows in ROWS:
            for gap, steps in gaps.items():
                bench.sample("none", rows, steps)
                total, spread = bench.times(ARMS, rows, steps)
                parts, _ = bench.times(ARMS, rows, steps, parts=True)
                cell = f"{rows} rows, {gap} us"
                chain[cell] = {arm: t["chain"] for arm, t in total.items()}
                wo_a[cell] = {arm: t["wo_a"] for arm, t in parts.items()}
                show({
                    "case": "window", "rows": rows, "gap_us": gap,
                    "chain_us": {arm: round(v, 1) for arm, v in chain[cell].items()},
                    "chain_us_p10_p90": spread,
                    "parts_us": rounded(parts),
                    "vs_before_pct": {
                        arm: round(100 * (v / chain[cell]["before"] - 1), 2)
                        for arm, v in chain[cell].items()
                    },
                })

        validity = {
            "nothing is faster than landed": landed <= 2 + min(t["after"] for t in fill.values() if "after" in t),
            "landed is faster than cold": landed < cold,
            "a prefetch speeds up what follows it": fill["now-180"]["after"] < 0.9 * cold,
            "under a tenth of the samples were late": bench.late < 0.1 * bench.taken,
        }
        show({"case": "validity", **validity, "late": bench.late, "samples": bench.taken})
        show({"case": "bytes", "samples_with_different_bytes": bench.wrong})
        cells = list(chain)
        saved = {arm: [chain[c]["before"] - chain[c][arm] for c in cells] for arm in ARMS}
        show({"case": "saved us a window against the fill as served", "sparks": SPARKS,
              **{arm: {"mean": round(statistics.fmean(v), 1), "least": round(min(v), 1), "most": round(max(v), 1)} for arm, v in saved.items()}})
    json.dump(RECORDS, open(sys.argv[1], "w"), indent=1)
    if bench.wrong:
        return 1
    return 0 if all(validity.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
