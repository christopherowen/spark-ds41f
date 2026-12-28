"""Attention at the rows of a decode step: the decode kernel with one segment a block (`one`, the parent commit) and with as many as fill one wave
(`several`, this checkout), beside the kernels that scan a row's segments one after the other. `attention_segments.py HEADS...`: 64 is one Spark, 32 two,
24 three, 16 four. Every kernel writes the same bytes. `served` in the note is the route the checkout takes at these rows."""
import sys

import torch

import mla_rows
from ab import compare
from base import fit, load, sources
from spark_ds41.tilelang.sparse_mla import SparseMlaV41Plan
from tests.kernels.attention.test_deepseek_v41_tilelang import _gen
from tests.kernels.deepseek_v41_contracts import rope_table

D, COPIES = "cuda", 8
LIVE = {6: (1, 2, 3, 6), 12: (1, 2, 3, 6), 18: (2, 3, 6), 24: (1, 2, 3, 6), 36: (1, 2, 3, 6), 48: (1, 2, 3, 6), 96: (1, 2, 3)}


def main():
    gen, rope, old = _gen(28), rope_table(), load("sparse_mla")
    for heads in [int(a) for a in sys.argv[1:]] or [64]:
        sinks = torch.randn((heads,), generator=gen, device=D)
        options = dict(swa_page_size=128, max_rows=96, emit_mxfp8=True)
        served = SparseMlaV41Plan(heads, 128, 512, 128, **options)
        every = dict(decode_max_rows=96, split_max_rows=96, **options)
        one, several = old.SparseMlaV41Plan(heads, 128, 512, 128, **every), SparseMlaV41Plan(heads, 128, 512, 128, **every)
        arms = {"one": (one, "decode"), "several": (several, "decode"), "extend": (served, "extend")}
        if heads > 16:  # else the blocks of 16 heads are the decode kernel's own
            arms |= {"one16": (one, "split"), "several16": (several, "split")}
        if "extend_compact" in served.kernels:
            arms["extend16"] = (served, "extend_compact")
        kernels = {name: plan.kernels[route] for name, (plan, route) in arms.items()}
        print(heads, "heads", sources(kernels), fit(kernels), flush=True)
        for rows, lives in LIVE.items():
            for live in lives:
                for indexed in (512, 100) if live == 3 else (512,):
                    copies = [mla_rows.case(heads, rows, live, indexed, gen) for _ in range(COPIES)]
                    scratch = [torch.empty(s, dtype=t, device=D) for s, t in several.scratch_specs(rows, "decode")]

                    def arm(plan, route):
                        def launch(i):
                            c = copies[i]
                            plan.run(c["q"], c["swa"], c["swa_idx"], c["swa_len"], sinks, c["positions"], rope, c["out"], idx_cache=c["idx"], idx_indices=c["idx_idx"],
                                     idx_lengths=c["idx_len"], idx_page_table=c["table"], kernel=route, scratch=scratch)
                        return launch

                    compare({name: arm(*how) for name, how in arms.items()}, "one", lambda i: copies[i]["out"], count=COPIES, states=("cold", "served"),
                            served=lambda i: copies[i]["q"].copy_(copies[i]["q_source"]),
                            note=dict(heads=heads, rows=rows, live=live, indexed=indexed, served=served.kernel_for(rows)))


main()
