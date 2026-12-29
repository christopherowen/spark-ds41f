"""Attention at the rows of a decode step: `served`, the parent commit's route; `pair`, a decode and a scanning kernel of which the live rows pick one; and the
kernels alone. `attention_pair.py HEADS[:ROWS,ROWS...]...`: 64 is one Spark, 32 two, 24 three, 16 four. Every arm writes the same bytes. `route` in the note is what the parent serves,
`now` what this checkout serves. The pair is launched at every row count here, also where this checkout does not serve it."""
import sys

import torch

import mla_rows
from ab import compare
from base import load, sources
from spark_ds41.tilelang.sparse_mla import PAIR_ROWS, SparseMlaV41Plan
from tests.kernels.attention.test_deepseek_v41_tilelang import _gen
from tests.kernels.deepseek_v41_contracts import rope_table

D, COPIES = "cuda", 8
ROWS = {64: (12, 18), 32: (18, 24, 36), 24: (30, 36, 48), 16: (30, 36, 48)}


def main():
    gen, rope, old = _gen(28), rope_table(), load("sparse_mla")
    for argument in sys.argv[1:] or ["16"]:
        heads, _, sizes = argument.partition(":")
        heads = int(heads)
        sinks = torch.randn((heads,), generator=gen, device=D)
        options = dict(swa_page_size=128, max_rows=96, emit_mxfp8=True)
        served, now = old.SparseMlaV41Plan(heads, 128, 512, 128, **options), SparseMlaV41Plan(heads, 128, 512, 128, **options)
        pair = SparseMlaV41Plan(heads, 128, 512, 128, pair_max_rows=48, **options)
        decode = old.SparseMlaV41Plan(heads, 128, 512, 128, decode_max_rows=96, **options)
        print(heads, "heads: live limit", PAIR_ROWS[heads][1], sources({name: pair.kernels[name] for name in ("few", "many")} | {"decode": decode.kernels["decode"], "extend": served.kernels["extend"]}), flush=True)
        for rows in [int(r) for r in sizes.split(",")] if sizes else ROWS[heads]:
            route = served.kernel_for(rows)
            arms = {"served": (served, route), "pair": (pair, "pair"), "decode": (decode, "decode"), "extend": (served, "extend")}
            if route == "extend":
                del arms["extend"]
            for live in (1, 2, 3, 4, 5, 6):
                copies = [mla_rows.case(heads, rows, live, 512, gen) for _ in range(COPIES)]
                scratch = [torch.empty(s, dtype=t, device=D) for s, t in decode.scratch_specs(rows, "decode")]

                def arm(plan, route):
                    def launch(i):
                        c = copies[i]
                        plan.run(c["q"], c["swa"], c["swa_idx"], c["swa_len"], sinks, c["positions"], rope, c["out"], idx_cache=c["idx"], idx_indices=c["idx_idx"],
                                 idx_lengths=c["idx_len"], idx_page_table=c["table"], kernel=route, scratch=scratch)
                    return launch

                compare({name: arm(*how) for name, how in arms.items()}, "served", lambda i: copies[i]["out"], count=COPIES, states=("cold", "served"),
                        served=lambda i: copies[i]["q"].copy_(copies[i]["q_source"]), note=dict(heads=heads, rows=rows, live=live, route=route, now=now.kernel_for(rows)))


main()
