"""The attention kernel's routes at the rows a decode step launches and the rows that are live in it.

A step launches a fixed number of rows for each request (1 token and 5 drafts); rows past the drafts kept are dead: their lengths are 0 and the kernel writes
zeros for them. `mla_rows.py HEADS...`: 64 is one Spark, 32 two, 24 three, 16 four. Every route writes the same bytes; the plan picks one by launched rows.
"""
import sys

import torch

from ab import compare
from base import sources
from spark_ds41.tilelang.sparse_mla import HEAD_DIM, SparseMlaV41Plan
from tests.kernels.attention.test_deepseek_v41_tilelang import _gen, _pack_idx, _pack_swa, _paged
from tests.kernels.deepseek_v41_contracts import rope_table

DEVICE, COPIES = "cuda", 8
LIVE = {6: (1, 2, 3, 6), 12: (2, 3, 6), 18: (3, 6), 24: (2, 3, 6), 36: (2, 3, 6), 48: (2, 3, 6), 96: (2, 3)}


def case(heads, rows, live, indexed, gen):
    pages, context = 24, 4096
    q = torch.randn((rows, heads, HEAD_DIM), generator=gen, device=DEVICE).bfloat16()
    alive = (torch.arange(rows, device=DEVICE) % 6) < live
    pick = lambda width, extent: torch.stack([torch.randperm(extent, generator=gen, device=DEVICE)[:width] for _ in range(rows)]).to(torch.int32)
    return dict(
        q=q, q_source=q.clone(),
        swa=_paged(_pack_swa(torch.randn((pages * 128, HEAD_DIM), generator=gen, device=DEVICE)), 128), swa_idx=pick(128, pages * 128),
        swa_len=torch.where(alive, 128, 0).to(torch.int32),
        idx=_paged(_pack_idx(torch.randn((40 * 128, HEAD_DIM), generator=gen, device=DEVICE)), 128), idx_idx=pick(512, context),
        idx_len=torch.where(alive, indexed, 0).to(torch.int32),
        table=torch.stack([torch.randperm(40, generator=gen, device=DEVICE)[:32] for _ in range(rows)]).to(torch.int32),
        positions=torch.randint(0, 4096, (rows,), generator=gen, device=DEVICE),
        out=(torch.empty((rows, heads, HEAD_DIM), dtype=torch.float8_e4m3fn, device=DEVICE), torch.empty((rows, heads, HEAD_DIM // 32), dtype=torch.uint8, device=DEVICE)),
    )


def main():
    gen = _gen(28)
    rope, sinks = rope_table(), {}
    for heads in [int(a) for a in sys.argv[1:]] or [64]:
        sinks = torch.randn((heads,), generator=gen, device=DEVICE)
        options = dict(swa_page_size=128, max_rows=96, emit_mxfp8=True)
        served = SparseMlaV41Plan(heads, 128, 512, 128, **options)
        split = SparseMlaV41Plan(heads, 128, 512, 128, decode_max_rows=96, split_max_rows=96, **options)
        plans = {"split": split, "decode": split, "extend": served, "extend_compact": served}
        if "extend_compact" not in served.kernels:
            plans["extend_compact"] = SparseMlaV41Plan(heads, 128, 512, 128, decode_max_rows=1, split_max_rows=1, **options)
        plans = {route: plan for route, plan in plans.items() if route in plan.kernels}
        if heads <= 16:  # one block of 16 heads either way: the same kernel
            del plans["split"]
        print(heads, "heads: split to", served.split_max_rows, "decode to", served.decode_max_rows, "compact to", served.extend_compact_max_rows,
              sources({route: plan.kernels[route] for route, plan in plans.items()}), flush=True)
        for rows, lives in LIVE.items():
            for live in lives:
                for indexed in (512, 100):
                    copies = [case(heads, rows, live, indexed, gen) for _ in range(COPIES)]
                    scratch = [torch.empty(s, dtype=t, device=DEVICE) for s, t in split.scratch_specs(rows, "split")]

                    def arm(route):
                        def launch(i):
                            c = copies[i]
                            plans[route].run(c["q"], c["swa"], c["swa_idx"], c["swa_len"], sinks, c["positions"], rope, c["out"], idx_cache=c["idx"], idx_indices=c["idx_idx"],
                                             idx_lengths=c["idx_len"], idx_page_table=c["table"], kernel=route, scratch=scratch)
                        return launch

                    compare({route: arm(route) for route in plans}, served.kernel_for(rows) if served.kernel_for(rows) in plans else "decode", lambda i: copies[i]["out"], count=COPIES,
                            served=lambda i: copies[i]["q"].copy_(copies[i]["q_source"]), note=dict(heads=heads, rows=rows, live=live, indexed=indexed, route=served.kernel_for(rows)))


if __name__ == "__main__":
    main()
