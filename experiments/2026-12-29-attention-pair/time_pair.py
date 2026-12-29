"""The pair of attention kernels against the one kernel that is served, by the live rows of the launch. `time_pair.py HEADS[:ROWS,ROWS...]...`

64 heads are one Spark, 32 two, 24 three, 16 four, 8 eight. A step launches six rows a request, of which the first LIVE are live. `served` is this checkout without the pair,
`decode` the splitting kernel alone. `first kernel alone` is what the pair's first kernel costs when it ends at once: a train of it with every row live.
"""
import statistics, sys

import torch

import ab
from base import fit, sources
from spark_ds41.tilelang.sparse_mla import HEAD_DIM, PAIR_ROWS, SparseMlaV41Plan
from tests.kernels.attention.test_deepseek_v41_tilelang import _gen, _pack_idx, _pack_swa, _paged
from tests.kernels.deepseek_v41_contracts import rope_table

DEVICE, COPIES = "cuda", 32  # a cold launch takes 17 to 50 us: enough separate arguments for a train of 500 us
ROWS = {64: (12,), 32: (24,), 24: (30, 36, 48), 16: (36, 42, 48), 8: (36, 48)}


def case(heads, rows, live, indexed, gen):
    pages = 24
    q = torch.randn((rows, heads, HEAD_DIM), generator=gen, device=DEVICE).bfloat16()
    alive = (torch.arange(rows, device=DEVICE) % 6) < live
    pick = lambda width, extent: torch.stack([torch.randperm(extent, generator=gen, device=DEVICE)[:width] for _ in range(rows)]).to(torch.int32)
    return dict(
        q=q, q_source=q.clone(),
        swa=_paged(_pack_swa(torch.randn((pages * 128, HEAD_DIM), generator=gen, device=DEVICE)), 128), swa_idx=pick(128, pages * 128),
        swa_len=torch.where(alive, 128, 0).to(torch.int32),
        idx=_paged(_pack_idx(torch.randn((40 * 128, HEAD_DIM), generator=gen, device=DEVICE)), 128), idx_idx=pick(512, 4096),
        idx_len=torch.where(alive, indexed, 0).to(torch.int32),
        table=torch.stack([torch.randperm(40, generator=gen, device=DEVICE)[:32] for _ in range(rows)]).to(torch.int32),
        positions=torch.randint(0, 4096, (rows,), generator=gen, device=DEVICE),
        out=(torch.empty((rows, heads, HEAD_DIM), dtype=torch.float8_e4m3fn, device=DEVICE), torch.empty((rows, heads, HEAD_DIM // 32), dtype=torch.uint8, device=DEVICE)),
    )


def main():
    gen, rope = _gen(29), rope_table()
    for heads, chosen in [(int(a.split(":")[0]), [int(r) for r in a.split(":")[1].split(",")] if ":" in a else None) for a in sys.argv[1:] or ["16"]]:
        sinks = torch.randn((heads,), generator=gen, device=DEVICE)
        options = dict(swa_page_size=128, max_rows=96, emit_mxfp8=True)
        served = SparseMlaV41Plan(heads, 128, 512, 128, pair_max_rows=0, **options)
        pair = SparseMlaV41Plan(heads, 128, 512, 128, **options)
        decode = SparseMlaV41Plan(heads, 128, 512, 128, decode_max_rows=96, pair_max_rows=0, **options)
        kernels = {name: pair.kernels[name] for name in ("few", "many")} | {"decode": decode.kernels["decode"]}
        print(heads, "heads: pair to", pair.pair_max_rows, "rows, live limit", PAIR_ROWS[heads][1], sources(kernels), fit(kernels), flush=True)
        for rows in chosen or ROWS[heads]:
            route = served.kernel_for(rows)
            paired = pair.kernel_for(rows) == "pair"  # at other rows only the splitting kernel is timed
            for live in (1, 2, 3, 4, 5, 6):
                for indexed in (512, 100):
                    copies = [case(heads, rows, live, indexed, gen)]
                    own = lambda v: tuple(t.clone() for t in v) if isinstance(v, tuple) else v.clone()
                    copies += [{name: own(v) for name, v in copies[0].items()} for _ in range(COPIES - 1)]
                    scratch = [torch.empty(s, dtype=t, device=DEVICE) for s, t in decode.scratch_specs(rows, "decode")]

                    def arm(plan, route):
                        def launch(i):
                            c = copies[i]
                            plan.run(c["q"], c["swa"], c["swa_idx"], c["swa_len"], sinks, c["positions"], rope, c["out"], idx_cache=c["idx"], idx_indices=c["idx_idx"],
                                     idx_lengths=c["idx_len"], idx_page_table=c["table"], kernel=route, scratch=scratch)
                        return launch

                    arms = {"served": arm(served, route), **({"pair": arm(pair, "pair")} if paired else {}), "decode": arm(decode, "decode")}
                    ab.compare(arms, "served", lambda i: copies[i]["out"], count=COPIES,
                               states=("cold", "served"), served=lambda i: copies[i]["q"].copy_(copies[i]["q_source"]), each=2 * copies[0]["q"].numel(),
                               note=dict(heads=heads, rows=rows, live=live, indexed=indexed, route=route))
            if not paired:
                continue
            c = copies[0]  # every row live
            first = lambda i: pair.kernels["few"](c["q"], c["swa"][:, : pair.swa_bytes], c["swa_idx"], c["swa_len"], c["idx"][:, : pair.idx_bytes], c["idx_idx"], c["idx_len"], c["table"], *scratch)
            trains = [ab.timed(first, 128, "warm", None) for _ in range(40)]
            print(f"{heads} heads, {rows} rows, all live: first kernel alone {ab.middle(trains):.2f} us [{min(trains):.2f}, {max(trains):.2f}], median {statistics.median(trains):.2f}", flush=True)


main()
