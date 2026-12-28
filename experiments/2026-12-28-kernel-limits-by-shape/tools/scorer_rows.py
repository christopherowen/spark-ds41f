"""The index selection by rows, live rows and the text that is really there: the base commit's kernels against the changed ones.

A decode launch holds 6 rows a request, one token and five drafts; rows past the drafts that were kept have length 0. The plan is as wide as the configured
context (1,048,576 tokens: 524,288 positions), and the text is mostly much shorter. Compared are the selected positions, in order.

    scorer_rows.py plan [WIDTH]    whole selection (score, block maxima, top k): base, new, and new by either route
    scorer_rows.py plan WIDTH candidates   the same of layer 20, which also publishes the 2,048 best blocks of 8 for the layers after it
    scorer_rows.py score [WIDTH]   the block-maxima scorer alone: base, new, and new with other row groups, smallest chunks and blocks an SM
    scorer_rows.py dense [WIDTH]   the scorer of all positions alone, in groups of 3: base, new, and new without its tests for padding rows in the loop
"""
import sys

import torch

from ab import compare, copies
from base import fit, load, sources
from spark_ds41.tilelang import indexer as new
from vllm.config import VllmConfig, set_current_vllm_config

PAGE, LAYERS, PAD, DEVICE = 128, 3, 256, "cuda"
SHAPES = [(1, 6, 2), (1, 6, 6), (2, 6, 2), (2, 6, 6), (4, 6, 2), (4, 6, 6), (8, 6, 2), (8, 6, 6), (16, 6, 3), (16, 6, 6), (1, 16, 16), (1, 31, 31), (1, 128, 128), (1, 256, 256)]
CONTEXTS = (1024, 4096, 16384, 32768, 65536, 131072, 262144)


def inputs(context, requests, rows, live, width, gen):
    positions, total = context // 2, requests * rows
    pages = positions // PAGE
    size = new.page_bytes(PAGE)
    pool = torch.randint(0, 256, (pages * requests + 3, LAYERS, size + PAD), generator=gen, device=DEVICE, dtype=torch.uint8)[:, 1]
    pool[:, PAGE * 64: PAGE * 68] = torch.randint(124, 131, (len(pool), PAGE * 4), generator=gen, device=DEVICE, dtype=torch.uint8)
    order = torch.randperm(len(pool), generator=gen, device=DEVICE)[: pages * requests].to(torch.int32).view(requests, pages)
    table = torch.zeros((total, width // PAGE), dtype=torch.int32, device=DEVICE)
    table[:, :pages] = order.repeat_interleave(rows, 0)
    row = torch.arange(rows, device=DEVICE).repeat(requests)
    lengths = torch.where(row < live, positions - (live - 1 - row).clamp(min=0) // 2, 0)
    return (
        torch.randint(0, 256, (total, new.INDEX_HEADS, 64), generator=gen, device=DEVICE, dtype=torch.uint8),
        torch.randint(124, 131, (total, new.INDEX_HEADS, 4), generator=gen, device=DEVICE, dtype=torch.uint8),
        (torch.randn((total, new.INDEX_HEADS), generator=gen, device=DEVICE) / 64).bfloat16(),
        pool, table, lengths.to(torch.int32), torch.tensor([positions], dtype=torch.int32, device=DEVICE),
    )


def live_only(lengths, limit=None):
    """Rows of length 0 select nothing, and past a row's length nothing is written that anybody reads."""
    def same(tensors):
        out = []
        for t in tensors:
            columns = torch.arange(t.shape[1], device=DEVICE)[None]
            length = lengths[:, None] if t.shape[1] > new.INDEX_TOPK else lengths[:, None].clamp(max=t.shape[1])
            if t.shape[1] == limit:
                length = (lengths[:, None] + 31) // 32
            out.append(torch.where(columns < length, t, torch.zeros((), dtype=t.dtype, device=DEVICE)))
        return out
    return same


def selected_only(lengths):
    """Rows of length 0 select nothing; what stands in their lists nobody reads."""
    return lambda tensors: [torch.where(lengths.view(-1, *[1] * (t.dim() - 1)) > 0, t, torch.zeros((), dtype=t.dtype, device=DEVICE)) for t in tensors]


def variants(width, old):
    """The dense scorer with its source edited, one test for padding rows after the other taken out of the loop over tiles."""
    header, make = new._SCORE_LOAD_HEADER, lambda module: module.indexer_score_v41(width, PAGE, False, row_group=3)
    head, loop = header.split("__tl_score_rows_dense_fast(", 1)[0], header.split("__tl_score_rows_dense_fast(", 1)[1]
    row, pair, last = "                    if (exts[r] == 0) continue;\n", "                if ((exts[rp] | exts[rp + 1]) == 0) continue;\n", "                if (exts[r] == 0) continue;\n"
    assert loop.count(row) == loop.count(pair) == 1 and loop.replace(row, "").count(last) == 1
    kernels = {"base": make(old), "new": make(new)}
    try:
        for name, drop in (("pairs", (row,)), ("never", (row, pair, last))):
            text = loop
            for line in drop:
                text = text.replace(line, "", 1)
            new._SCORE_LOAD_HEADER = head + "__tl_score_rows_dense_fast(" + text
            kernels[name] = make(new)
    finally:
        new._SCORE_LOAD_HEADER = header
    return kernels


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    mode, width = sys.argv[1], int((sys.argv[2:] or ["524288"])[0])
    old = load("indexer")
    with set_current_vllm_config(VllmConfig()):
        base, plan = old.IndexerV41Plan(width, PAGE), new.IndexerV41Plan(width, PAGE)
        by_blocks, by_all = new.IndexerV41Plan(width, PAGE), new.IndexerV41Plan(width, PAGE)
        if sys.argv[3:] == ["candidates"]:
            base, plan, by_blocks, by_all = (module.IndexerV41Plan(width, PAGE, candidate_blocks=True) for module in (old, new, new, new))
        by_requests = new.IndexerV41Plan(width, PAGE, candidate_blocks=plan.candidate_blocks)
        by_blocks._should_use_blockmax = by_requests._should_use_blockmax = lambda rows: True
        by_all._should_use_blockmax, by_requests._bm_score_small = lambda rows: False, by_requests._bm_score
        make = lambda module, **options: module.indexer_score_blockmax_v41(width, PAGE, False, **options)
        if mode == "dense":
            dense = variants(width, old)
            print("dense", sources(dense), fit(dense), flush=True)
        for requests, rows, live in SHAPES:
            total = requests * rows
            group = 4 if total <= 128 else 6
            if mode == "score":
                kernels = {"base": make(old, row_group=group), "new": make(new, row_group=group), "chunk2": make(new, row_group=group, min_chunk_t=2),
                           "chunk4": make(new, row_group=group, min_chunk_t=4), "fit3": make(new, row_group=group, min_blocks=3),
                           "fit5": make(new, row_group=group, min_blocks=5),
                           "rows6" if group == 4 else "rows4": make(new, row_group=10 - group)}
                print(total, sources(kernels), flush=True)
            for context in CONTEXTS:
                args = inputs(context, requests, rows, live, width, gen)
                note = dict(width=width, rows=total, live=live * requests, context=context)
                if mode == "dense":
                    if total > 96:
                        continue
                    scores = torch.empty((total, width), dtype=torch.bfloat16, device=DEVICE)
                    size = new.page_bytes(PAGE)
                    sets = copies((args[0].view(torch.int8), args[1].view(torch.uint32).reshape(total, -1), args[2], args[3].view(torch.int8)[:, :size],
                                   args[3].view(torch.uint32)[:, : size // 4], *args[4:], scores), most=16, room=4 << 30)
                    run = lambda kernel: lambda i: kernel(*sets[i])
                    compare({k: run(v) for k, v in dense.items()}, "base", lambda i: sets[i][-1:], count=len(sets), note=note, same=live_only(args[5]))
                elif mode == "score":
                    scores = torch.empty((total, width), dtype=torch.bfloat16, device=DEVICE)
                    maxima = torch.empty((total, width // 32), dtype=torch.bfloat16, device=DEVICE)
                    size = new.page_bytes(PAGE)
                    plain = (args[0].view(torch.int8), args[1].view(torch.uint32).reshape(total, -1), args[2], args[3].view(torch.int8)[:, :size],
                             args[3].view(torch.uint32)[:, : size // 4], *args[4:], scores, maxima)
                    sets = copies(plain, most=16, room=4 << 30)
                    run = lambda kernel: lambda i: kernel(*sets[i])
                    compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: sets[i][-2:], count=len(sets), note=note,
                            same=live_only(args[5], width // 32))
                else:
                    picked = torch.empty((total, new.INDEX_TOPK), dtype=torch.int32, device=DEVICE)
                    plans = {"base": base, "new": plan, "blocks": by_blocks, "blocks6": by_requests, "all": by_all}
                    scratch = {k: [torch.empty(s, dtype=t, device=DEVICE) for s, t in p.scratch_specs(total)] for k, p in plans.items()}
                    published = [torch.empty((total, new.CANDIDATE_BLOCKS), dtype=torch.int32, device=DEVICE),
                                 torch.empty((total,), dtype=torch.int32, device=DEVICE)] if plan.candidate_blocks else [None, None]
                    sets = copies([*args, *published, picked], most=16, room=4 << 30)
                    run = lambda k: lambda i: plans[k].run(*sets[i][:7], candidate_out=sets[i][-3], candidate_out_lengths=sets[i][-2], out=sets[i][-1], scratch=scratch[k])
                    note["route"] = "blocks" if base._should_use_blockmax(total) else "all"
                    compare({k: run(k) for k in plans}, "base", lambda i: [t for t in sets[i][-3:] if t is not None], count=len(sets), note=note, same=selected_only(args[5]))


if __name__ == "__main__":
    main()
