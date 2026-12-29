"""scorer.py: the index scorer with block maxima on decode steps, candidate-91's kernel (`old`) against this branch's.

    scorer.py score [quick]   the scorer alone, groups of four and of six rows: old, five and four blocks an SM
    scorer.py plan WIDTH      the whole selection of a layer: old, five, four, and all positions; WIDTH 1048576 is layer 20, which also publishes candidates

A step is a list of requests, each (launched rows, live rows). ab.py's method: alternating pairs in trains of about 500 us, the old kernel also against
itself (`control`), L2 emptied before each train (`cold`) or the same launch again and again (`warm`).
"""
import functools
import sys

import torch

from ab import compare, copies
from base import fit, load, sources
from spark_ds41.tilelang import indexer as new
from vllm.config import VllmConfig, set_current_vllm_config

PAGE, LAYERS, PAD, DEVICE = 128, 3, 256, "cuda"
CONTEXTS = (1024, 4096, 16384, 32768, 65536, 131072, 262144)
WHOLE = [[(6, live)] * n for n in (1, 2, 4, 8, 16) for live in (2, 6)]
COPIED = [[(16, 16)], [(31, 31)], [(24, 24)] * 2, [(16, 16)] * 3]
MIXED = [[(6, 3)] * 3 + [(31, 31)], [(6, 6)] * 7 + [(16, 16)]]
QUICK = [[(6, 6)] * 2, [(6, 2)] * 2, [(6, 6)] * 8]


def inputs(step, context, width, gen):
    """Requests with pages of their own; a request's live rows see one token more each, and its other rows have length 0."""
    positions, total = context // 2, sum(rows for rows, _ in step)
    pages, size = positions // PAGE, new.page_bytes(PAGE)
    pool = torch.randint(0, 256, (pages * len(step) + 3, LAYERS, size + PAD), generator=gen, device=DEVICE, dtype=torch.uint8)[:, 1]
    pool[:, PAGE * 64: PAGE * 68] = torch.randint(124, 131, (len(pool), PAGE * 4), generator=gen, device=DEVICE, dtype=torch.uint8)
    order = torch.randperm(len(pool), generator=gen, device=DEVICE)[: pages * len(step)].to(torch.int32).view(len(step), pages)
    table = torch.zeros((total, width // PAGE), dtype=torch.int32, device=DEVICE)
    table[:, :pages] = order.repeat_interleave(torch.tensor([rows for rows, _ in step], device=DEVICE), 0)
    lengths = [positions - max(live - 1 - row, 0) // 2 if row < live else 0 for rows, live in step for row in range(rows)]
    return (
        torch.randint(0, 256, (total, new.INDEX_HEADS, 64), generator=gen, device=DEVICE, dtype=torch.uint8),
        torch.randint(124, 131, (total, new.INDEX_HEADS, 4), generator=gen, device=DEVICE, dtype=torch.uint8),
        (torch.randn((total, new.INDEX_HEADS), generator=gen, device=DEVICE) / 64).bfloat16(),
        pool, table, torch.tensor(lengths, dtype=torch.int32, device=DEVICE), torch.tensor([positions], dtype=torch.int32, device=DEVICE),
    )


def live_only(lengths, blocks):
    """What is written past a row's length, and in rows of length 0, nobody reads."""
    def same(tensors):
        out = []
        for t in tensors:
            length = (lengths[:, None] + 31) // 32 if t.shape[1] == blocks else lengths[:, None]
            out.append(torch.where(torch.arange(t.shape[1], device=DEVICE)[None] < length, t, torch.zeros((), dtype=t.dtype, device=DEVICE)))
        return out
    return same


def selected_only(lengths):
    return lambda tensors: [torch.where(lengths.view(-1, *[1] * (t.dim() - 1)) > 0, t, torch.zeros((), dtype=t.dtype, device=DEVICE)) for t in tensors]


def name(step):
    return "+".join(f"{step.count(s)}x{s[0]}/{s[1]}" for s in dict.fromkeys(step))


def score(steps, contexts, old, gen, width=524288, more=()):
    size = new.page_bytes(PAGE)
    for group in (4, 6):
        make = functools.partial(lambda module, **options: module.indexer_score_blockmax_v41(width, PAGE, False, row_group=group, **options))
        kernels = {"old": make(old), "five": make(new, min_blocks=5), "four": make(new, min_blocks=4), **{k: make(new, **v) for k, v in more}}
        print(group, sources(kernels), fit(kernels), flush=True)
        for step in steps:
            total = sum(rows for rows, _ in step)
            for context in contexts:
                args = inputs(step, context, width, gen)
                scores = torch.empty((total, width), dtype=torch.bfloat16, device=DEVICE)
                maxima = torch.empty((total, width // 32), dtype=torch.bfloat16, device=DEVICE)
                sets = copies((args[0].view(torch.int8), args[1].view(torch.uint32).reshape(total, -1), args[2], args[3].view(torch.int8)[:, :size],
                               args[3].view(torch.uint32)[:, : size // 4], *args[4:], scores, maxima), most=16, room=4 << 30)
                run = lambda kernel: lambda i: kernel(*sets[i])
                compare({k: run(v) for k, v in kernels.items()}, "old", lambda i: sets[i][-2:], count=len(sets),
                        note=dict(group=group, step=name(step), rows=total, context=context), same=live_only(args[5], width // 32))


def plan(steps, contexts, old, gen, width):
    publishes = width > 524288
    make = lambda module: module.IndexerV41Plan(width, PAGE, candidate_blocks=publishes)
    plans = {"old": make(old), "five": make(new), "four": make(new), "all": make(new)}
    five = functools.partial(new.indexer_score_blockmax_v41, width, PAGE, publishes, min_blocks=5)
    plans["five"]._bm_score_small = five(row_group=4)
    for key, p in plans.items():
        p._should_use_blockmax = (lambda rows: False) if key == "all" else (lambda rows: True)
    for step in steps:
        total = sum(rows for rows, _ in step)
        for context in contexts:
            args = inputs(step, context * (2 if publishes else 1), width, gen)
            scratch = {k: [torch.empty(s, dtype=t, device=DEVICE) for s, t in p.scratch_specs(total)] for k, p in plans.items()}
            out = [torch.empty((total, new.CANDIDATE_BLOCKS), dtype=torch.int32, device=DEVICE), torch.empty((total,), dtype=torch.int32, device=DEVICE)] \
                if publishes else [None, None]
            sets = copies([*args, *out, torch.empty((total, new.INDEX_TOPK), dtype=torch.int32, device=DEVICE)], most=16, room=4 << 30)
            run = lambda k: lambda i: plans[k].run(*sets[i][:7], candidate_out=sets[i][-3], candidate_out_lengths=sets[i][-2], out=sets[i][-1], scratch=scratch[k])
            compare({k: run(k) for k in plans}, "old", lambda i: [t for t in sets[i][-3:] if t is not None], count=len(sets), states=("cold",),
                    note=dict(width=width, step=name(step), rows=total, context=context), same=selected_only(args[5]))


def main():
    gen, old, words = torch.Generator(device=DEVICE).manual_seed(29), load("indexer"), sys.argv[1:]
    quick = "quick" in words
    steps, contexts = (QUICK, (4096, 65536, 262144)) if quick else (WHOLE + COPIED + MIXED, CONTEXTS)
    with set_current_vllm_config(VllmConfig()):
        if words[0] == "score":
            score(steps, contexts, old, gen)
        else:
            plan(steps, contexts, old, gen, int(words[1]))


if __name__ == "__main__":
    main()
