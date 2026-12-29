"""timing.py [STAGE...]: the index scorer's variants in the order that matters if time runs out; without names, all stages.

    eight    the scorer at eight requests of six rows
    one      layer 20's whole selection for one request's six rows: which route, block maxima or all positions (2026-12-29-index-six-rows)
    twenty   layer 20's whole selection at its real width, 1,048,576 positions, which also publishes candidates
    losses   the scorer where four blocks lost in the first timing, and at two requests
    layers   the whole selection of layers 2, 8 and 14, and the route over all positions
    copied   requests with more rows than six, as copied text has, where scoring all positions was slowest; and short prompt chunks, which use block maxima from 97 rows on
    build    only builds the kernels
    rest     one request, sixteen, copied text, and steps that mix them

Arms: `old` candidate-91; `five` and `four` blocks an SM with the three faults fixed; `six96` groups of six rows with 96 blocks each; `requests` groups of up
to six rows that begin with each request, 192 blocks in all, `requests4` of up to four; `all` positions; `scored` the scorer of `requests`, then the selection over all positions.
A step is a list of requests (launched rows, live rows); `inputs` and the method are the index scorer record's.
"""
import functools
import sys
import time

import torch

from ab import compare, copies
from base import fit, load, sources
from scorer import DEVICE, PAGE, inputs, live_only, name, selected_only
from spark_ds41.tilelang import indexer as new
from vllm.config import VllmConfig, set_current_vllm_config

K = 1024
VARIANTS = {"five": dict(row_group=4, min_blocks=5), "four": dict(row_group=4), "six96": dict(row_group=6, max_ctas=96),
            "requests": dict(row_group=6, request_blocks=192), "requests4": dict(row_group=4, request_blocks=192)}
TRIED = {"b192s4": dict(row_group=6, request_blocks=192, request_spread=4), "b192s16": dict(row_group=6, request_blocks=192, request_spread=16),
         "r4s4": dict(row_group=4, request_blocks=192, request_spread=4), "r4s1": dict(row_group=4, request_blocks=192, request_spread=1)}
gen, start = torch.Generator(device=DEVICE).manual_seed(29), time.time()


@functools.cache
def scorers(width):
    publishes, old = width > 524288, load("indexer")
    kernels = {"old": old.indexer_score_blockmax_v41(width, PAGE, publishes, row_group=4)}
    for k, v in VARIANTS.items():  # the first build of a kernel takes 20 to 80 s: say so, or it looks like a hang
        kernels[k] = new.indexer_score_blockmax_v41(width, PAGE, publishes, **v)
        print(f"{width} {k} built after {time.time() - start:.0f} s", flush=True)
    print(width, sources(kernels), fit(kernels) if {"build", "tune"} & set(sys.argv) else "", flush=True)  # `fit` compiles each kernel again
    return kernels


@functools.cache
def plans(width):
    publishes, kernels = width > 524288, scorers(width)
    made = {"old": load("indexer").IndexerV41Plan(width, PAGE, candidate_blocks=publishes)}  # with its own route
    for arm in ("four", "six96", "requests", "requests4", "all", "scored"):
        plan = made[arm] = new.IndexerV41Plan(width, PAGE, candidate_blocks=publishes)
        plan._should_use_blockmax = lambda rows, blocks=arm not in ("all", "scored"): blocks
        if arm in kernels:
            plan._bm_score_small = kernels[arm]
    maxima = torch.empty((128, width // 32), dtype=torch.bfloat16, device=DEVICE)
    made["scored"].score_decode_rg4 = None
    made["scored"].score_decode = lambda *args: kernels["requests"](*args, maxima[: args[0].shape[0]])
    return made


def score(step, contexts, states=("cold", "served", "warm"), width=524288):
    """`served`: what the kernels before the scorer write or read is in the cache again (queries, weights, page table, lengths), the keys are not."""
    kernels, size, total = scorers(width), new.page_bytes(PAGE), sum(rows for rows, _ in step)
    for context in contexts:
        args = inputs(step, context, width, gen)
        out = [torch.empty((total, n), dtype=torch.bfloat16, device=DEVICE) for n in (width, width // 32)]
        sets = copies((args[0].view(torch.int8), args[1].view(torch.uint32).reshape(total, -1), args[2], args[3].view(torch.int8)[:, :size],
                       args[3].view(torch.uint32)[:, : size // 4], *args[4:], *out), most=16, room=4 << 30)
        run = lambda kernel: lambda i: kernel(*sets[i])
        near = [0, 1, 2, 5, 6]
        served = lambda i: [sets[i][k].view(torch.int32).add_(0) for k in near]
        compare({k: run(v) for k, v in kernels.items()}, "old", lambda i: sets[i][-2:], count=len(sets), states=states, served=served,
                each=2 * total * context + sum(sets[0][k].numel() * sets[0][k].element_size() for k in near),
                note=dict(what="score", width=width, step=name(step), rows=total, context=context), same=live_only(args[5], width // 32))


def select(step, contexts, width):
    publishes, made, total = width > 524288, plans(width), sum(rows for rows, _ in step)
    scratch = {k: [torch.empty(s, dtype=t, device=DEVICE) for s, t in p.scratch_specs(total)] for k, p in made.items()}
    for context in contexts:
        args = inputs(step, context * (2 if publishes else 1), width, gen)
        out = [torch.empty((total, new.CANDIDATE_BLOCKS), dtype=torch.int32, device=DEVICE), torch.empty((total,), dtype=torch.int32, device=DEVICE)] \
            if publishes else [None, None]
        sets = copies([*args, *out, torch.empty((total, new.INDEX_TOPK), dtype=torch.int32, device=DEVICE)], most=16, room=4 << 30)
        run = lambda k: lambda i: made[k].run(*sets[i][:7], candidate_out=sets[i][-3], candidate_out_lengths=sets[i][-2], out=sets[i][-1], scratch=scratch[k])
        compare({k: run(k) for k in made}, "old", lambda i: [t for t in sets[i][-3:] if t is not None], count=len(sets), states=("cold",),
                note=dict(what="select", width=width, step=name(step), rows=total, context=context), same=selected_only(args[5]))


def whole(requests, live=6):
    return [(6, live)] * requests


def eight():
    score(whole(8), (4 * K, 32 * K, 128 * K, 256 * K, 16 * K, 64 * K, 1 * K))
    score(whole(8, 2), (4 * K, 32 * K, 128 * K, 256 * K))


def one():
    for live in (1, 3, 6):
        select(whole(1, live), (4 * K, 32 * K, 128 * K, 256 * K), 1048576)


def layer(width):
    for contexts in ((4 * K, 32 * K, 128 * K), (16 * K, 64 * K, 256 * K)):
        for requests in (8, 4, 2):
            for live in (6, 2):
                select(whole(requests, live), contexts, width)


def losses():
    score(whole(2, 2), (256 * K, 4 * K, 32 * K, 128 * K))
    score(whole(2), (4 * K, 32 * K, 128 * K, 256 * K))


def tune():
    """Blocks a launch and tiles a block, before one pair is chosen."""
    VARIANTS.clear()
    VARIANTS.update({"four": dict(row_group=4), "six96": dict(row_group=6, max_ctas=96)}, **TRIED)
    scorers.cache_clear()
    contexts = (128 * K, 64 * K, 256 * K, 32 * K, 4 * K)
    for step in ([(16, 16)], whole(1), whole(8), [(24, 24)] * 2, whole(2), whole(8, 2)):
        score(step, contexts, ("cold", "served"))


def rest():
    copied, contexts = [[(16, 16)] * 3, [(24, 24)] * 2, [(16, 16)], [(31, 31)]], (4 * K, 32 * K, 128 * K)
    for step in [whole(1), whole(1, 2), [(6, 6)] * 7 + [(16, 16)], [(6, 3)] * 3 + [(31, 31)], *copied, whole(16), whole(16, 2)]:
        select(step, contexts, 524288)
        select(step, contexts, 1048576)
        score(step, contexts, ("cold",))


def copied():
    for step in ([(12, 12)], [(12, 12)] * 2, [(16, 16)], [(16, 16)] * 2, [(24, 24)], [(24, 24)] * 2, [(31, 31)], [(6, 6)] * 3 + [(24, 24)], [(97, 97)], [(128, 128)]):
        for width in (524288, 1048576):
            select(step, (4 * K, 32 * K, 128 * K, 256 * K), width)
    for step in ([(97, 97)], [(128, 128)]):
        score(step, (4 * K, 32 * K, 128 * K, 256 * K), ("cold", "served"))


STAGES = {"eight": eight, "one": one, "twenty": lambda: layer(1048576), "losses": losses, "layers": lambda: layer(524288), "rest": rest, "copied": copied, "tune": tune, "build": lambda: None}


def main():
    with set_current_vllm_config(VllmConfig()):
        stages = sys.argv[1:] or ["eight", "one", "twenty", "losses", "layers", "rest"]
        if stages != ["tune"]:
            scorers(524288), plans(524288), plans(1048576)
            print(f"kernels ready after {time.time() - start:.0f} s", flush=True)
        for stage in stages:
            STAGES[stage]()
            print(f"{stage} done after {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
