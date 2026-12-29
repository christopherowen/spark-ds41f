"""What do the padding rows of a decode step cost in the routed experts' two kernels?   dead_rows.py SPARKS [ROWS:LIVE...]

A step launches 6 rows a request; the routes of a row that is not live are -1, and the tiles of the layout that hold no route are at its end. The plan launches blocks for all of them.
`base` are the kernels of de15338cd45 (BASE_COMMIT, from /base). Three arms launch them for the tiles with routes only, which needs the number of tiles on the host, so they measure what can be gained:

    first     the first kernel (w1, w3 and the activation) without empty tiles
    second    the second kernel (w2 and the sum of a row's experts) without empty tiles
    both      both
    dispatch  a launch of the live rows alone, as if nothing were padded; with one or two rows the plan then takes the kernels it has for them

The others are this branch's kernels, whose blocks take the used tiles in turn:

    turns     both, with as many blocks as they are declared with
    turns:A:B the first with A blocks and the second with B (TURNS="48:96 96:96 ...")

Each launch of a train has experts of its own, as each layer has, so their weights come from memory. Same bytes from every arm; where `dispatch` runs, only the live rows are compared, because it writes no others.
"""
import faulthandler
import os
import sys

import torch

import ab
from ab import compare
from base import fit, load, sources
from expert_tiers import DEVICE, EXPERTS, HIDDEN, TOPK, weights_of
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import MXFP8Rows, cast_mxfp8
from vllm.config import VllmConfig, set_current_vllm_config

CASES = [(6, 1), (6, 2), (6, 3), (6, 6), (12, 1), (12, 2), (12, 6), (24, 1), (24, 2), (24, 6), (48, 1), (48, 2), (48, 6)]
SETS, HEIGHT = 8, 16


def main():
    sparks = int(sys.argv[1])
    cases = [tuple(map(int, c.split(":"))) for c in sys.argv[2:]] or CASES
    inter, slotted = {1: 2304, 2: 1152, 3: 768, 4: 576}[sparks], sparks <= 2
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    slots = {"expert_to_slot": torch.arange(EXPERTS, dtype=torch.int32, device=DEVICE)} if slotted else {}
    now = {}  # the set being launched: its tiles, and those with routes

    old = load("moe")

    def make(module=old):
        plan = module.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True, slot_map=slotted, world_size=sparks)
        plan.declare_kernels()
        return plan

    def without_empty(kernel, tiled):  # tiled(number of arguments): the arguments with one part a tile, by place; others can have as many rows as there are tiles
        def launch(*args):
            tiles, used, args = now["tiles"], now["used"], list(args)
            for at in tiled(len(args)):
                assert args[at].shape[0] in (tiles, tiles * HEIGHT), (at, args[at].shape, tiles)
                args[at] = args[at][: used * (args[at].shape[0] // tiles)]
            return kernel(*args)
        return launch

    # w13(x, words, b, scales, ptr, data, base, order, tile_expert, weights, h, h_scales); w2(h, h_words, ..., order, tile_expert, route_pos, scratch, done, shared, out, has_shared)
    tiled = {"decode_w13_1bit": lambda n: range(7, 12), "decode_w2_1bit": lambda n: (0, 1, n - 8, n - 7)}

    ab.BLOCKS, ab.PAIRS, ab.HOST_US = 5, 2, 200
    with set_current_vllm_config(VllmConfig()):
        plans = {name: make() for name in ("base", "first", "second", "both")}
        plans["turns"] = make(moe)
        for blocks in os.environ.get("TURNS", "").split():
            plan = plans["turns:" + blocks] = make(moe)
            for kernel, count in zip(("decode_w13_1bit", "decode_w2_1bit"), blocks.split(":")):
                function, args, kwargs = plan.kernels()[kernel]
                setattr(plan, kernel, function(*args, **{**kwargs, "blocks": int(count)}))
        for kernel in ("decode_w13_1bit", "decode_w2_1bit"):  # two arms with one source would time a kernel against itself
            pair = {name: getattr(plans[name], kernel) for name in ("base", "turns")}
            print(kernel, sources(pair), fit(pair), flush=True)
        for name, blocked in (("first", ("decode_w13_1bit",)), ("second", ("decode_w2_1bit",)), ("both", ("decode_w13_1bit", "decode_w2_1bit"))):
            for kernel in blocked:
                setattr(plans[name], kernel, without_empty(getattr(plans[name], kernel), tiled[kernel]))
        weights = plans["base"].prepare_weights(*weights_of(inter, gen))
        torch.cuda.empty_cache()
        for rows, live in cases:
            sets = []
            for _ in range(SETS):
                tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=DEVICE) * 0.5).bfloat16())
                ids = torch.rand((rows, EXPERTS), generator=gen, device=DEVICE).topk(TOPK, dim=1).indices.int().contiguous()
                alive = torch.arange(rows, device=DEVICE) % 6 < live
                ids[~alive] = -1
                weight = (torch.rand((rows, TOPK), generator=gen, device=DEVICE) + 0.1).contiguous()
                weight[~alive] = 0
                counts = torch.bincount(ids[alive].flatten().long(), minlength=EXPERTS)
                sets.append(dict(tokens=tokens, ids=ids, weight=weight, shared=torch.randn((rows, HIDDEN), generator=gen, device=DEVICE).bfloat16(),
                                 out=torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=DEVICE), used=int(((counts + HEIGHT - 1) // HEIGHT).sum())))
            tiles = plans["base"].decode_dispatch[torch.int32].tiles(rows)

            def run(plan):
                def launch(i):
                    s = sets[i]
                    now.update(tiles=tiles, used=s["used"])
                    plan.run(s["tokens"], s["ids"], s["weight"], weights, s["out"], shared=s["shared"], **slots)
                return launch

            arms = {name: run(plan) for name, plan in plans.items()}
            if rows == 6 and live < 6:  # the live rows are the first ones: the same work as a launch without padding

                def short(i):
                    s = sets[i]
                    plans["base"].run(MXFP8Rows(*(part[:live] for part in s["tokens"])), s["ids"][:live], s["weight"][:live], weights, s["out"][:live],
                                      shared=s["shared"][:live], **slots)

                arms["dispatch"] = short
            compare(arms, "base", lambda i: [sets[i]["out"]], count=SETS, states=("cold",), same=(lambda got: [got[0][:live]]) if "dispatch" in arms else None,
                    note=dict(sparks=sparks, rows=rows, live=live, tiles=tiles, used=round(sum(s["used"] for s in sets) / SETS, 1)))


faulthandler.dump_traceback_later(60, repeat=True)  # a step that hangs names its line
main()
