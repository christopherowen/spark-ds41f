"""Settings of the two passes and of the full read, each timed inside the whole head on captured steps, in turn on the same step.

    sweep.py OUT.json [first|middle|second|full|both ...] [--rows LO-HI] [--steps N]

Every variant's pairs must have the bits of the served setting."""
import argparse, json, statistics, sys
from collections import defaultdict
from pathlib import Path

ask = argparse.ArgumentParser()
ask.add_argument("out"); ask.add_argument("what", nargs="*", default=["first", "second", "full"])
ask.add_argument("--rows", default="5-8"); ask.add_argument("--steps", type=int, default=24)
opt = ask.parse_args()
_argv, sys.argv = sys.argv, ["bench.py", opt.out]
import torch
import bench
from spark_ds41.tilelang import vocab as V, vocab_halves as H
sys.argv = _argv


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.5)
    lo, hi = map(int, opt.rows.split("-"))
    tile = V.row_tile(hi)
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    steps = [s for s in steps if s["kind"] == "greedy" and lo <= len(s["x"]) <= hi]
    steps = steps[:: max(1, len(steps) // opt.steps)][: opt.steps]
    for s in steps:
        s["x"] = s["x"].to("cuda").contiguous()
    layer = bench.load_layers()[1]
    n, k, base = layer.weight.shape[0], layer.packed_bf16_in_features, layer.packed_bf16_exponent_base
    served = layer.tilelang_vocab_greedy[tile]
    wide = tile >= 64
    first = [(sg, st, act, th) for sg, st, act, th in (
        (4, 3, 1, 128), (4, 2, 1, 128), (4, 4, 1, 128), (2, 4, 2, 128), (2, 3, 1, 128), (2, 5, 1, 128), (2, 6, 1, 128), (1, 4, None, 128), (1, 6, 1, 128), (1, 8, 1, 128),
        (5, 3, 1, 128), (8, 2, 1, 128), (8, 3, 1, 128), (4, 3, 1, 64), (2, 4, 1, 64), (4, 3, 1, 256), (2, 4, 1, 256), (8, 2, 1, 256))]
    second = [(bn, th, sg, grid) for bn, th, sg, grid in (
        (8, 32, 2, 384), (8, 32, 2, 768), (8, 32, 2, 192), (8, 32, 4, 384), (8, 32, 4, 192), (8, 32, 1, 768), (4, 32, 4, 384), (4, 32, 4, 768), (16, 64, 2, 192), (16, 64, 2, 384),
        (16, 32, 1, 384), (16, 32, 2, 192), (16, 64, 4, 192), (32, 128, 2, 96), (32, 128, 2, 192), (32, 128, 1, 192), (32, 64, 1, 192), (32, 64, 2, 96))]
    variants = [("served", None, None)]
    if "first" in opt.what:
        variants += [("first", c, lambda c=c: H.first_half_partials(n, k, block_M=tile, block_N=32, step_groups=c[0], num_stages=c[1], act_stages=c[2], threads=c[3])) for c in first]
    if "middle" in opt.what:
        variants += [("middle", c, lambda c=c: H.second_half_columns(n, H.DIRECTIONS, block_M=tile, block_N=c[0], threads=c[1], step_groups=c[2], grid_x=c[3])) for c in second if c[2] <= 4]
    if "second" in opt.what:
        variants += [("second", c, lambda c=c: H.second_half_columns(n, k, block_M=tile, block_N=c[0], threads=c[1], step_groups=c[2], grid_x=c[3])) for c in second]
    if "both" in opt.what:
        variants += [("both", c, lambda c=c: H.both_halves_partials(n, k, block_M=tile, block_N=32, step_groups=c[0], num_stages=c[1], act_stages=c[2], threads=c[3])) for c in (
            (2, 3, 1, 128), (2, 2, 1, 128), (2, 4, 1, 128), (2, 4, 2, 128), (1, 4, 1, 128), (1, 6, 1, 128), (2, 3, 1, 64), (2, 3, 1, 256), (1, 4, 1, 256))]
    if "full" in opt.what and tile == 16:
        bn, th, sg = V._refine_tile_config(n, k, tile, V.screen_tile_config(tile, k))
        variants += [("full", (g,), lambda g=g: V.refine_vocab_greedy_partials(n, k, base, block_M=tile, block_N=bn, threads=th, step_groups=sg, out_dtype=V.T.float32, grid_x=g)) for g in (20, 80, 160)]
    clock = bench.Clock()
    ready = {}
    for kind, setting, make in variants:
        try:
            kernel = make() if make else None
        except Exception as error:
            print(kind, setting, "does not build:", str(error).splitlines()[0][:150], flush=True)
            continue
        ready[kind, setting] = kernel
    second_served, both_served = layer._tilelang_vocab_halves_kernels[tile], layer._tilelang_vocab_halves_kernels["both", tile, False]
    middle_served = layer._tilelang_vocab_halves_kernels["middle", tile]

    def use(kind, setting):
        kernels, two, one = list(served), second_served, both_served
        H.in_one_pass = lambda rows, top_k: kind == "both"
        if kind == "first":
            kernels[1] = ready[kind, setting]
        elif kind == "second":
            two = ready[kind, setting]
        elif kind == "full":
            kernels[4] = ready[kind, setting]
        elif kind == "both":
            one = ready[kind, setting]
        layer._tilelang_vocab_halves_kernels["both", tile, False] = clock.wrap("both", one)
        layer._tilelang_vocab_halves_kernels["middle", tile] = clock.wrap("middle", ready[kind, setting] if kind == "middle" else middle_served)
        kernels[1], kernels[4], two = clock.wrap("first", kernels[1]), clock.wrap("full", kernels[4]), clock.wrap("second", two)
        layer.tilelang_vocab_greedy[tile] = tuple(kernels)
        layer._tilelang_vocab_halves_kernels[tile] = two

    whole, parts, wrong = defaultdict(list), defaultdict(list), defaultdict(int)
    for s in steps:
        use("served", None)
        want = bench.head(layer, s).clone()
        mine = defaultdict(list)
        for repeat in range(4):
            for name in list(ready)[:: 1 if repeat % 2 else -1]:
                use(*name)
                clock.on, clock.spans = True, []
                t = bench.timed(lambda: mine[name].append(bench.head(layer, s).clone()))
                clock.on = False
                got = mine[name].pop()
                wrong[name] += not torch.equal(got.contiguous().view(torch.int32), want.contiguous().view(torch.int32))
                if repeat:
                    part = next((b.elapsed_time(e) * 1e3 for p, b, e in clock.spans if p == name[0]), 0.0)
                    mine[name].append((t, part))
        for name, got in mine.items():
            whole[name].append(statistics.median(g[0] for g in got)); parts[name].append(statistics.median(g[1] for g in got))
    out = []
    for name in ready:
        out.append(dict(kernel=name[0], setting=name[1], head_us=round(statistics.fmean(whole[name]), 1), kernel_us=round(statistics.fmean(parts[name]), 1), wrong=wrong[name]))
    for row in sorted(out, key=lambda r: (r["kernel"], r["head_us"])):
        print(json.dumps(row), flush=True)
    json.dump(dict(rows=opt.rows, steps=len(steps), results=out), open(opt.out, "w"), indent=1)


if __name__ == "__main__":
    main()
