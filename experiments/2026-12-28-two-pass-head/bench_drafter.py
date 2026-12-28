"""The drafter's approximate base scores: its own MXFP4 copy of the head against the target head's upper halves.

    bench_drafter.py OUT.json

Inputs are the captured inputs of the target's head (the drafter's own go through the same norm and head). Reported: time with a
cold L2 cache in turn, and how often the true best row, and the true best four, are among the 16 rows that are scored again."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

_argv, sys.argv = sys.argv, ["bench.py", "none"]
import torch
import bench
from spark_ds41.tilelang import pdl, vocab as V, vocab_halves as H
sys.argv = _argv


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.5)
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    steps = [s["x"].to("cuda").contiguous() for s in steps[::6]]
    layer = bench.load_layers()[1]
    n, k = layer.weight.shape[0], layer.packed_bf16_in_features
    call = lambda c: c[0](*c[1], **c[2])
    pad = (n + 63) // 64 * 64
    q = torch.empty((pad, k // 2), dtype=torch.uint8, device="cuda")
    sf = torch.empty((pad, k // V._DRAFTER_SF_BLOCK), dtype=torch.uint8, device="cuda")
    V.packed_bf16_to_mxfp4_kernel(n, pad, k, int(layer.packed_bf16_exponent_base))(
        layer.weight, V._nonempty_exc_entries(layer), layer.weight_row_offsets, q, sf)
    sf = sf.view(torch.uint32).view(pad // 64, 64, k // 128).permute(0, 2, 1).contiguous()
    own = {bm: V.drafter_mxfp4_lm_head_kernel(pad, k, block_M=bm, block_N=64, block_K=128, stages=4, threads=128) for bm in (16, 32)}
    shared = {tile: call(c) for tile, c in H.score_calls(n, k).items()}

    def mxfp4(x):
        xq = torch.empty((len(x), k), dtype=torch.float8_e4m3fn, device="cuda")
        xs = torch.empty((len(x), k // 128), dtype=torch.uint32, device="cuda")
        pdl.per_token_cast(x, "e4m3", V._DRAFTER_SF_BLOCK, round_sf=True, use_packed_ue8m0=True, out=(xq, xs))
        out = torch.empty((len(x), n), dtype=torch.bfloat16, device="cuda")
        own[16 if len(x) <= 16 else 32](xq, xs, q, sf, out)
        return out

    ways = {"own MXFP4": mxfp4, "upper halves": lambda x: H.approximate_scores(H.ensure(layer), shared, x)}
    times, hits, rows, off = {w: [] for w in ways}, defaultdict(int), 0, defaultdict(list)
    for i, x in enumerate(steps):
        exact = V.project_head(layer, x)
        best = exact.topk(4, 1).indices
        rows += len(x)
        for name, way in ways.items():
            got = way(x).float()
            top = got.topk(16, 1).indices
            found = (best[:, :, None] == top[:, None]).any(2)
            hits[name, "best"] += int(found[:, 0].sum()); hits[name, "best4"] += int(found.sum())
            off[name].append((got - exact).std().item())
        order = list(ways.items())[:: 1 if i % 2 else -1]
        for name, way in order:
            t = [bench.timed(lambda: way(x)) for _ in range(4)]
            times[name].append(statistics.median(t[1:]))
    out = {name: dict(us=round(statistics.fmean(times[name]), 1), best_in_16=round(hits[name, "best"] / rows, 5),
                      best4_in_16=round(hits[name, "best4"] / rows / 4, 5), score_error=round(statistics.fmean(off[name]), 4)) for name in ways}
    print(json.dumps(dict(rows=rows, **out), indent=1))
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
