"""Two-dimensional TP4 down projection with a single full-size gate and dispatch."""
import ast
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile

import stripe


def specialized(src, width):
    """Add an indirection over 64-row tiles. Their external layout stays fixed."""
    s = stripe.specialize(src, width)

    def change(a, b):
        nonlocal s
        assert s.count(a) == 1, a
        s = s.replace(a, b)

    change('    a_rows = tokens if gather else tiles * block_M',
           '    listed = T.dynamic("listed")\n    a_rows = tokens if gather else tiles * block_M')
    change(f"""        first=0,
    ):
        with T.Kernel({width} // block_N, tiles, threads=threads) as (col, t):""",
           f"""        first=0,
        Active=None,
    ):
        with T.Kernel({width} // block_N, listed, threads=threads) as (col, item):""")
    change("            bx = col + first // block_N",
           """            t = Active[item]
            if t < 0:
                T.thread_return()
            bx = col + first // block_N""")
    change("""            first_col: T.int32,
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow, None, None, first_col)""",
           """            first_col: T.int32,
            Active: T.Tensor((listed,), T.int32),
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow, None, None, first_col, Active)""")
    ast.parse(s)
    return s


def listing(layout, n, panel, torch):
    """One GPU-only list for each destination range, including boundary tiles.

    Each expert's routes are consecutive and sorted by original token. At
    most two incomplete tiles per expert intersect a range, the rest use
    64 routes each. Keep all offsets absolute for the original combine.
    """
    tile = layout["tile_expert"]
    order = layout["order"].view(-1, 64)
    device = order.device
    valid = tile >= 0
    low = order[:, 0]
    high = order.amax(dim=1)
    first = torch.arange(0, n, panel, dtype=torch.int32, device=device)[:, None] * 6
    use = (low < first + panel * 6) & (high >= first) & valid
    ranks = torch.arange(len(tile), device=device, dtype=torch.int32)
    entries = torch.where(use, ranks, len(tile)).sort(dim=1).values
    capacity = (panel * 6 + 63) // 64 + 2 * len(layout["expert_count"])
    entries = entries[:, :capacity].contiguous()
    return torch.where(entries < len(tile), entries, -1)


def compile_variants(folder, p, moe):
    _, args, kwargs = p.kernels()["prefill_down"]
    results = {}
    for w in (128, 256, 512):
        path = folder / f"window_{w}.py"
        path.write_text(specialized(Path(moe.__file__).read_text(), w))
        spec = importlib.util.spec_from_file_location(moe.__package__ + "." + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        down = mod._grouped_fp8_fp4_gemm(*args, **{**kwargs, "eviction_policy": "evict_first"})
        combine = mod.moe_combine_v41(5120, 6, shared=True, block_D=w)
        results[w] = (down, combine)
        print("compiled", w)
    return results


def case(n, active, skew, mask, p, ws, variants, replay):
    from tiles import E, TOP, H, cast_mxfp8, moe, torch
    raw = torch.rand((n, E), device="cuda").clamp_min_(1e-8).log_().neg_().log_().neg_()
    if skew:
        raw -= torch.arange(1, E + 1, device="cuda").float().log_() * 0.65
    raw[:, active:] = -torch.inf
    scores, ids = raw.topk(TOP)
    ids = ((ids * 137 + 11) % E).int().contiguous()
    if mask:
        ids[::7] = -1
        ids[2::13, 3:] = -1
    rw = torch.softmax(scores, -1)
    x = (torch.randn((n, H), device="cuda") * 0.25).bfloat16()
    shared = torch.randn_like(x)
    q = cast_mxfp8(x)
    specs = p.workspace_specs(n, torch.int32)
    storage = torch.empty(moe.workspace_bytes(specs), dtype=torch.uint8, device="cuda")
    dispatch, layout, y = p.run_routed(q, ids, rw, ws, workspace=storage)
    buffers = moe.carve(storage, specs)
    pre, (hq, sf, _) = buffers[:-3], buffers[-3:]
    original = torch.empty_like(shared)
    dispatch.combine(y, layout, original, shared=shared)
    assert torch.isfinite(original).all().item()
    args = (hq, sf.view(torch.uint32), *moe._present(ws[1]), layout["order"], layout["tile_expert"])
    front = (q.values, q.scales.view(torch.uint32), *moe._present(ws[0]),
             layout["order"], layout["tile_expert"], layout["layout_weights"], hq, sf)
    pos = layout["route_pos"]
    weights = layout["layout_weights"][:n * TOP].view(n, TOP)
    views = {w: y.view(-1)[:y.size(0) * w].view(-1, w) for w in variants}
    labels = [(0, 0), (2048, 128), (3072, 128), (4096, 128),
              (1536, 256), (2048, 256), (2048, 512)]
    outs = {k: torch.full_like(x, torch.nan) for k in labels}
    repeats = {}
    for panel in sorted({k[0] for k in labels[1:]}):
        entries = listing(layout, n, panel, torch)
        repeats[panel] = int((entries >= 0).sum().item())
        for j, idx in enumerate(entries):
            # Independently check every route read by combine, even at holes.
            live = pos[j * panel:(j + 1) * panel].flatten()
            live = live[live >= 0] // 64
            assert bool(torch.isin(live, idx).all())

    def launch(k):
        dispatch.dispatch(ids, rw, pre)
        p.prefill_gate_up(*front)
        if k == (0, 0):
            p.prefill_down(*args, y)
            dispatch.combine(y, layout, outs[k], shared=shared)
            return
        panel, w = k
        down, combine = variants[w]
        buf = views[w]
        for j, active_tiles in enumerate(listing(layout, n, panel, torch).unbind()):
            a, b = j * panel, min(n, (j+1) * panel)
            tail = (pos[a:b], weights[a:b], shared[a:b], outs[k][a:b])
            for offset in range(0, H, w):
                down(*args, buf, offset, active_tiles)
                combine(buf, *tail, offset)

    def verify():
        for k in labels:
            diff = (outs[k].view(torch.int16) != original.view(torch.int16)).sum().item()
            if diff:
                raise ValueError(f"{n=} {k=} {active=} {skew=} {mask=} {diff=}")

    graphs = {}
    for k in labels:
        y.fill_(torch.nan)
        launch(k)
    verify()
    if replay:
        torch.cuda.synchronize()
        for k in labels:
            graphs[k] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[k]):
                launch(k)
        for out in outs.values():
            out.fill_(torch.nan)
        for g in graphs.values():
            g.replay()
        verify()

    events = []
    for i in range(10):
        for k in labels if i % 2 == 0 else labels[::-1]:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            if replay:
                graphs[k].replay()
            else:
                launch(k)
            b.record()
            events.append((k, a, b))
    torch.cuda.synchronize()
    verify()
    us = {f"{k[0]}x{k[1]}": [round(a.elapsed_time(b) * 1000, 2)
                            for tag, a, b in events if tag == k] for k in labels}
    med = {k: round(statistics.median(v), 1) for k, v in us.items()}
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, exact=True,
                                   peak=torch.cuda.max_memory_allocated(), graph=replay,
                                   tiles=int(layout["num_tiles"].item()), work=repeats, us=us, med=med)))
    print("median", n, active, skew, mask, med)


def run():
    from tiles import H, I, moe, plan, torch, weights
    torch.manual_seed(1017)
    p = plan()
    p.height = 64
    ws = p.prepare_weights(*weights(2 * I, H), *weights(H, I))
    with tempfile.TemporaryDirectory() as folder:
        variants = compile_variants(Path(folder), p, moe)
        for n, active, mask in ((16192, 72, False), (15607, 72, False),
                                (16192, 384, False), (8908, 96, False),
                                (4097, 96, True), (2560, 96, False)):
            for skew in (False, True):
                case(n, active, skew, mask, p, ws, variants, sys.argv[1:] == ["graph"])
    print("SUCCESS")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        src = (Path(__file__).resolve().parents[2] /
               "packages/spark_ds41/spark_ds41/tilelang/moe.py").read_text()
        for w in (128, 256, 512):
            specialized(src, w)
        print("All 2D specializations parsed.")
    else:
        run()
