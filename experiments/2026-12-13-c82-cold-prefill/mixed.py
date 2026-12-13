"""Right-size the last 64/32-row tile per expert without regrouping any route."""
import ast
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile


def special(source, parent, height):
    """Keep the original dispatch stride. Only one kernel owns each tile."""
    assert parent in (32, 64) and height in (16, 32, 64) and height <= parent
    begin = source.index("def _grouped_fp8_fp4_gemm(")
    end = source.index("def grouped_fp8_fp4_gemm(", begin)
    kernel = source[begin:end]
    old = "as (bx, t):" if "as (bx, t):" in kernel else "as (col, t):"
    assert kernel.count(old) == 1
    kernel = kernel.replace(old, old.replace(", t)", ", tile)"))
    anchor = "            expert = TileExpert[t]\n            if expert < 0:\n                T.thread_return()\n"
    assert kernel.count(anchor) == 1
    branch = anchor.replace("TileExpert[t]", "TileExpert[tile]")
    # Order contains a contiguous live prefix per nonempty expert tile.
    if height < parent:
        branch += f"            if Order[tile * {parent} + {height}] >= 0:\n                T.thread_return()\n"
    if height > 16:
        branch += f"            if Order[tile * {parent} + {height//2}] < 0:\n                T.thread_return()\n"
    branch += f"            t = tile * {parent//height}\n"
    kernel = kernel.replace(anchor, branch)
    assert kernel.count("tiles * block_M") >= 10
    kernel = kernel.replace("tiles * block_M", f"tiles * {parent}")
    result = source[:begin] + kernel + source[end:]
    ast.parse(result)
    return result


def height_for(n, parent):
    return min(h for h in (16, 32, 64) if n <= h <= parent)


def check():
    src = (Path(__file__).resolve().parents[2] /
           "packages/spark_ds41/spark_ds41/tilelang/moe.py").read_text()
    for parent in (32, 64):
        heights = list(range(16, parent + 1, 16))
        heights = [h for h in heights if h != 48]
        for h in heights:
            special(src, parent, h)
        for live in range(1, parent + 1):
            order = [0] * live + [-1] * (parent - live)
            chosen = [h for h in heights if (h == parent or order[h] < 0)
                      and (h == 16 or order[h//2] >= 0)]
            assert chosen == [height_for(live, parent)], (parent, live, chosen)
    print("Both parent strides and all nonempty suffixes passed")


def compile_mixed(folder, p, moe, parent):
    source = Path(moe.__file__).read_text()
    prefix = "mid_" if parent == 32 else "prefill_"
    kernels = []
    for h in (16, 32, 64):
        if h > parent:
            continue
        path = folder / f"last_{parent}_{h}.py"
        path.write_text(special(source, parent, h))
        spec = importlib.util.spec_from_file_location(moe.__package__ + "." + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        bucket = []
        for name in ("gate_up", "down"):
            _, args, kw = p.kernels()[prefix + name]
            assert args[4] == parent
            params = list(args)
            params[4] = h
            bucket.append(mod._grouped_fp8_fp4_gemm(*params, **kw))
        kernels.append(bucket)
        print("compiled", parent, h)
    return kernels


def time_calls(launch, variants, verify, graph):
    from tiles import torch
    for k in variants:
        launch(k)
        verify(k)
    graphs = {}
    if graph:
        torch.cuda.synchronize()
        for k in variants:
            graphs[k] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[k]):
                launch(k)
            graphs[k].replay()
            verify(k)
    events = []
    for i in range(10):
        for k in variants[::1 if i % 2 == 0 else -1]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            if graph:
                graphs[k].replay()
            else:
                launch(k)
            b.record()
            events.append((k, a, b))
    torch.cuda.synchronize()
    for k in variants:
        verify(k)
    times = {k: [round(a.elapsed_time(b)*1000, 2) for tag, a, b in events if tag == k]
             for k in variants}
    return times, {k: round(statistics.median(v), 2) for k,v in times.items()}


def inputs(n, active, skew, mask, p, ws):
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
    x = (torch.randn((n,H), device="cuda") * 0.25).bfloat16()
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
    return ids, rw, shared, dispatch, layout, y, pre, original, args, front, q


def case(n, active, skew, mask, p, ws, kernels, graph):
    from tiles import torch
    ids, rw, shared, dispatch, layout, y, pre, original, args, front, q = inputs(
        n, active, skew, mask, p, ws)
    gate, _, down = p._kernels_for(n)
    labels = ["base", "gate", "down", "both"]
    outs = {k: torch.full_like(shared, torch.nan) for k in labels}
    counts = layout["expert_count"].long()
    parent = p.tile_height(n)
    assert int(counts.sum()) == int((ids >= 0).sum())
    order = layout["order"].view(-1, parent)
    sizes = ((order >= 0).sum(1))[layout["tile_expert"] >= 0].cpu().tolist()
    assert sum(sizes) == int(counts.sum()) and min(sizes) >= 1
    used = [height_for(live, parent) for live in sizes]
    hist = {h: used.count(h) for h in (16, 32, 64)}

    def launch(k):
        dispatch.dispatch(ids, rw, pre)
        if k in ("both", "gate"):
            for fn, _ in kernels:
                fn(*front)
        else:
            gate(*front)
        if k in ("both", "down"):
            for _, fn in kernels:
                fn(*args, y)
        else:
            down(*args, y)
        dispatch.combine(y, layout, outs[k], shared=shared)

    def verify(k):
        diff = int((outs[k].view(torch.int16) != original.view(torch.int16)).sum())
        if diff:
            raise ValueError(f"{n=} {k=} {parent=} {active=} {skew=} {mask=} {diff=}")

    for k in labels:
        # Eliminate a false pass from a previous kernel leaving its outputs intact.
        front[-2].view(torch.uint8).fill_(127)
        front[-1].view(torch.uint8).fill_(255)
        y.fill_(torch.nan)
        launch(k)
        verify(k)
    us, med = time_calls(launch, labels, verify, graph)
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, graph=graph,
        parent=parent, routes=sum(sizes), before=parent*len(sizes), after=sum(used), hist=hist,
        exact=True, peak=torch.cuda.max_memory_allocated(), us=us, med=med)))
    print("median", n, active, skew, med)


def run(graph):
    from tiles import H, I, moe, plan, torch, weights
    torch.manual_seed(1017)
    p = plan(True, 2)
    ws = p.prepare_weights(*weights(2*I, H), *weights(H, I))
    with tempfile.TemporaryDirectory() as folder:
        for parent, sizes in [(64, (1536, 2000, 2560, 3072, 3987, 16192)), (32, (1024, 1408))]:
            p.height = parent
            kernels = compile_mixed(Path(folder), p, moe, parent)
            for n in sizes:
                for active in (96 if n < 8192 else 72, 384):
                    for skew in (False, True):
                        case(n, active, skew, False, p, ws, kernels, graph)
            case(sizes[1]-1, 96, True, True, p, ws, kernels, graph)
    print("SUCCESS")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        run(sys.argv[1:] == ["graph"])
