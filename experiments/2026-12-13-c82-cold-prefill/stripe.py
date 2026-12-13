"""TP4 MoE down + ordered combine with less live intermediate storage.

The stripe boundary is on output columns, outside every dot product.
Use the normal dispatch, masked routes, full weight tensor and scale codes.
Generate the two specializations from the pinned image in a temporary module.
"""
import ast
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time


TAILS = sys.argv[1:] == ["tails"]
WHOLE = sys.argv[1:] in (["whole"], ["eager"])
REPLAY = sys.argv[1:] != ["eager"]
DENSITY = WHOLE or TAILS or sys.argv[1:] == ["density"]
WIDTHS = (5120, 2560, 1024, 512, 256, 128)


def specialize(source, width, factor=1):
    assert width in WIDTHS and 5120 % width == 0 and width % 128 == 0

    def change(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"Expected {count} sites of {old!r} in the pinned MoE kernel")
        source = source.replace(old, new)

    # Offset only the weight reads. Store a contiguous stripe to Y.
    change("        Weights=None,\n    ):\n        with T.Kernel(T.ceildiv(N, block_N), tiles, threads=threads) as (bx, t):",
           f"        Weights=None,\n        first=0,\n    ):\n        with T.Kernel({width} // block_N, tiles, threads=threads) as (col, t):")
    change("                T.use_swizzle(panel_size=swizzle_panel)\n            if gather:",
           "                T.use_swizzle(panel_size=swizzle_panel)\n            bx = col + first // block_N\n            if gather:")
    change("C[t * block_M + i, bx * block_N + j] = C_local[i, j]",
           "C[t * block_M + i, col * block_N + j] = C_local[i, j]")
    change("""            C: T.Tensor((tiles * block_M, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow)""",
           f"""            C: T.Tensor((tiles * block_M, {width}), out_dtype),
            first_col: T.int32,
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow, None, None, first_col)""")
    # Keep full row strides for the shared expert and final output.
    change("Y: T.Tensor([layout_rows, hidden], T.bfloat16),",
           f"Y: T.Tensor([layout_rows, {width}], T.bfloat16),")
    change("""        Out: T.Tensor([rows, hidden], out_dtype),
    ):
        with T.Kernel(hidden // block_D, rows, threads=threads) as (bd, row):""",
           f"""        Out: T.Tensor([rows, hidden], out_dtype),
        first_col: T.int32,
    ):
        with T.Kernel({width} // block_D, rows, threads=threads) as (bd, row):""")
    change("Shared[row, bd * block_D + d]", "Shared[row, first_col + bd * block_D + d]")
    change("Out[row, bd * block_D + d]", "Out[row, first_col + bd * block_D + d]", 2)
    if factor != 1:
        # Keep the original dispatch and gate/up tiles. Each down-projection
        # CTA consumes one contiguous subrange, and returns if it is empty.
        assert factor in (2, 4)
        change("a_rows = tokens if gather else tiles * block_M",
               f"a_rows = tokens if gather else tiles * {factor} * block_M")
        change(f"T.Kernel({width} // block_N, tiles, threads=threads)",
               f"T.Kernel({width} // block_N, tiles * {factor}, threads=threads)")
        change("""            expert = TileExpert[t]
            if expert < 0:
                T.thread_return()
            if not gather:""",
               f"""            expert = TileExpert[t // {factor}]
            if expert < 0:
                T.thread_return()
            if Order[t * block_M] < 0:
                T.thread_return()
            if not gather:""")
        change(f"""            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * block_M, {width}), out_dtype),
            first_col: T.int32,""",
               f"""            Order: T.Tensor((tiles * {factor} * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * {factor} * block_M, {width}), out_dtype),
            first_col: T.int32,""")
    ast.parse(source)
    return source


def kernels(folder, plan, moe):
    _, args, kwargs = plan.kernels()["prefill_down"]
    results = {}
    choices = [(w, w, 1, None) for w in ((128,) if DENSITY else WIDTHS)]
    if WHOLE:
        choices = [(128, 128, 1, "evict_first"), (256, 256, 1, "evict_first")]
    if TAILS:
        choices += [(129, 128, 1, "evict_first"), (130, 128, 1, "evict_last"),
                    (32, 128, 2, None), (33, 128, 2, "evict_first"),
                    (16, 128, 4, None)]
    for label, width, factor, policy in choices:
        path = folder / f"stripe_{label}.py"
        path.write_text(specialize(Path(moe.__file__).read_text(), width, factor))
        spec = importlib.util.spec_from_file_location(moe.__package__ + "." + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        params = list(args)
        assert params[4] == 64
        params[4] //= factor
        down = mod._grouped_fp8_fp4_gemm(*params, **{**kwargs, "eviction_policy": policy})
        block = min(1024, width & -width)
        combine = mod.moe_combine_v41(5120, 6, shared=True, block_D=block)
        results[label] = down, combine, width
        print("compiled", label)
    return results


def case(n, active, skew, mask, plan, ws, variants):
    from tiles import E, TOP, H, cast_mxfp8, moe, torch

    # Fill the same expert and slot geometry as the concentrated routing sweep.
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
    specs = plan.workspace_specs(n, torch.int32)
    storage = torch.empty(moe.workspace_bytes(specs), dtype=torch.uint8, device="cuda")
    dispatch, layout, y = plan.run_routed(q, ids, rw, ws, workspace=storage)
    hq, sf, _ = moe.carve(storage, specs)[-3:]
    original = torch.empty_like(shared)
    dispatch.combine(y, layout, original, shared=shared)
    assert torch.isfinite(original).all().item()
    args = (hq, sf.view(torch.uint32), *moe._present(ws[1]), layout["order"], layout["tile_expert"])
    pos = layout["route_pos"]
    weights = layout["layout_weights"][:n * TOP].view(n, TOP)
    views = {k: y.view(-1)[:y.size(0) * w].view(-1, w) for k, (_, _, w) in variants.items()}
    labels = [0, *variants]
    outputs = {k: torch.full_like(x, torch.nan) for k in labels}

    # Rebuild the layout and the activation on every timed iteration of
    # the complete chain. The buffers have the exact same addresses.
    pre = moe.carve(storage, specs)[:-3]
    front = (q.values, q.scales.view(torch.uint32), *moe._present(ws[0]),
             layout["order"], layout["tile_expert"], layout["layout_weights"], hq, sf)

    def launch(k):
        if WHOLE:
            dispatch.dispatch(ids, rw, pre)
            plan.prefill_gate_up(*front)
        if k == 0:
            plan.prefill_down(*args, y)
            dispatch.combine(y, layout, outputs[k], shared=shared)
            return
        down, combine, width = variants[k]
        buf = views[k]
        for offset in range(0, H, width):
            down(*args, buf, offset)
            combine(buf, pos, weights, shared, outputs[k], offset)

    def verify():
        for k in labels:
            diff = (outputs[k].view(torch.int16) != original.view(torch.int16)).sum().item()
            if diff:
                raise ValueError(f"{n=} {k=} {active=} {skew=} {mask=} {diff=}")

    for k in labels:
        launch(k)
    verify()
    graphs = {}
    if DENSITY and REPLAY:
        torch.cuda.synchronize()
        for k in labels:
            graphs[k] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[k]):
                launch(k)
        for out in outputs.values():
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
            if DENSITY and REPLAY:
                graphs[k].replay()
            else:
                launch(k)
            b.record()
            events.append((k, a, b))
    torch.cuda.synchronize()
    verify()
    us = {k: [round(a.elapsed_time(b) * 1000, 2) for tag, a, b in events if tag == k]
          for k in labels}
    med = {k: round(statistics.median(v), 1) for k, v in us.items()}
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, exact=True,
                                   layout_rows=y.size(0), peak=torch.cuda.max_memory_allocated(),
                                   us=us, med=med)))
    print("median", n, active, skew, mask, med)


def run():
    from tiles import H, I, moe, plan, torch, weights

    start = time.monotonic()
    torch.manual_seed(1017)
    p = plan()
    p.height = 64
    ws = p.prepare_weights(*weights(2 * I, H), *weights(H, I))
    with tempfile.TemporaryDirectory() as folder:
        variants = kernels(Path(folder), p, moe)
        if WHOLE:
            for n, active in ((1536, 96), (1536, 384), (2000, 96), (2000, 192),
                              (2000, 384), (2560, 96), (2560, 384), (3072, 96),
                              (3072, 384), (3987, 96), (3987, 384), (16192, 72)):
                for skew in (False, True):
                    case(n, active, skew, False, p, ws, variants)
            case(1999, 96, True, True, p, ws, variants)
            print("SUCCESS", time.monotonic() - start)
            return
        if TAILS:
            for n, active in ((1536, 96), (2000, 96), (2000, 192), (2000, 320),
                              (2000, 384), (2560, 96), (2560, 384), (3072, 96),
                              (3072, 384), (3987, 96), (16192, 72)):
                for skew in (False, True):
                    case(n, active, skew, False, p, ws, variants)
            case(1999, 96, True, True, p, ws, variants)
            print("SUCCESS", time.monotonic() - start)
            return
        if DENSITY:
            for n, active in (
                (1536, 96), (2000, 72), (2000, 96), (2000, 128), (2000, 160),
                (2000, 192), (2000, 256), (2000, 320), (2000, 384), (2560, 96),
                (2560, 384), (3072, 96), (3584, 96), (3987, 96), (4096, 384),
                (5120, 96), (8192, 72), (16192, 72),
            ):
                for skew in (False, True):
                    case(n, active, skew, False, p, ws, variants)
            case(1999, 96, True, True, p, ws, variants)
            print("SUCCESS", time.monotonic() - start)
            return
        for n, active in ((2000, 96), (2560, 96), (16192, 72), (15607, 72), (2000, 384)):
            for skew in (False, True):
                case(n, active, skew, False, p, ws, variants)
        case(1999, 96, True, True, p, ws, variants)
    print("SUCCESS", time.monotonic() - start)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        src = (Path(__file__).resolve().parents[2] /
               "packages/spark_ds41/spark_ds41/tilelang/moe.py").read_text()
        for width in WIDTHS:
            specialize(src, width)
        for factor in (2, 4):
            specialize(src, 128, factor)
        print("All stripe widths generated and parsed.")
    else:
        run()
