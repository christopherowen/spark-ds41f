"""Remove per-expert BF16 output padding without modifying MMA or slot order."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


def special(source, packed):
    def edit(start, end, pairs):
        nonlocal source
        a = source.index(start)
        b = source.index(end, a)
        region = source[a:b]
        for old, new in pairs:
            assert region.count(old) == 1, (old, region.count(old))
            region = region.replace(old, new)
        source = source[:a] + region + source[b:]

    # Only the full 128-row prefill path uses the narrow result allocation.
    edit("    def workspace_specs(self, rows, idx_dtype", "    def run(", [
        ("        specs = [", """        assert fused and dispatch.block_M == 128 and 8192 <= rows <= 16384
        specs = ["""),
        ("((layout_rows, bf16_cols),", "((rows * self.topk, bf16_cols),"),
    ])
    edit("    elif tail and coded_scales and narrow_codes:", "    elif tail and coded_scales:", [
        ("        @T.prim_func", '        output_rows = T.dynamic("output_rows")\n\n        @T.prim_func'),
        ("C: T.Tensor((tiles * block_M, N), out_dtype)", "C: T.Tensor((output_rows, N), out_dtype)"),
    ])
    store = "C[t * block_M + i, col * block_N + j] = C_local[i, j]"
    if not packed:
        # Source route order. A valid route has exactly one producer per column.
        edit("    assert part == \"scatter\"", "def moe_combine_v41(", [
            ("RoutePos[r // topk, r % topk] = pos", "RoutePos[r // topk, r % topk] = r"),
        ])
        edit("def _grouped_fp8_fp4_gemm(", "def grouped_fp8_fp4_gemm(", [
            (store, "C[Order[t * block_M + i], col * block_N + j] = C_local[i, j]"),
        ])
    else:
        # Scan the live count and padded tile count in the same integer. No
        # low-field carry with <= 98,304 routes. The tile descriptor carries
        # the accumulated number of padding rows in its otherwise unused bits.
        edit("    def layout(\n", "    return clear_warp_count", [
            ("        val = padded\n", """        inc = T.if_then_else(tx < num_experts, (padded // block_M) * 262144 + count, 0)
        val = inc
"""),
            ("        offset = warp_base + val - padded", """        prefix = warp_base + val - inc
        offset = (prefix >> 18) * block_M
        skipped = offset - (prefix & 262143)"""),
            ("T.shfl_sync(w_val, warps - 1) // block_M", "T.shfl_sync(w_val, warps - 1) >> 18"),
            ("TileExpert[offset // block_M + t] = slot", "TileExpert[offset // block_M + t] = slot + skipped * 512"),
        ])
        edit('    assert part == "scatter"', "def moe_combine_v41(", [
            ("        RoutePos: T.Tensor([rows, topk], T.int32),",
             "        RoutePos: T.Tensor([rows, topk], T.int32),\n        TileExpert: T.Tensor([tiles], T.int32),"),
            ("RoutePos[r // topk, r % topk] = pos", "RoutePos[r // topk, r % topk] = pos - (TileExpert[pos // block_M] >> 9)"),
        ])
        edit("            self.scatter(\n", "        return layout\n", [
            ('                layout["route_pos"],', '                layout["route_pos"],\n                layout["tile_expert"],'),
        ])
        edit("def _grouped_fp8_fp4_gemm(", "def grouped_fp8_fp4_gemm(", [
            ("            expert = TileExpert[t]\n            if expert < 0:\n                T.thread_return()",
             """            descriptor = TileExpert[t]
            if descriptor < 0:
                T.thread_return()
            expert = descriptor & 511"""),
            (store, "C[t * block_M + i - (descriptor >> 9), col * block_N + j] = C_local[i, j]"),
        ])
    ast.parse(source)
    return source


def check():
    source = (Path(__file__).resolve().parents[2] /
              "packages/spark_ds41/spark_ds41/tilelang/moe.py").read_text()
    for packed in (True, False):
        special(source, packed)
    for n in range(8192, 16385):
        routes = n * 6
        cap = (routes + 127)//128 + 384
        assert cap * 262144 + routes < 2**31 and routes < 2**18
        assert 384*127*512+383 < 2**31
    for counts in ([0]*384, [1]*384, [256]*384, [16384]*6+[0]*378,
                   [0,1,2,63,64,126,127,128,129,255,256,257]*32):
        prefix = 0
        live = 0
        for e, count in enumerate(counts):
            first = (prefix >> 18) * 128
            skipped = first - (prefix & 262143)
            desc = e + skipped*512
            assert desc & 511 == e
            assert first - (desc >> 9) == live
            prefix += ((count+127)//128)*262144 + count
            live += count
        assert live <= 98304 and prefix & 262143 == live
    print("Both output maps, worst-case scan and descriptor ranges passed")


def variant(folder, moe, packed):
    name = "dense_expert" if packed else "dense_token"
    path = folder / (name + ".py")
    path.write_text(special(Path(moe.__file__).read_text(), packed))
    spec = importlib.util.spec_from_file_location(moe.__package__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make(mod):
    from tiles import E, TOP, H, I, torch
    class Long(mod.MoeExpertsV41Plan):
        height = 128

        def kernels(self):
            calls = super().kernels()
            for op in ("gate_up", "down"):
                fn, args, kw = calls["prefill_" + op]
                calls["prefill_" + op] = mod.prepare.call(fn, *args, **dict(kw, num_stages=2, threads=256))
            return calls
    return Long(E, TOP, H, I, swiglu_limit=10., prefill_block_M=128, idx_dtypes=(torch.int32,))


def offline():
    from tiles import moe, torch, E, TOP, H, I
    from tilelang import tvm
    import tilelang
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    with tempfile.TemporaryDirectory() as d:
        baseline = moe.MoeExpertsV41Plan(E, TOP, H, I, swiglu_limit=10., idx_dtypes=(torch.int32,))
        original = make(moe)
        for packed in (False, True):
            mod = variant(Path(d), moe, packed)
            p = make(mod)
            ks = p.kernels()
            ds = p.prefill_dispatch[torch.int32].kernels()
            for fn, args, kw in [ks["prefill_gate_up"], ks["prefill_down"], ds["layout"], ds["scatter"]]:
                with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
                    src = tilelang.lower(fn.get_tir(*args, **kw), target=target).kernel_source
                    print(packed, "lowered", len(src))
            for n in (8192, 13810, 15607, 16192, 16384):
                sizes = [moe.workspace_bytes(item.workspace_specs(n, torch.int32))
                         for item in (baseline, original, p)]
                assert sizes[1] > sizes[0] > sizes[2]
                print("scratch", n, sizes)


def measure(ps, w, n, active, skew, mask, captured):
    from tiles import E, moe, torch
    from mixed import inputs, time_calls
    ids, rw, shared, *temp, expected, args, front, q = inputs(
        n, active, skew, mask, ps["tall"], w)
    del temp, args, front
    output = {k: torch.empty_like(expected) for k in ps}
    sizes = {k: moe.workspace_bytes(p.workspace_specs(n, torch.int32)) for k, p in ps.items()}
    storage = torch.empty(max(sizes.values())+4096, device="cuda", dtype=torch.uint8)
    counts = torch.bincount(ids[ids >= 0].long(), minlength=E)
    routes = int(counts.sum())
    measured = {}

    def launch(k):
        ps[k].run(q, ids, rw, w, output[k], workspace=storage[:sizes[k]], shared=shared)

    def verify(k):
        diff = int((output[k].view(torch.int16) != expected.view(torch.int16)).sum())
        assert not diff, (k, n, active, skew, mask, diff)

    # Independently allocate exactly the requested workspace at least once.
    # Measure live PyTorch allocation above the same inputs and output buffers.
    for k, p in ps.items():
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        p.run(q, ids, rw, w, output[k], shared=shared)
        torch.cuda.synchronize()
        measured[k] = torch.cuda.max_memory_allocated() - before
        verify(k)
        storage.fill_(255)
        output[k].fill_(float("nan"))
        launch(k)
        verify(k)
        assert bool((storage[sizes[k]:] == 255).all())
        dispatch, layout, y = p.run_routed(q, ids, rw, w, workspace=storage[:sizes[k]])
        pos = layout["route_pos"]
        assert bool(((pos >= 0) == (ids >= 0)).all())
        live = pos[pos >= 0].long()
        assert live.numel() == routes and int(live.max()) < y.shape[0]
        if k in ("packed", "direct"):
            assert y.shape == (n*6, 5120)
            if k == "packed":
                assert torch.equal(live.sort().values, torch.arange(routes, device="cuda"))
            else:
                assert torch.equal(live, torch.where(ids.flatten() >= 0)[0])
        for a,b in ((0, n//3), (n//3, n//3+1), (n//3+1,n)):
            dispatch.combine(y, layout, output[k][a:b], shared=shared, start=a, stop=b)
        verify(k)
        del layout, y, dispatch
    us, med = time_calls(launch, list(ps), verify, captured)
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, graph=captured,
          exact=True, scratch=sizes, measured=measured, routes=routes, us=us, med=med)))
    print("median", n, active, skew, med)


def main():
    from tiles import moe, torch, H, I, weights
    from tall import plan
    torch.manual_seed(1017)
    captured = sys.argv[1:] == ["graph"]
    with tempfile.TemporaryDirectory() as d:
        ps = {"base": plan(64, 3, 128), "tall": make(moe),
              "direct": make(variant(Path(d), moe, False)),
              "packed": make(variant(Path(d), moe, True))}
        for name, p in ps.items():
            if name != "base":
                p.declare_kernels()
            print("compiled", name)
        w = ps["base"].prepare_weights(*weights(2*I, H), *weights(H, I))
        for n in (8192, 13810, 15607, 16192, 16384):
            for active in (72, 384):
                for skew in (False, True):
                    measure(ps, w, n, active, skew, False, captured)
        for n in (8193, 16191):
            measure(ps, w, n, 96, True, True, captured)
        print("SUCCESS")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["lower"]:
        offline()
    else:
        assert sys.argv[1:] in ([], ["graph"])
        main()
