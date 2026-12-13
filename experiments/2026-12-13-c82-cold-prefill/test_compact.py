"""Audit the integrated large-tile workspace bounds and both dispatch index types."""
from test_tall import plan, check
from tiles import moe, torch


def audit():
    assert "compact" in moe._COLD
    p = plan(16384)
    assert p._route_output
    for dtype in (torch.int32, torch.int64):
        for d in p._dispatches():
            if d.idx_dtype != dtype:
                continue
            assert d.route_output == (d.block_M == 128)
            calls = d.kernels()
            for k, c in calls.items():
                if isinstance(c, tuple):
                    assert c[2].get("route_output", False) == (d.route_output and k == "scatter")
        # Largest 64-row layout below the long-tile transition. Assign
        # one route per expert and the remaining routes to one expert.
        previous_rows = 64 * (383 + (8191 * 6 - 383 + 63) // 64)
        floor_end = (previous_rows + 5) // 6
        maximum = 0
        for n in range(1, 16385):
            d = p._dispatch_for(n, dtype)
            layout = d.tiles(n)*d.block_M
            specs = p.workspace_specs(n, dtype)
            assert specs[-3][0][0] == specs[-2][0][0] == layout
            y, dt = specs[-1]
            assert dt == torch.bfloat16 and y[1] == 5120
            assert y[0] == (max(n * 6, previous_rows) if n >= 8192 else layout)
            size = moe.workspace_bytes(specs)
            # A high-water allocation at any supported maximum M must
            # accommodate all smaller calls, even at the 8192 transition.
            assert size >= maximum, (n, size, maximum)
            maximum = size
            if n in (8191, 8192, floor_end - 1, floor_end, 16192, 16384):
                print(dtype, n, "bytes", size, "saved", (layout-y[0])*10240)
        assert maximum == 1_096_555_264
    for q in (plan(8191), plan(16384, 768), plan(16384, narrow_codes=False),
              plan(16384, slot_map=True, num_slots=96)):
        assert not q._route_output
    print("All calls through the 16384-token ceiling and both index dtypes passed")


def lower():
    from tilelang import tvm
    import tilelang
    p = plan(16384)
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    for key in ("tall_down", "prefill_down", "scatter32", "scatter64"):
        if key.startswith("scatter"):
            d = p.tall_dispatch[torch.int32 if key == "scatter32" else torch.int64]
            fn, args, kw = d.kernels()["scatter"]
        else:
            fn, args, kw = p.kernels()[key]
        with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
            code = tilelang.lower(fn.get_tir(*args, **kw), target=target).kernel_source
        print(key, len(code), "output_rows" in code)


if __name__ == "__main__":
    check()
    audit()
    lower()
