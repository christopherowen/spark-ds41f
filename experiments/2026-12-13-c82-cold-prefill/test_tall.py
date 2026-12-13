"""CPU-only dispatch check using the experiment's package and pinned image."""
from tiles import E, H, I, TOP, moe, torch


def plan(cap, width=I, **kw):
    return moe.MoeExpertsV41Plan(E, TOP, H, width, swiglu_limit=10., max_rows=cap, **kw)


def check():
    for cap in (512, 1535, 1536, 2048, 2049, 3072, 3073, 3987, 8191, 8192, 16384, None):
        p = plan(cap)
        joint = "joint" in moe._COLD and (cap is None or cap >= 1536)
        assert p._joint == joint
        calls = p.kernels()
        limit = cap or 16384
        native = "native" in moe._COLD
        assert ("stripe_128" in calls) == (limit >= 1536 and not native)
        assert ("fold_128" in calls) == (limit >= 1536 and not native)
        wave = native and "wave" in moe._COLD
        assert ("submit_wave" in calls) == (limit >= 1536 and wave)
        assert ("submit_band" in calls) == (limit >= 1536 and native and (not wave or limit > 2048))
        if "submit_wave" in calls:
            assert calls["submit_wave"][2]["submit_columns"] == 512
            assert calls["submit_wave"][2]["stripe_width"] == 128
        assert "stripe_1280" not in calls
        if limit >= 1536:
            key = "submit_wave" if wave and limit <= 2048 else "submit_band"
            _, args, opts = calls[key if native else "stripe_128"]
            expect = 512 if wave and limit <= 2048 else 1280
            assert opts.get("submit_columns", 0) == (expect if native else 0)
            assert args[-1] == (128 if joint else 64)
            assert opts["num_stages"] == (2 if joint else 3)
            assert opts.get("threads", 128) == (256 if joint else 128)
            assert opts["eviction_policy"] == "evict_first"
        tall_enabled = limit >= 8192 or joint or (moe._STUDY and limit >= 1536)
        assert bool(p.tall_dispatch) == tall_enabled
        for op in ("gate_up", "down"):
            name = "tall_" + op
            if not tall_enabled:
                assert name not in calls
                continue
            fn, args, opts = calls[name]
            if joint:
                assert "prefill_" + op not in calls
                assert all(d.block_M != 64 for d in p._dispatches())
                assert fn == moe._grouped_fp8_fp4_gemm
                assert args[-1] == 128 and opts["num_stages"] == 2 and opts["threads"] == 256
                assert opts.get("fuse_swiglu", False) == (op == "gate_up")
                continue
            before, small, normal = calls["prefill_" + op]
            assert fn == before and small[-1] == 64 and args == (*small[:-1], 128)
            expected = dict(normal, num_stages=2, threads=256)
            if op == "down" and "compact" in moe._COLD and not joint:
                expected["route_output"] = True
            assert opts == expected
        for name in calls:
            setattr(p, name, name)
        for dtype in (torch.int32, torch.int64):
            size = moe.workspace_bytes(p.workspace_specs(limit, dtype))
            for n in (1, 512, 1023, 1024, 1535, 1536, 2000, 2560, 3072, 3073,
                      4096, 8191, 8192, 8193, 13810, 16192, 16384):
                if n > limit:
                    continue
                tall = n >= 8192 or (joint and n >= 1536)
                height = 128 if tall else 64 if n >= 1536 else 32 if n >= 1024 else 16
                d = p._dispatch_for(n, dtype)
                assert p.tile_height(n) == d.block_M == height
                assert d in p._dispatches() and d.idx_dtype == dtype
                assert moe.workspace_bytes(p.workspace_specs(n, dtype)) <= size
                if height >= 64:
                    prefix = "tall_" if tall else "prefill_"
                    assert p._kernels_for(n) == (prefix+"gate_up", None, prefix+"down")
                    assert p._is_fused_rows(n)
    for p in (plan(16384, 768), plan(16384, narrow_codes=False),
              plan(16384, slot_map=True, num_slots=96)):
        assert not p.tall_dispatch and p.tile_height(8192) == 64
    print("TP4 row thresholds, workspace sizes, fusion and exclusions passed")


if __name__ == "__main__":
    check()
