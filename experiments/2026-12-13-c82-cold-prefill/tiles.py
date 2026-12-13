"""Interleaved TP4 routed expert plans, same storage, weights and ordered inputs."""
import json
import statistics
import sys
import time

import torch
import vllm.tilelang_utils as tl
tl._ensure_tilelang_imported()
from spark_ds41.tilelang import moe, prepare
from spark_ds41.tilelang.linear import cast_mxfp8

E, TOP, H, I = 384, 6, 5120, 576


class Trial(moe.MoeExpertsV41Plan):
    """Use the original 16, 32 and 64 paths and change one tier at a time."""
    height = None
    fuse_mid = False
    mid_panel = 0
    tuning = None

    def tile_height(self, rows):
        return self.height or super().tile_height(rows)

    def kernels(self):
        calls = super().kernels()
        if self.fuse_mid:
            fn, args, kw = calls["mid_gate_up"]
            calls["mid_gate_up"] = prepare.call(fn, *args, **kw, fuse_swiglu=True,
                                                 swiglu_limit=self.swiglu_limit)
            del calls["mid_swiglu"]
        if self.mid_panel:
            for name in ("mid_gate_up", "mid_down"):
                fn, args, kw = calls[name]
                calls[name] = prepare.call(fn, *args, **kw, swizzle_panel=self.mid_panel)
        for name, changes in (self.tuning or {}).items():
            fn, args, kw = calls["prefill_" + name]
            calls["prefill_" + name] = prepare.call(fn, *args, **{**kw, **changes})
        return calls

    def _kernels_for(self, rows):
        if self.fuse_mid and self.tile_height(rows) == 32:
            return self.mid_gate_up, None, self.mid_down
        return super()._kernels_for(rows)

    def _is_fused_rows(self, rows):
        if self.fuse_mid and self.tile_height(rows) == 32:
            return True
        return super()._is_fused_rows(rows)


def plan(fused=False, mp=0, panel=4, tuning=None):
    p = Trial(E, TOP, H, I, swiglu_limit=10., idx_dtypes=(torch.int32,),
              prefill_swizzle_panel=panel)
    p.fuse_mid = fused
    p.mid_panel = mp
    p.tuning = tuning
    p.declare_kernels()
    return p


def weights(n, k):
    codes = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device="cuda")
    scales = torch.randint(118, 122, (E, n, k // 32), dtype=torch.uint8, device="cuda")
    scales[1::8, 0, 0] = 118
    scales[1::8, 0, 1] = 123
    return codes, scales


def run(mode):
    t0 = time.monotonic()
    torch.manual_seed(1017)
    base = plan()
    w = base.prepare_weights(*weights(2 * I, H), *weights(H, I))
    print("prepared base", time.monotonic() - t0)
    if mode == "tiles":
        variants = dict(base=base, f32=plan(True), f32p2=plan(True, 2),
                        f64=plan(), f64p2=plan(panel=2), f16=plan())
        heights = (None, 32, 32, 64, 64, 16)
        sizes_to_try = (2000, 2560, 1536, 1024, 512, 2048, 16192, 128, 1999, 2002, 2047, 2049)
    elif mode == "panels":
        variants = dict(base=base, p0=plan(panel=0), p1=plan(panel=1), p2=plan(panel=2),
                        p8=plan(panel=8), p16=plan(panel=16), p32=plan(panel=32),
                        g2=plan(tuning={"gate_up": {"num_stages": 2}}),
                        d2=plan(tuning={"down": {"num_stages": 2}}),
                        g8=plan(tuning={"gate_up": {"swizzle_panel": 8}}),
                        d8=plan(tuning={"down": {"swizzle_panel": 8}}))
        heights = (64,) * len(variants)
        sizes_to_try = (2000, 2560, 16192, 14317, 8908, 1536)
    elif mode == "resident":
        # Explicit test of cache policy and raster order under concentrated
        # routing. Hold tile height and problem dimensions fixed.
        def policy(hint, panel=4):
            return plan(panel=panel,tuning={name:{"eviction_policy":hint}
                                           for name in ("gate_up","down")})
        variants=dict(base=base,p2=plan(panel=2),p8=plan(panel=8),p16=plan(panel=16),
                      p32=plan(panel=32),p64=plan(panel=64),
                      early=policy("evict_first"),late=policy("evict_last"),
                      early16=policy("evict_first",16),late16=policy("evict_last",16))
        heights=(64,)*len(variants)
        sizes_to_try=(2000,2560,16192,14317,8908,1536)
    else:
        raise ValueError(mode)
    print("prepared variants", time.monotonic() - t0)
    for name, height in zip(variants, heights, strict=True):
        variants[name].height = height
    for n in sizes_to_try:
        arms = dict(variants)
        if mode == "tiles":
            if n >= 2048:
                del arms["f64"]
            if n >= 4096:
                arms = {k:v for k,v in arms.items() if k in ("base","f64p2")}
            if n < 1024:
                del arms["f16"]
        for skew in (False, True):
            raw = torch.rand((n, E), device="cuda").clamp_min_(1e-8).log_().neg_().log_().neg_()
            if skew:
                raw -= torch.arange(1, E+1, device="cuda").float().log_() * 0.65
            if mode == "resident":
                # Approximate the observed number of active experts, not their
                # actual identities or routing history. Spread across all slots.
                limit = 72 if n >= 8192 else 96
                raw[:,limit:] = -torch.inf
            scores, ids = raw.topk(TOP)
            if mode == "resident":
                ids = (ids * 137 + 11) % E
            ids = ids.int().contiguous()
            rw = torch.softmax(scores, -1)
            x = (torch.randn((n,H), device="cuda") * 0.25).bfloat16()
            q = cast_mxfp8(x)
            sizes = {k:moe.workspace_bytes(p.workspace_specs(n,torch.int32))
                     for k,p in arms.items()}
            storage = torch.empty(max(sizes.values()), device="cuda", dtype=torch.uint8)
            outs = {k:torch.empty_like(x) for k in arms}
            def launch(k):
                arms[k].run(q,ids,rw,w,outs[k],workspace=storage)
            for name in arms:
                launch(name)
            torch.cuda.synchronize()
            assert bool(torch.isfinite(outs["base"]).all())
            exact = {k:torch.equal(v.view(torch.int16),outs["base"].view(torch.int16))
                     for k,v in outs.items()}
            assert all(exact.values()), (n,skew,exact)
            events = []
            names = list(arms)
            for i in range(10):
                for name in names if i % 2 == 0 else names[::-1]:
                    a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record()
                    launch(name)
                    b.record()
                    events.append((name,a,b))
            torch.cuda.synchronize()
            us = {name:[round(1000*a.elapsed_time(b),2) for k,a,b in events if name==k]
                  for name in names}
            med = {k:round(statistics.median(v),1) for k,v in us.items()}
            assert all(torch.equal(v.view(torch.int16),outs["base"].view(torch.int16))
                       for v in outs.values())
            counts = torch.bincount(ids.flatten().cpu().long(),minlength=E)
            capacity = {h:int(((counts+h-1)//h*h).sum()) for h in (16,32,64)}
            print("record",json.dumps(dict(rows=n,skew=skew,exact=exact,us=us,med=med,
                 active=int((counts>0).sum()),capacity=capacity,workspace=sizes,peak=torch.cuda.max_memory_allocated())))
            print("median",n,skew,med)
            del storage,outs
    print("SUCCESS",time.monotonic()-t0)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv)>1 else "tiles")
