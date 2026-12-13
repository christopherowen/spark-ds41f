"""Reduce repeated expert weight tile requests without changing the route mix."""
import json
import sys
import time

from tiles import E, H, I, TOP, Trial, moe, torch, weights
from mixed import inputs, time_calls


def plan(height, stages, threads):
    p = Trial(E, TOP, H, I, swiglu_limit=10., idx_dtypes=(torch.int32,),
              prefill_block_M=height, prefill_swizzle_panel=4)
    p.tuning = {key: dict(num_stages=stages, threads=threads) for key in ("gate_up", "down")}
    p.height = height
    p.declare_kernels()
    assert p._is_fused_rows(4096)
    return p


def check_case(plans, w, n, active, skew, mask, captured):
    ids, rw, shared, *temp, expected, args, front, q = inputs(
        n, active, skew, mask, plans["base"], w)
    del temp, args, front
    output = {k: torch.empty_like(expected) for k in plans}
    sizes = {k: moe.workspace_bytes(p.workspace_specs(n, torch.int32)) for k, p in plans.items()}
    storage = torch.empty(max(sizes.values()), device="cuda", dtype=torch.uint8)
    counts = torch.bincount(ids[ids >= 0].long(), minlength=E)
    tiles = {k: int(((counts+p.height-1)//p.height).sum()) for k,p in plans.items()}

    def launch(k):
        plans[k].run(q, ids, rw, w, output[k], workspace=storage, shared=shared)

    def verify(k):
        assert torch.equal(output[k].view(torch.int16), expected.view(torch.int16)), (
            k, n, active, skew, mask, int((output[k].view(torch.int16) != expected.view(torch.int16)).sum()))

    # Poison every workspace before first use. Check padding before measuring.
    for k in plans:
        storage.fill_(255)
        output[k].fill_(float("nan"))
        launch(k)
        verify(k)
    us, med = time_calls(launch, list(plans), verify, captured)
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, graph=captured,
          exact=True, peak=torch.cuda.max_memory_allocated(), scratch=sizes, weight_tiles=tiles,
          us=us, med=med)))
    print("median", n, active, skew, med)


def main():
    torch.manual_seed(1017)
    t0 = time.monotonic()
    candidates = [("base", 64, 3, 128), ("two", 64, 2, 128),
                  ("m96", 96, 2, 128), ("m128", 128, 2, 128), ("wide", 128, 2, 256)]
    plans = {}
    for name, height, stages, threads in candidates:
        try:
            plans[name] = plan(height, stages, threads)
        except Exception as exc:
            print("compile-failed", name, type(exc).__name__, str(exc)[-500:].replace("\n", " "))
            if name == "base":
                raise
    assert len(plans) > 1
    w = plans["base"].prepare_weights(*weights(2*I, H), *weights(H, I))
    print("compiled", list(plans), time.monotonic()-t0)
    for n in (2048, 2560, 3072, 3987, 8192, 13810, 15607, 16192):
        for active in (72 if n >= 8192 else 96, 384):
            for skew in (False, True):
                check_case(plans, w, n, active, skew, False, sys.argv[1:] == ["graph"])
    for n in (2559, 16191):
        check_case(plans, w, n, 96, True, True, sys.argv[1:] == ["graph"])
    print("SUCCESS", time.monotonic()-t0)


if __name__ == "__main__":
    main()
