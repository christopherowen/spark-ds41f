"""Interleave alternative row tiles *inside* the short-column TP4 path."""
import json
import sys
import types

from tiles import E, TOP, H, I, Trial, moe, prepare, torch, weights
from mixed import inputs, time_calls
from spark_ds41.model import sp_prefill


class Joint(Trial):
    def kernels(self):
        calls = super().kernels()
        # The stripe uses the same down weights. Vary only the CTA geometry.
        fn, args, kw = calls["stripe_128"]
        calls["stripe_128"] = prepare.call(fn, *args, **{**kw, **self.stripe_options})
        return calls


def plan(height, stages, threads, gate_only=False):
    p = Joint(E, TOP, H, I, prefill_block_M=height, swiglu_limit=10., idx_dtypes=(torch.int32,))
    p._short_bands = True
    p._long_bands = False
    p.height = height
    p.tuning = {"gate_up": dict(num_stages=stages, threads=threads)}
    p.stripe_options = {} if gate_only else p.tuning["gate_up"]
    p.declare_kernels()
    assert p._is_fused_rows(1536)
    return p


def check_case(plans, w, n, active, skew, mask, captured):
    ids, rw, shared, *unused, expected, args, front, q = inputs(
        n, active, skew, mask, plans["base"], w)
    del unused, args, front
    local = (n+3)//4
    sp = types.SimpleNamespace(num_tokens=n, local_rows=local, world_size=4, rank=2,
                               padded_rows=4*local, unreduced=True)

    def loopback(send, recv):
        for peer in range(sp.world_size):
            if peer != sp.rank:
                recv[peer].copy_(send[peer])

    sp.exchange_into = loopback
    sizes = {k: moe.workspace_bytes(p.workspace_specs(n, torch.int32)) for k, p in plans.items()}
    storage = torch.empty(max(sizes.values()), device="cuda", dtype=torch.uint8)
    counts = torch.bincount(ids[ids >= 0].long(), minlength=E)
    tiles = {k: int(((counts+p.height-1)//p.height).sum()) for k,p in plans.items()}
    out = {}

    def launch(k):
        p = plans[k]
        _, layout, a = p.run_routed(q, ids, rw, w, workspace=storage, band_width=128)

        def project(start, send):
            for dest in range(0, 1280, 128):
                p.stripe_128(*a, start + dest)
                p.fold_128(a[-1], layout["route_pos"], shared, send, start + dest, dest)

        project.columns = 1280
        out[k] = sp_prefill._exchange_bands(sp, project, H, torch.bfloat16, shared.device, None)

    def verify(k):
        flat = out[k].view(-1, H)
        mismatch = int((flat[:n].view(torch.int16) != expected.view(torch.int16)).sum())
        assert not mismatch and not torch.count_nonzero(flat[n:]), (k, n, active, skew, mask, mismatch)

    for k in plans:
        storage.fill_(255)
        launch(k)
        verify(k)
    us, med = time_calls(launch, list(plans), verify, captured)
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, graph=captured,
          exact=True, peak=torch.cuda.max_memory_allocated(), scratch=sizes, weight_tiles=tiles,
          us=us, med=med)))
    print("median", n, active, skew, med)


def main():
    torch.manual_seed(1017)
    plans = {"base": plan(64, 3, 128),
             "gate": plan(64, 2, 256, gate_only=True),
             "both": plan(64, 2, 256),
             "m96": plan(96, 2, 128),
             "wide": plan(128, 2, 256)}
    w = plans["base"].prepare_weights(*weights(2*I, H), *weights(H, I))
    captured = sys.argv[1:] == ["graph"]
    for n in (1536, 2000, 2048, 2560, 3072):
        for active in (96, 384):
            for skew in (False, True):
                check_case(plans, w, n, active, skew, False, captured)
    for n in (1999, 2559):
        check_case(plans, w, n, 96, True, True, captured)
    print("SUCCESS")


if __name__ == "__main__":
    main()
