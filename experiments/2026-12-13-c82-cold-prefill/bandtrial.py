"""Time the live rank-local MoE path with deterministic loopback for exchange."""
import json
import sys
import types
from tiles import H, I, moe, plan, torch, weights
from mixed import inputs, time_calls
from spark_ds41.model import sp_prefill


def case(n, active, skew, mask, p, w, graph):
    ids, rw, shared, dispatch, layout, y, pre, original, args, front, q = inputs(
        n, active, skew, mask, p, w)
    ws = torch.empty(moe.workspace_bytes(p.workspace_specs(n, torch.int32)),
                     dtype=torch.uint8, device="cuda")
    world = 4
    local = (n + 3)//world
    sp = types.SimpleNamespace(num_tokens=n, local_rows=local, world_size=world, rank=2,
                               padded_rows=world*local, unreduced=True)
    def loopback(send, recv):
        # The real exchange omits our own rank. The main stream owns that
        # slot and may still be writing it while the side stream copies peers.
        for peer in range(world):
            if peer != sp.rank:
                recv[peer].copy_(send[peer])

    sp.exchange_into = loopback
    sp._project_exchange = types.MethodType(sp_prefill.SPRows._project_exchange, sp)
    sp.project_reduce_scatter = types.MethodType(sp_prefill.SPRows.project_reduce_scatter, sp)
    variants = ["base", "bands"]
    out = {}
    def launch(k):
        p._short_bands = p._long_bands = k == "bands"
        work = p.run(q, ids, rw, w, None, workspace=ws, shared=shared)
        assert bool(getattr(work, "columns", 0)) == (
            k == "bands" and (1536 <= n <= 3072 or n >= 8192))
        with sp_prefill.activate(sp):
            out[k] = sp_prefill.project_reduce_scatter_current(
                work, n, sp.padded_rows, (H,), torch.bfloat16, shared.device)
    def verify(k):
        flat = out[k].view(-1, H)
        mismatch = int((flat[:n].view(torch.int16) != original.view(torch.int16)).sum())
        assert not mismatch and not torch.count_nonzero(flat[n:]), (n, active, skew, mask, k, mismatch)
    us, med = time_calls(launch, variants, verify, graph)
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask,
        graph=graph, exact=True, peak=torch.cuda.max_memory_allocated(), us=us, med=med)))
    print("median", n, active, skew, med)


def run(graph):
    torch.manual_seed(1017)
    p = plan()
    assert p._short_bands and p._long_bands and p._fuse_mid
    w = p.prepare_weights(*weights(2*I, H), *weights(H, I))
    for n in (1536, 2000, 2560, 3072, 3987, 8192, 15607, 16192):
        for active in (96 if n < 8192 else 72, 384):
            for skew in (False, True):
                case(n, active, skew, False, p, w, graph)
    for n in (1999, 16191):
        case(n, 96, True, True, p, w, graph)
    print("SUCCESS")


if __name__ == "__main__":
    run(sys.argv[1:] == ["graph"])
