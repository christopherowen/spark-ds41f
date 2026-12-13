"""Check native submission against separate calls on the same TP4 buffers."""
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace

from mixed import inputs, time_calls
from submit import stage
from tiles import H, I, moe, plan, torch, weights
from spark_ds41.model import sp_prefill


def case(n, active, skew, mask, p, weights, submit, graph):
    ids, rw, shared, _, _, _, _, expected, _, _, q = inputs(
        n, active, skew, mask, p, weights)
    assert p.tile_height(n) == 64
    storage = torch.empty(moe.workspace_bytes(p.workspace_specs(n, torch.int32)),
                          dtype=torch.uint8, device="cuda")
    local = (n + 3) // 4
    sp = SimpleNamespace(num_tokens=n, local_rows=local, world_size=4, rank=2,
                         padded_rows=4*local, unreduced=True)

    def loopback(send, recv):
        for peer in range(sp.world_size):
            if peer != sp.rank:
                recv[peer].copy_(send[peer])

    sp.exchange_into = loopback
    variants = ["separate", "native"]
    host = {k: [] for k in variants}
    out = {}

    def launch(k):
        start = time.perf_counter_ns()
        _, layout, args = p.run_routed(q, ids, rw, weights, workspace=storage, band_width=128)

        def project(first, send):
            if k == "native":
                submit(*args, layout["route_pos"], shared, send, first)
            else:
                for dest in range(0, 1280, 128):
                    p.stripe_128(*args, first + dest)
                    p.fold_128(args[-1], layout["route_pos"], shared, send, first + dest, dest)

        project.columns = 1280
        out[k] = sp_prefill._exchange_bands(sp, project, H, torch.bfloat16, shared.device, None)
        host[k].append(round((time.perf_counter_ns() - start) / 1000, 2))

    def verify(k):
        flat = out[k].view(-1, H)
        mismatch = int((flat[:n].view(torch.int16) != expected.view(torch.int16)).sum())
        assert not mismatch and not torch.count_nonzero(flat[n:]), (k,n,active,skew,mask,mismatch)

    for k in variants:
        storage.fill_(255)
        launch(k)
        verify(k)
    us, med = time_calls(launch, variants, verify, graph)
    cpu = {} if graph else {k: v[-10:] for k, v in host.items()}
    print("record", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, graph=graph,
          exact=True, peak=torch.cuda.max_memory_allocated(), scratch=storage.numel(),
          us=us, med=med, host_us=cpu)))
    print("median", n, active, skew, med, {k: statistics.median(v) for k,v in cpu.items()})


def run():
    assert sys.argv[1:] in ([], ["graph"])
    torch.manual_seed(1017)
    p = plan()
    _, args, opts = p.kernels()["stripe_128"]
    with tempfile.TemporaryDirectory() as d:
        submit = stage(Path(d), moe)(*args, **opts)
        w = p.prepare_weights(*weights(2*I, H), *weights(H, I))
        cases = [(n, a, s, False) for n in (2000, 2048, 1536, 2560, 3072)
                 for a in (96, 384) for s in (False, True)]
        cases += [(1999, 96, True, True), (2559, 96, True, True)]
        for args in cases:
            case(*args, p, w, submit, sys.argv[1:] == ["graph"])
        print("SUCCESS")


if __name__ == "__main__":
    run()
