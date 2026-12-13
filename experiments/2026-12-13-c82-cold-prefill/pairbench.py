"""Time the gathered gate/up projection and the complete local routed chain."""
import copy
import json
from pathlib import Path
import sys
import tempfile

from tiles import E, TOP, H, I, moe, torch, weights
from joint import check_case, plan
from mixed import inputs, time_calls
from pairgate import stage


def joined(first, tail):
    def run(*a):
        first(*a)
        tail(*a)
    return run


def plans(folder):
    base = plan(64, 3, 128)
    fn, args, kw = base.kernels()["prefill_gate_up"]
    assert args == (1152, 5120, 6, True, 64) and kw["num_stages"] == 3
    assert kw["swizzle_panel"] == 4 and kw["fuse_swiglu"]
    options = dict(kw, num_stages=2, threads=256)
    single = stage(folder, moe, False)(*args, **kw)
    first = stage(folder, moe, False, first_eight=True)(*args, **options)
    both = stage(folder, moe, True)
    variants = {"base": base}
    for name, gate in (
        ("two", fn(*args, **options)),
        ("split", joined(first, single)),
        ("pair", joined(both(*args, **options), single)),
        ("pair128", joined(both(*args, **dict(options, threads=128)), single)),
    ):
        p = copy.copy(base)
        p.prefill_gate_up = gate
        assert p._kernels_for(2000)[0] is gate
        variants[name] = p
    return variants


def allocation(ps, w, ids, rw, q):
    amounts = {}
    for name, p in ps.items():
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        dispatch, layout, args = p.run_routed(q, ids, rw, w, band_width=128)
        torch.cuda.synchronize()
        amounts[name] = torch.cuda.max_memory_allocated() - before
        del dispatch, layout, args
    print("alloc", json.dumps(dict(rows=len(ids), bytes=amounts)))
    assert len(set(amounts.values())) == 1, amounts


def gate_case(ps, w, n, active, skew, mask, captured):
    ids, rw, shared, dispatch, layout, y, pre, reference, args, front, q = inputs(
        n, active, skew, mask, ps["base"], w)
    if n in (2000, 2048, 2560) and active == 96 and not skew:
        allocation(ps, w, ids, rw, q)
    # Dispatch initializes padding within occupied tiles. Entire unused
    # tiles have a negative descriptor and no defined order entries.
    used_tiles = layout["tile_expert"] >= 0
    live = layout["order"].view(-1, 64)[used_tiles] >= 0
    assert int(live.sum()) == int((ids >= 0).sum())
    used = torch.unique(ids[ids >= 0]).long()
    narrow = w[0][4].to(torch.int32)[used] & 1
    assert 0 < int(narrow.sum()) < int(used.numel())
    # Poison every byte in each independent result before invoking its producer.
    def blank():
        h, sf = torch.empty_like(front[-2]), torch.empty_like(front[-1])
        h.view(torch.uint8).fill_(127)
        sf.view(torch.uint8).fill_(255)
        return h, sf
    truth = blank()
    ps["base"].prefill_gate_up(*front[:-2], *truth)
    buffers = {k: blank() for k in ps}

    def launch(k):
        ps[k].prefill_gate_up(*front[:-2], *buffers[k])

    def verify(k):
        for name, src, dst in zip(("values", "scales"), truth, buffers[k], strict=True):
            diff = (src.view(torch.uint8) != dst.view(torch.uint8)).sum()
            assert int(diff) == 0, (k, name, n, active, skew, mask, int(diff))

    us, med = time_calls(launch, list(ps), verify, captured)
    print("gate", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, graph=captured,
          exact=True, peak=torch.cuda.max_memory_allocated(), live=int(live.sum()),
          experts=len(used), narrow=int(narrow.sum()), us=us, med=med)))


def run():
    assert sys.argv[1:] in ([], ["graph"])
    torch.manual_seed(1017)
    captured = sys.argv[1:] == ["graph"]
    with tempfile.TemporaryDirectory() as d:
        ps = plans(Path(d))
        print("compiled", list(ps))
        w = ps["base"].prepare_weights(*weights(2*I, H), *weights(H, I))
        cases = [(n, a, s, False) for n in (2000, 2048, 1536, 2560, 3072)
                 for a in (96, 384) for s in (False, True)]
        cases += [(1999, 96, True, True), (2559, 96, True, True)]
        for n, active, skew, mask in cases:
            # Give both checks the same generated routing and activations.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                gate_case(ps, w, n, active, skew, mask, captured)
            check_case(ps, w, n, active, skew, mask, captured)
        print("SUCCESS")


if __name__ == "__main__":
    run()
