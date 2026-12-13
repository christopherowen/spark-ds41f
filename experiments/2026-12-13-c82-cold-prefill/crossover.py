"""Isolated TP4 expert tests. Local copies model placement, excluding network time."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from mixed import inputs, time_calls
from scale_work import stage, replace_once
from tiles import E, H, I, moe, plan, torch, weights
from spark_ds41.model import sp_prefill as sp


def control(make_plan):
    # Same fused scale and tight dispatch bound, earlier 64-row prefill tier.
    with patch.object(moe, "_COLD", [flag for flag in moe._COLD if flag != "joint"]):
        return make_plan()


def variants(n):
    if n < 1536:
        return []
    choices = ["full", "1280"]
    if n <= 2048:
        choices.append("512")
    if n <= 4096:
        choices.append("256")
    return choices


def cases():
    # Cover all three fused tiers, the largest chunk, the reservation,
    # and both sides of each transfer boundary.
    for n in (25, 128, 512, 1023, 1024, 1535, 1536, 2000, 2048, 2049, 2560,
              3072, 3073, 3456, 3840, 3987, 4096, 4097, 6144, 8192, 16192, 16384):
        yield (n, 96, True, False)
    for n in (1536, 2000, 2560, 3072, 3073, 3456, 3840, 3987, 4096, 6144, 16192):
        yield (n, E, False, False)
    for n in (1999, 2559, 3071, 3967):
        yield (n, 96, True, True)


def prepare_narrow(folder):
    # Diagnostic specialization only. A 256-column send is two unchanged
    # 128-column projections, each with its own six-term ordered combine.
    source = replace_once(Path(moe.__file__).read_text(),
                          "assert submit_columns in (512, 1280)",
                          "assert submit_columns in (256, 512, 1280)")
    path = folder / "quarter_send.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(moe.__package__ + "." + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._grouped_fp8_fp4_gemm


def configs(folder, p):
    old = stage(folder, moe, "base")
    calls = p.kernels()
    for height, key in ((16,"late_gate_up"), (32,"mid_gate_up"), (128,"tall_gate_up")):
        _, args, opts = calls[key]
        assert opts["fuse_swiglu"] and args[-1] == height
        yield height, old, args, opts
    _, args, opts = calls["submit_wave"]
    assert args[-1] == 128 and opts["stripe_width"] == 128 and opts["submit_columns"] == 512
    yield 256, prepare_narrow(folder), args, dict(opts, submit_columns=256)


def check(folder):
    from test_tall import plan as make_plan
    import tilelang
    from tilelang import tvm
    p = make_plan(16384, late_rows=25)
    old = control(lambda: make_plan(16384, late_rows=25))
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    for key, fn, args, opts in configs(folder, p):
        with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
            code = tilelang.lower(fn.get_tir(*args, **opts), target=target)
        if key == 256:
            assert "range(2)" in str(code.host_mod)
        else:
            assert "__shfl_xor_sync" in code.kernel_source
        print("lowered", key)
    rows = list(cases())
    assert len(set(rows)) == len(rows) == 37
    for n, active, skew, mask in rows:
        assert p._is_fused_rows(n)
        assert p.tile_height(n) == (128 if variants(n) else 32 if n >= 1024 else 16)
        if 3073 <= n < 8192:
            assert old.tile_height(n) == 64 and not old._exchange_width(n)
            for x in (p, old):
                assert x._is_fused_rows(n)
            assert moe.workspace_bytes(old.workspace_specs(n, torch.int32)) <= moe.workspace_bytes(
                p.workspace_specs(n, torch.int32))
        for width in variants(n)[1:]:
            w = int(width)
            assert H % w == w % 128 == 0
            assert (((n+3)//4)*4*w*2 <= 2**21) == (w != 1280)
    print("checked", len(rows), "cases")


def compare(n, active, skew, mask, p, old, w, kernels):
    ids, rw, shared, _, layout, _, _, expected, _, front, q = inputs(
        n, active, skew, mask, p, w)
    height = p.tile_height(n)
    fused, separate, _ = p._kernels_for(n)
    assert separate is None
    hq, sf = front[-2:]
    used = (layout["tile_expert"] >= 0).repeat_interleave(height)
    valid = used & (layout["order"] >= 0)
    assert int(valid.sum()) == int((ids >= 0).sum())
    ref_q = hq.view(torch.uint8)[valid]
    ref_sf = sf.view(torch.uint8)[valid]
    gates = {"shuffle": kernels[height], "redux": fused}

    def gate(key):
        gates[key](*front)

    def verify_gate(key):
        assert torch.equal(hq.view(torch.uint8)[valid], ref_q), (key, n, "values")
        assert torch.equal(sf.view(torch.uint8)[valid], ref_sf), (key, n, "scales")

    for key in gates:
        hq.view(torch.uint8).fill_(127)
        sf.view(torch.uint8).fill_(255)
        gate(key)
        verify_gate(key)
    gate_us, gate_med = time_calls(gate, list(gates), verify_gate, False)
    print("gate", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, height=height,
          exact=True, peak=torch.cuda.max_memory_allocated(), us=gate_us, med=gate_med)), flush=True)
    if not variants(n):
        return

    local = (n+3)//4
    group = SimpleNamespace(num_tokens=n, local_rows=local, world_size=4, rank=2,
                            padded_rows=local*4, unreduced=True)

    def loopback(send, recv):
        for peer in range(4):
            if peer != group.rank:
                recv[peer].copy_(send[peer])

    group.exchange_into = loopback
    outputs = {}
    calls = {"256": kernels[256], "512": p.submit_wave, "1280": p.submit_band}
    scratch = torch.empty(moe.workspace_bytes(p.workspace_specs(n, torch.int32)),
                          dtype=torch.uint8, device="cuda")

    def launch(key):
        if key in ("full", "full64"):
            current = old if key == "full64" else p
            d, table, full = current.run_routed(q, ids, rw, w, workspace=scratch)
            def combine(start, stop, out):
                d.combine(full, table, out, shared=shared, start=start, stop=stop)
            outputs[key] = sp.SPRows._project_exchange(group, combine, (H,), shared.dtype,
                shared.device, sp.moe_slices(n), None, per_block=True)
        else:
            _, table, params = p.run_routed(q, ids, rw, w, workspace=scratch, band_width=128)
            def submit(first, send):
                calls[key](*params, table["route_pos"], shared, send, first)
            submit.columns = int(key)
            outputs[key] = sp._exchange_bands(group, submit, H, shared.dtype, shared.device, None)

    def verify(key):
        actual = outputs[key].view(-1, H)
        assert torch.equal(actual[:n].view(torch.int16), expected.view(torch.int16)), (
            key, n, active, skew, mask, "routed output")
        assert not torch.count_nonzero(actual[n:]), (key, n, "padding")

    keys = variants(n)
    if 3073 <= n < 8192:
        assert old.tile_height(n) == 64
        keys.append("full64")
    for key in keys:
        scratch.fill_(255)
        launch(key)
        verify(key)
    elapsed, med = time_calls(launch, keys, verify, False)
    print("exchange", json.dumps(dict(rows=n, active=active, skew=skew, mask=mask, height=height,
          exact=True, peak=torch.cuda.max_memory_allocated(), scratch=scratch.numel(),
          us=elapsed, med=med)), flush=True)


def run(folder):
    torch.manual_seed(1017)
    p = plan()
    old = control(plan)
    assert p._joint and p._native and p._wave
    assert p.late_trigger_rows <= 25
    kernels = {key:fn(*args, **opts) for key, fn, args, opts in configs(folder, p)}
    w = p.prepare_weights(*weights(2*I, H), *weights(H, I))
    for options in cases():
        compare(*options, p, old, w, kernels)
    print("SUCCESS")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        if sys.argv[1:] == ["--check"]:
            check(Path(temp))
        elif sys.argv[1:] == ["--gpu"]:
            run(Path(temp))
        else:
            raise SystemExit("use --check or --gpu")
