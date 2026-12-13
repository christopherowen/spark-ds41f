"""CPU-only TP4 crossover checks. Never starts a server."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from test_tall import H, plan, moe, torch
from spark_ds41.model import sp_prefill as sp
from spark_ds41.tilelang import columns
import tilelang
from tilelang import tvm


def lower(p):
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    for key in ("submit_band", "submit_wave", "tall_band", "tall_wave"):
        fn, args, opts = p.kernels()[key]
        height = 128 if key.startswith("tall") else 64
        width = 512 if key.endswith("wave") else 1280
        assert args == (5120, 576, 1, False, height)
        assert opts["submit_columns"] == width and opts["stripe_width"] == 128
        with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
            code = tilelang.lower(fn.get_tir(*args, **opts), target=target)
        host = str(code.host_mod)
        loop = "range(4)" if width == 512 else "range(10)"
        assert host.count(loop) == 1
        assert host.count('T.call_packed("moe_grouped') == 2
        assert host.count('T.call_packed("__tvm_tensormap_create_tiled"') == 1
        assert host.index('__tvm_tensormap_create_tiled') < host.index(loop)
        print("lowered", key, height, width)


def projections(p, arm):
    for n in (1536, 1999, 2000, 2001, 2048, 2049, 2560, 3072):
        height = 128 if arm.tall else 64
        assert p.tile_height(n) == p._dispatch_for(n, torch.int32).block_M == height
        assert p._is_fused_rows(n)
        assert moe.workspace_bytes(p.workspace_specs(n)) <= moe.workspace_bytes(p.workspace_specs(16384))
        selected = []
        p.run_routed = lambda *a, **k: (None, {"route_pos": None}, (None,))
        for k in ("submit_band", "submit_wave", "tall_band", "tall_wave"):
            setattr(p, k, lambda *args, key=k: selected.append((key, args[-1])))
        op = p.run(None, SimpleNamespace(shape=(n, 6)), None, None, None, shared=True)
        wave = arm.wave and n <= 2048
        key = ("tall_" if arm.tall else "submit_") + ("wave" if wave else "band")
        width = 512 if wave else 1280
        assert op.columns == width
        for first in range(0, H, width):
            op(first, None)
        assert selected == [(key, first) for first in range(0, H, width)]
    assert p.tile_height(1535) == 32 and p.tile_height(3073) == 64


def attention(arm):
    for n in (1024, 1025, 1536, 1999, 2000, 2001, 2047):
        for rank in range(4):
            group = sp.SPRows(n, 4, rank, unreduced=True)
            data = torch.arange(group.padded_rows * 16, dtype=torch.int16).view(-1, 16)
            data[n:].zero_()
            seen = []
            def project(lo, hi, dest):
                assert 0 <= lo < hi <= n
                seen.extend(range(lo, hi))
                dest.copy_(data[lo:hi])
            def exchange(self, send, recv):
                for peer in range(4):
                    if peer != rank:
                        assert torch.equal(send[peer], data.view_as(send)[peer])
                        recv[peer].copy_(send[peer])
                if arm.remote:
                    assert len(seen) == n - self.real_rows
            side = SimpleNamespace(wait_stream=lambda other: None)
            done = []
            with patch.object(sp.SPRows, "exchange_into", exchange), \
                 patch.object(sp, "_side_stream", return_value=side), \
                 patch.object(columns, "zero_", lambda x: x.zero_()), \
                 patch.object(torch.cuda, "current_stream", return_value=side), \
                 patch.object(torch.cuda, "stream", return_value=nullcontext()):
                result = group.project_reduce_scatter(
                    project, (16,), data.dtype, data.device, then=lambda: done.append(len(seen)))
            assert sorted(seen) == list(range(n)) and done == [n]
            assert torch.equal(result.view_as(data), data)


def run():
    assert moe._STUDY
    torch.set_num_threads(2)
    p = plan(16384)
    lower(p)
    fake = SimpleNamespace(world_size=4, cpu_group=object())
    with patch.object(sp,"get_tp_group", return_value=fake), \
         patch.object(torch.cuda,"is_current_stream_capturing", return_value=False), \
         patch.object(torch.distributed,"all_reduce", return_value=None):
        for arm in sp._SCREENS:
            for i in range(4):
                with sp.screen(2000):
                    assert sp.screen_policy() == arm
                    if i == 0:
                        projections(p, arm)
                        attention(arm)
                assert sp._SCREEN.get() is None
            print("passed", arm.name)
        assert sp.screen_step(sp._screen_step) == sp._SCREENS[0]
        with patch.object(torch.distributed, "all_reduce", side_effect=lambda x, **kw: x.add_(1)):
            try:
                with sp.screen(2000):
                    raise AssertionError("accepted divergent counters")
            except RuntimeError as err:
                assert "disagreement" in str(err)
    print("TP4 schedule, four host loops, peer rows and padding passed")


if __name__ == "__main__":
    run()
