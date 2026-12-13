"""Offline checks for TP4 projection width and direct rank assembly."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from test_tall import H, plan, moe, torch
from spark_ds41.model import sp_prefill as sp
import tilelang
from tilelang import tvm


def lower(p):
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    kernels = p.kernels()
    for key in ("tall_wave", "tall_wave_256", "tall_wave_512", "place_band"):
        fn, args, opts = kernels[key]
        with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
            code = tilelang.lower(fn.get_tir(*args, **opts), target=target)
        host = str(code.host_mod)
        if key == "place_band":
            assert host.count('T.call_packed("place_columns') == 1
            print("lowered", key)
            continue
        assert args == (H, 576, 1, False, 128)
        stripe = 128 if key == "tall_wave" else int(key.rsplit("_", 1)[1])
        assert opts["submit_columns"] == 512 and opts["stripe_width"] == stripe
        assert opts["eviction_policy"] == "evict_first"
        steps = 512 // stripe
        assert host.count('T.call_packed("moe_grouped') == 2
        assert host.count('T.call_packed("__tvm_tensormap_create_tiled"') == 1
        if steps > 1:
            assert host.count(f"range({steps})") == 1
            assert host.index('__tvm_tensormap_create_tiled') < host.index(f"range({steps})")
        else:
            assert "range(4)" not in host and "range(2)" not in host
        print("lowered", key, steps * 2 * (H // 512), "device launches")


def exercise(p, arm, n, rank):
    wave = n <= 2048
    width = 512 if wave else 1280
    stride = arm.stripe if wave else 128
    direct = wave and arm.direct
    local = (n + 3) // 4
    padded = local * 4
    assert p.tile_height(n) == p._dispatch_for(n, torch.int32).block_M == 128
    assert moe.workspace_bytes(p.workspace_specs(n)) <= moe.workspace_bytes(p.workspace_specs(16384))
    # Include NaNs and signed zeros in the payload. Remote ranks have
    # different bits from the corresponding send slots.
    bits = torch.arange(padded * H, dtype=torch.int16).view(4, local, H)
    bits.view(-1, H)[n:].zero_()
    src = bits.view(torch.bfloat16)
    expected = bits.clone()
    for peer in range(4):
        if peer != rank:
            expected[peer].bitwise_xor_(peer + 1)
    if rank == 3:
        expected[:, n - 3 * local:].zero_()
    sent, received, placed, combined = [], [], [], []

    def routed(*args, band_width, **kwargs):
        assert band_width == stride
        return None, {"route_pos": None}, (None,)

    def launch(_, pos, shared, send, first):
        assert send.shape == (n, width) and first == len(combined) * width
        for offset in range(0, width, stride):
            dest = first + offset
            send[:, offset:offset+stride].copy_(shared[:, dest:dest+stride])
        combined.append(first)

    def exchange(send, recv):
        assert send.shape == recv.shape == (4, local, width)
        first = len(sent) * width
        assert torch.equal(send.view(torch.int16), bits[:, :, first:first+width])
        sent.append(send.data_ptr())
        received.append(recv.data_ptr())
        recv.fill_(float("nan"))
        for peer in range(4):
            if peer != rank:
                recv[peer].view(torch.int16).copy_(expected[peer, :, first:first+width])

    def place(send, recv, dest, first, owner):
        assert owner == rank and first == len(placed) * width
        assert recv[rank].isnan().all()
        for peer in range(4):
            source = send if peer == owner else recv
            dest[peer, :, first:first+width].copy_(source[peer])
        placed.append(first)

    key = "tall_wave" if wave else "tall_band"
    if stride != 128:
        key += f"_{stride}"
    group = SimpleNamespace(rank=rank, local_rows=local, num_tokens=n, padded_rows=padded,
                            world_size=4, unreduced=True, exchange_into=exchange)
    side = SimpleNamespace(wait_stream=lambda stream: None)
    finished = []
    with patch.object(p, "run_routed", routed), patch.object(p, key, launch, create=True), \
         patch.object(p, "place_band", place, create=True), sp.activate(group), \
         patch.object(sp, "_side_stream", return_value=side), \
         patch.object(sp, "_tp_roce_comm", return_value=None), \
         patch.object(torch.cuda, "current_stream", return_value=side), \
         patch.object(torch.cuda, "stream", return_value=nullcontext()):
        work = p.run(None, SimpleNamespace(shape=(n, 6)), None, None, None, shared=src.view(-1, H)[:n])
        assert work.columns == width and hasattr(work, "place") == direct
        parts = sp.project_reduce_scatter_current(
            work, n, padded, (H,), torch.bfloat16, src.device, then=lambda: finished.append(len(sent))
        )
    assert finished == [H // width] and combined == list(range(0, H, width))
    assert placed == (combined if direct else [])
    assert len(set(received)) == (1 if direct else H // width)
    assert len(set(sent)) == H // width
    assert torch.equal(parts.view(torch.int16), expected)


def run():
    assert moe._SPAN and moe._STUDY
    torch.set_num_threads(2)
    p = plan(16384)
    lower(p)
    assert "place_band" not in plan(16384, 768).kernels()
    assert "place_band" not in plan(1535).kernels()
    fake = SimpleNamespace(world_size=4, cpu_group=object())
    with patch.object(sp, "get_tp_group", return_value=fake), \
         patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
         patch.object(torch.distributed, "all_reduce", return_value=None):
        for arm in sp._SCREENS:
            for rank in range(4):
                with sp.screen(2000):
                    assert sp.screen_policy() == arm
                    for n in (1536, 1999, 2000, 2001, 2002, 2048, 2049, 3072):
                        exercise(p, arm, n, rank)
                    counts = sp._SCREEN.get()[1]
                    assert counts["s128"] == 8 and counts["wave"] == 6
                    assert counts[f"c{arm.stripe}"] == 6
                    assert counts.get("direct", 0) == 6 * arm.direct
                assert sp._SCREEN.get() is None
            print("passed", arm.name, arm.stripe, arm.direct)
    assert sp.screen_step(sp._screen_step) == sp._SCREENS[0]
    print("TP4 six policies, four ranks and eight row counts passed")


if __name__ == "__main__":
    run()
