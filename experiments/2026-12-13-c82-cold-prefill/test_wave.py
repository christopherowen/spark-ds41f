"""Exercise the real column plan, padding and peer assembly on CPU."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from test_tall import H, moe, plan, torch
from spark_ds41.model import sp_prefill as sp


def check(n, rank, wave):
    p = plan(16384)
    calls = p.kernels()
    native = "native" in moe._COLD
    assert ("submit_wave" in calls) == (wave and native)
    assert ("fold_wave" in calls) == (wave and not native)
    if wave and not native:
        assert calls["fold_wave"][1] == (128, 512, H, 128)
    if native:
        assert "stripe_128" not in calls and "fold_128" not in calls
        fn, args, opts = calls["submit_band"]
        assert args == (5120, 576, 1, False, 128 if p._joint else 64)
        assert opts["stripe_width"] == 128 and opts["submit_columns"] == 1280
    else:
        assert "submit_band" not in calls
        assert calls["fold_128"][1] == (128, 1280, H, 128)

    # Real strides and bit patterns, including the local slice and all padding.
    local = (n + 3) // 4
    padded = local * 4
    shape = (4, local, H)
    expected = torch.arange(padded * H, dtype=torch.int16).reshape(shape)
    expected.view(-1, H)[n:].zero_()
    src = expected.view(torch.bfloat16).view(-1, H)[:n]
    seen, offsets = [], []

    def stripe(_, column):
        offsets.append(column)

    def fold(_, positions, shared, send, first, dest):
        assert first == offsets[-1] and first % 128 == 0
        assert send.shape == (n, columns) and dest == first % columns
        send[:, dest:dest+128].copy_(shared[:, first:first+128])

    def exchange(send, recv):
        assert send.shape == (4, local, columns) and send.is_contiguous()
        assert (send.numel() * send.element_size() <= 2**21) == (columns == 512)
        recv.fill_(float("nan"))
        for peer in range(4):
            if peer != rank:
                recv[peer].copy_(send[peer])
        seen.append(send.shape)

    sides = SimpleNamespace(wait_stream=lambda stream: None)
    group = SimpleNamespace(rank=rank, local_rows=local, num_tokens=n, padded_rows=padded,
                            world_size=4, unreduced=True, exchange_into=exchange)
    p.run_routed = lambda *a, **k: (None, {"route_pos": None}, (None,))
    submits = []

    def submit(_, positions, shared, send, first):
        submits.append(first)
        for dest in range(0, columns, 128):
            stripe(None, first + dest)
            fold(None, positions, shared, send, first + dest, dest)

    if native:
        # Bind only the correct kernel so a stride/dispatch mismatch fails.
        if wave and n <= 2048:
            p.submit_wave = submit
        else:
            p.submit_band = submit
    else:
        p.stripe_128 = stripe
        p.fold_wave = p.fold_128 = fold
    columns = 512 if wave and n <= 2048 else 1280
    work = p.run(None, SimpleNamespace(shape=(n, 6)), None, None, None, shared=src)
    assert work.columns == columns
    finished = []
    with patch.object(sp, "_side_stream", return_value=sides), \
         patch.object(sp, "_tp_roce_comm", return_value=None), \
         patch.object(torch.cuda, "current_stream", return_value=sides), \
         patch.object(torch.cuda, "stream", return_value=nullcontext()), sp.activate(group):
        out = sp.project_reduce_scatter_current(
            work, n, padded, (H,), torch.bfloat16, src.device, then=lambda: finished.append(len(seen))
        )
    assert finished == [H // columns] and offsets == list(range(0, H, 128))
    assert submits == (list(range(0, H, columns)) if native else [])
    assert torch.equal(out.view(torch.int16), expected)


if __name__ == "__main__":
    torch.set_num_threads(2)
    wave = "wave" in moe._COLD
    for i, n in enumerate((1536, 1664, 1792, 1920, 1999, 2000, 2001, 2047, 2048, 2049, 2559, 2560, 3072)):
        check(n, i % 4, wave)
    assert "fold_wave" not in plan(1535).kernels()
    assert "fold_wave" not in plan(16384, 768).kernels()
    for disabled in (plan(1535), plan(16384, 768), plan(16384, slot_map=True, num_slots=96)):
        assert not {"submit_wave", "submit_band"}.intersection(disabled.kernels())
    print("TP4 transfer widths, stripe order, local and remote data, tail padding passed", wave)
