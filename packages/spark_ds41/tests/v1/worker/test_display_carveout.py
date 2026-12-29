# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the RM scanout display carve-out placement (display_carveout.py)."""

import ctypes
import errno
import os
import pathlib
import subprocess
import sys
import time
import types

import pytest
import torch

from spark_ds41.worker import display_carveout

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
needs_rm = pytest.mark.skipif(
    not os.access("/dev/nvidiactl", os.R_OK | os.W_OK), reason="no NVIDIA RM node"
)


class _Table(torch.nn.Module):
    """A vocabulary layer: its weight comes from allocate when required."""

    def __init__(self, rows: int, width: int, device: str):
        super().__init__()
        data = display_carveout.allocate((rows, width), torch.bfloat16, device)
        if data is None:
            data = torch.empty(rows, width, dtype=torch.bfloat16, device=device)
        data.copy_(
            torch.randn(width, dtype=torch.bfloat16, device=device).expand(rows, width)
        )  # "loading"
        self.weight = torch.nn.Parameter(data, requires_grad=False)


def _model(device: str) -> torch.nn.Module:
    model = torch.nn.Module()
    model.embed_tokens = _Table(8192, 4096, device)  # 64 MiB
    model.lm_head = _Table(8192, 4096, device)
    model.small = _Table(16, 64, device)
    model.drafter = torch.nn.Module()
    model.drafter.lm_head = model.lm_head  # aliased, like the DSpark drafter
    return model


class _Reserve:
    """A pretended display reserve: contiguous blocks only, around what the screen holds."""

    def __init__(self, nbytes: int, screen: tuple[int, int] | None = None):
        self.nbytes = nbytes
        self.used = [] if screen is None else [screen]

    def piece(self, nbytes, *, device_index, cacheable):
        start = 0
        for first, end in sorted([*self.used, (self.nbytes, self.nbytes)]):
            if first - start >= nbytes:
                break
            start = end
        else:
            raise OSError(errno.ENOMEM, "NV_ESC_RM_ALLOC failed: status=0x51")
        block = (start, start + nbytes)
        piece = display_carveout._ordinary_piece(nbytes, device_index=device_index)
        piece.reserve = True
        give_back = piece.release

        def release():
            if block in self.used:
                self.used.remove(block)
            give_back()

        piece.release = release
        self.used.append(block)
        return piece

    def largest_free(self) -> int:
        edges = [(0, 0), *sorted(self.used), (self.nbytes, self.nbytes)]
        return max(after[0] - before[1] for before, after in zip(edges, edges[1:]))


def _pack(weight: torch.Tensor, *, in_place: bool = True):
    """Stands for pack_bf16_weight: three quarters of the bytes, in place."""
    assert in_place
    rows, cols = weight.shape
    width = cols + cols // 2
    values = weight.view(torch.uint8).reshape(-1)[: rows * width].view(rows, width)
    values.copy_(torch.arange(width, device=weight.device).to(torch.uint8).expand(rows, width))
    return types.SimpleNamespace(
        values=values,
        exception_rows=torch.empty((0,), dtype=torch.int32, device=weight.device),
        exception_entries=torch.empty((0,), dtype=torch.int32, device=weight.device),
        row_offsets=torch.zeros((rows + 1,), dtype=torch.int32, device=weight.device),
        exponent_base=120,
        exceptions=0,
    )


def _open_fds_for(path: str) -> list[str]:
    fds = pathlib.Path("/proc/self/fd")
    out: list[str] = []
    for fd in fds.iterdir():
        try:
            if os.path.realpath(fd) == path:
                out.append(fd.name)
        except OSError:
            continue
    return out


@pytest.fixture
def tables(monkeypatch):
    carveouts = []
    monkeypatch.setattr(display_carveout, "VocabParallelEmbedding", _Table)
    monkeypatch.setattr(display_carveout, "_REQUIRED", False)
    monkeypatch.setattr(display_carveout, "_carveouts", carveouts)
    monkeypatch.setattr(display_carveout, "_reserve_over_reserved", None)
    monkeypatch.setattr(display_carveout, "_probed_usable_bytes", None)
    monkeypatch.setattr(display_carveout, "_best_effort_carveout", False)
    monkeypatch.setattr(display_carveout, "_integrity", None)
    yield
    for carveout in list(carveouts):
        carveout.close()


@pytest.fixture
def required(tables, monkeypatch):
    monkeypatch.setattr(display_carveout, "_REQUIRED", True)


def test_checksum_sees_one_flipped_bit():
    weight = torch.randn(64, 48, dtype=torch.bfloat16)
    before = int(display_carveout._checksum(weight))
    for bit in (0, 7, 15):
        flipped = weight.clone()
        flipped.view(torch.int16)[5, 9] ^= 1 << bit
        assert int(display_carveout._checksum(flipped)) != before, bit
    assert int(display_carveout._checksum(weight.clone())) == before


def test_chunked_checksum_matches_the_whole_sum(monkeypatch):
    weight = torch.randn(64, 48, dtype=torch.bfloat16)
    words = weight.reshape(-1).view(torch.int32)
    whole = int(words.sum(dtype=torch.int64))
    monkeypatch.setattr(display_carveout, "_CHECK_CHUNK_WORDS", 100)
    assert int(display_carveout._checksum(weight)) == whole


@needs_cuda
def test_checksum_memory_stays_bounded():
    table = torch.randn(8192, 4096, dtype=torch.bfloat16, device="cuda")  # 64 MiB
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    display_carveout._checksum(table)
    extra = torch.cuda.max_memory_allocated() - base
    assert extra <= 2 * 8 * display_carveout._CHECK_CHUNK_WORDS, extra


def test_integrity_check_stops_the_worker_after_a_change():
    weight = torch.randn(64, 48, dtype=torch.bfloat16)
    stopped: list[str] = []
    check = display_carveout._IntegrityCheck(
        [("lm_head.weight", weight)],
        [int(display_carveout._checksum(weight))],
        torch.device("cpu"),
        interval=0.01,
        on_failure=stopped.append,
    )
    check.check()
    assert check.failure is None and check.passed == 1
    weight[3, 4] = weight[3, 4] + 1
    check.start()
    for _ in range(500):
        if stopped:
            break
        time.sleep(0.01)
    assert stopped and "lm_head.weight" in stopped[0]


def test_start_checks_without_carveout_is_a_no_op(monkeypatch):
    monkeypatch.setattr(display_carveout, "_integrity", None)
    display_carveout.start_checks()


def test_struct_layouts_match_rm_and_cuda_abi():
    assert ctypes.sizeof(display_carveout._NvOs21Params) == 32
    assert ctypes.sizeof(display_carveout._NvOs00Params) == 16
    assert ctypes.sizeof(display_carveout._NvOs54Params) == 32
    assert ctypes.sizeof(display_carveout._Nv0000AllocParams) == 120
    assert ctypes.sizeof(display_carveout._Nv0080AllocParams) == 56
    assert ctypes.sizeof(display_carveout._NvMemoryAllocationParams) == 128
    assert ctypes.sizeof(display_carveout._Nv0000CtrlOsUnixExportObjectToFdParams) == 24
    assert ctypes.sizeof(display_carveout._Nv0000GpuIdInfoV2Params) == 32
    assert ctypes.sizeof(display_carveout._Nv0000UuidFromGpuIdParams) == 268
    assert ctypes.sizeof(display_carveout._CUmemLocation) == 8
    assert ctypes.sizeof(display_carveout._CUmemAccessDesc) == 12
    assert display_carveout._NvMemoryAllocationParams.attr.offset == 24
    assert display_carveout._NvMemoryAllocationParams.attr2.offset == 28
    assert display_carveout._NvMemoryAllocationParams.size.offset == 64
    assert display_carveout._NvMemoryAllocationParams.alignment.offset == 72
    assert display_carveout._Nv0000CtrlOsUnixExportObjectToFdParams.fd.offset == 16


def test_allocate_is_off_unless_required(monkeypatch):
    monkeypatch.setattr(display_carveout, "_REQUIRED", False)
    monkeypatch.setattr(display_carveout, "_RM_NODE", "/nonexistent/nvidiactl")
    assert display_carveout.allocate((8192, 4096), torch.bfloat16, "cuda") is None


def test_allocate_leaves_small_and_non_cuda_weights_alone(required, monkeypatch):
    # Neither opens the RM node, which does not exist here.
    monkeypatch.setattr(display_carveout, "_RM_NODE", "/nonexistent/nvidiactl")
    assert display_carveout.allocate((16, 64), torch.bfloat16, "cuda:0") is None
    assert display_carveout.allocate((8192, 4096), torch.bfloat16, "meta") is None
    assert display_carveout._carveouts == []


@needs_cuda
def test_selects_large_tables_once(tables):
    names = [name for name, _ in display_carveout.streamed_weights(_model("cuda"))]
    assert names == ["embed_tokens.weight", "lm_head.weight"]


@pytest.mark.parametrize(
    "deferred,code", [(True, errno.ENOMEM), (False, errno.ENOMEM), (True, errno.EIO)]
)
def test_allocation_failure_after_probe(required, monkeypatch, deferred, code):
    def fail_allocation(*args, **kwargs):
        raise OSError(code, "allocation failed")

    monkeypatch.setattr(display_carveout, "_best_effort_carveout", False)
    monkeypatch.setattr(display_carveout, "_Carveout", fail_allocation)
    monkeypatch.setattr(
        display_carveout, "_probe_carveout_capacity",
        lambda device_index: display_carveout._MAX_TOTAL_BYTES,
    )

    def allocate():
        return display_carveout.allocate(
            (display_carveout._MIN_WEIGHT_BYTES,), torch.uint8, "cuda:0",
            allow_deferred=deferred,
        )

    if deferred and code == errno.ENOMEM:
        assert allocate() is None
    else:
        with pytest.raises(RuntimeError) as exc:
            allocate()
        assert exc.value.__cause__.errno == code


@needs_cuda
def test_missing_rm_node_refuses(required, monkeypatch):
    monkeypatch.setattr(display_carveout, "_RM_NODE", "/nonexistent/nvidiactl")
    with pytest.raises(RuntimeError, match="display carve-out cannot hold"):
        display_carveout.allocate((8192, 4096), torch.bfloat16, "cuda")


@needs_cuda
@needs_rm
def test_weights_load_in_place_without_drm(required, monkeypatch):
    # Refuse any accidental access to /dev/dri paths.
    real_open = os.open

    def _guarded_open(path, flags, *args, **kwargs):
        assert "/dev/dri" not in os.fspath(path), f"unexpected DRM open: {path}"
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _guarded_open)
    monkeypatch.setattr(display_carveout, "_CHECK_SECONDS", 300.0)
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    rm_fds_before = len(_open_fds_for("/dev/nvidiactl"))
    free_before = torch.cuda.mem_get_info()[0]
    model = _model("cuda")
    torch.cuda.synchronize()
    # The 128 MiB of tables never touched ordinary memory (the small one did).
    assert free_before - torch.cuda.mem_get_info()[0] < 32 << 20
    assert len(display_carveout._carveouts) == 2
    # Both RM control and export FDs closed right after VMM import; no DRM FD opened.
    assert len(_open_fds_for("/dev/nvidiactl")) == rm_fds_before
    assert not _open_fds_for("/dev/dri/card0")

    pointers = {name: p.data_ptr() for name, p in model.named_parameters()}
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    display_carveout.confirm_streamed_weights(model, torch.device("cuda"))
    for name, weight in model.named_parameters():
        assert weight.data_ptr() == pointers[name], name
        assert torch.equal(weight, before[name]), name
    assert model.drafter.lm_head.weight.data_ptr() == model.lm_head.weight.data_ptr()
    # With the check on, its baseline covers both tables and matches.
    check = display_carveout._integrity
    assert [name for name, _ in check.weights] == [
        "embed_tokens.weight",
        "lm_head.weight",
    ]
    check.check()
    assert check.failure is None


@needs_cuda
def test_weight_outside_the_carveout_refuses(tables):
    # Built with the carve-out not required: ordinary memory.
    model = _model("cuda")
    with pytest.raises(RuntimeError, match="not created in the display carve-out"):
        display_carveout.confirm_streamed_weights(model, torch.device("cuda"))


@needs_cuda
@needs_rm
def test_dropped_layer_refuses(required):
    model = _model("cuda")
    model.drafter.embed_tokens = _Table(8192, 4096, "cuda")
    del model.drafter.embed_tokens  # a placeholder replaced after loading
    with pytest.raises(RuntimeError, match="1 display carve-out buffers"):
        display_carveout.confirm_streamed_weights(model, torch.device("cuda"))


@needs_cuda
@needs_rm
def test_integrity_check_is_off_by_default(required, monkeypatch):
    monkeypatch.setattr(display_carveout, "_CHECK_SECONDS", 0.0)
    display_carveout.confirm_streamed_weights(_model("cuda"), torch.device("cuda"))
    assert display_carveout._integrity is None
    display_carveout.start_checks()


@needs_cuda
@needs_rm
@pytest.mark.parametrize("cacheable", [True, False])
def test_compact_gives_back_the_last_quarter(required, cacheable):
    table = display_carveout.allocate(
        (12288, 4096), torch.bfloat16, "cuda", cacheable=cacheable, packed=True
    )
    assert display_carveout.total_bytes() == 96 << 20
    carveout = display_carveout._carveouts[0]
    assert carveout.cacheable is cacheable
    address = table.data_ptr()
    head = table.view(torch.uint8).reshape(-1)[: 72 << 20]
    head.random_(0, 255)
    before = head.clone()
    del table
    compacted = display_carveout.compact(head)
    del head
    # The same memory at the same address, and nothing behind it.
    assert compacted.data_ptr() == address
    assert compacted.untyped_storage().nbytes() == 72 << 20
    assert display_carveout.total_bytes() == 72 << 20
    assert display_carveout._carveouts == [carveout]
    assert torch.equal(compacted, before)


@needs_cuda
@needs_rm
def test_compact_leaves_other_buffers_alone(required):
    table = display_carveout.allocate((12288, 4096), torch.bfloat16, "cuda")
    head = table.view(torch.uint8).reshape(-1)[: 72 << 20]
    assert display_carveout.compact(head) is head
    ordinary = torch.zeros(4 << 20, dtype=torch.uint8, device="cuda")
    assert display_carveout.compact(ordinary) is ordinary
    assert display_carveout.total_bytes() == 96 << 20


@needs_cuda
@needs_rm
def test_move_respects_max_total_bytes_and_tracks_extra_models(required, monkeypatch):
    monkeypatch.setattr(display_carveout, "_MAX_TOTAL_BYTES", 256 << 20)
    model = _model("cuda")  # 2 x 64 MiB = 128 MiB in carve-out
    speculator = torch.nn.Module()
    speculator.lm_head = model.lm_head
    # 60 MiB stays 60 MiB under 2 MiB VMM granularity (saving 4 MiB over 16 MiB).
    markov_data = display_carveout.allocate((30720, 1024), torch.bfloat16, "cuda")
    assert markov_data is not None
    speculator.markov_w1 = torch.nn.Embedding(
        30720, 1024, _weight=markov_data, _freeze=True
    )
    speculator.markov_w1._display_carveout_required = True
    assert display_carveout.total_bytes() == 188 << 20

    # First 64 MiB decode-only expert slab fits within the 256 MiB cap (188 + 64 = 252 <= 256).
    w13_raw = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device="cuda")
    w13_moved = display_carveout.move(w13_raw)
    assert w13_moved.data_ptr() != w13_raw.data_ptr()
    assert torch.equal(w13_moved, w13_raw)
    assert display_carveout.total_bytes() == 252 << 20
    assert display_carveout._carveouts[-1].cacheable is False

    # Second 64 MiB decode-only expert slab exceeds the 256 MiB cap and stays in regular memory.
    w2_raw = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device="cuda")
    w2_moved = display_carveout.move(w2_raw)
    assert w2_moved.data_ptr() == w2_raw.data_ptr()
    assert display_carveout.total_bytes() == 252 << 20

    speculator.experts = torch.nn.Module()
    speculator.experts.w13_weight = torch.nn.Parameter(w13_moved, requires_grad=False)
    speculator.experts.w2_weight = torch.nn.Parameter(w2_moved, requires_grad=False)

    names = [name for name, _ in display_carveout.streamed_weights(model, speculator)]
    assert names == [
        "embed_tokens.weight",
        "lm_head.weight",
        "markov_w1.weight",
        "experts.w13_weight",
    ]
    display_carveout.confirm_streamed_weights(model, torch.device("cuda"), speculator)


@needs_cuda
@needs_rm
def test_markov_w1_outside_carveout_refuses(required):
    model = _model("cuda")
    speculator = torch.nn.Module()
    speculator.markov_w1 = torch.nn.Embedding(30720, 1024, device="cuda", dtype=torch.bfloat16)
    speculator.markov_w1._display_carveout_required = True
    with pytest.raises(RuntimeError, match="markov_w1.weight"):
        display_carveout.confirm_streamed_weights(
            model, torch.device("cuda"), speculator
        )


@needs_cuda
@needs_rm
def test_two_mib_granule_console_headroom_and_no_fd_leaks(tables, monkeypatch):
    # Verify optional mode works independently of _REQUIRED and keeps 2 MiB alignment.
    monkeypatch.setattr(display_carveout, "_REQUIRED", False)
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    rm_fds_before = len(_open_fds_for("/dev/nvidiactl"))

    t = display_carveout.allocate(
        (61 << 20,), torch.uint8, "cuda", optional=True, cacheable=False
    )
    assert t is not None
    assert display_carveout.total_bytes() == 62 << 20
    assert display_carveout._carveouts[0].cacheable is False
    t.fill_(0xA5)
    torch.cuda.synchronize()
    assert bool((t == 0xA5).all().item())
    del t
    display_carveout._carveouts.pop().close()

    # Repeated alloc/close must leak neither RM handles, FDs, nor scanout capacity.
    for i in range(6):
        c = display_carveout.allocate(
            (64 << 20,), torch.uint8, "cuda", optional=True, cacheable=(i % 2 == 0)
        )
        assert c is not None
        c.fill_(i + 1)
        torch.cuda.synchronize()
        assert int(c[0].item()) == i + 1
        del c
        display_carveout._carveouts.pop().close()
    assert len(_open_fds_for("/dev/nvidiactl")) == rm_fds_before

    # Enforce _MAX_TOTAL_BYTES headroom for console framebuffer (/dev/fb0).
    assert (
        display_carveout.allocate(
            (display_carveout._MAX_TOTAL_BYTES + (2 << 20),),
            torch.uint8,
            "cuda",
            optional=True,
        )
        is None
    )
    monkeypatch.setattr(display_carveout, "_REQUIRED", True)
    with pytest.raises(RuntimeError, match="display carve-out limit"):
        display_carveout.allocate(
            (display_carveout._MAX_TOTAL_BYTES + (2 << 20),),
            torch.uint8,
            "cuda",
        )


@needs_cuda
@needs_rm
def test_cross_process_isolation_and_sigkill_reclamation(required):
    # Size child hold to fit both BIOS 0ACUM018 (1,968 MiB) and 0ACUM028 (432 MiB).
    cap = display_carveout._probe_carveout_capacity(0)
    if cap < (256 << 20):
        pytest.skip("host RM scanout reserve below 256 MiB")
    child_mib = 1024 if cap >= (1280 << 20) else 256
    peer_mib = 1024 if cap >= (1280 << 20) else 256
    child_code = f"""
import os, time, torch
from spark_ds41.worker import display_carveout
display_carveout._REQUIRED = True
t = display_carveout.allocate(({child_mib} << 20,), torch.uint8, 'cuda')
assert t is not None
t.fill_(0x5A)
torch.cuda.synchronize()
print('READY', flush=True)
time.sleep(60)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = proc.stdout.readline().strip()
        assert ready == "READY", proc.stderr.read()
        # Over-allocation beyond remaining scanout reserve fails cleanly.
        if display_carveout._best_effort_carveout:
            assert display_carveout.allocate((300 << 20,), torch.uint8, "cuda") is None
        else:
            with pytest.raises(RuntimeError, match="display carve-out cannot hold"):
                display_carveout.allocate((1200 << 20,), torch.uint8, "cuda")
        # Concurrent non-overlapping allocation in parent succeeds intact.
        t_parent = display_carveout.allocate(
            (128 << 20,), torch.uint8, "cuda", cacheable=False
        )
        assert t_parent is not None
        t_parent.fill_(0x3C)
        torch.cuda.synchronize()
        assert bool((t_parent == 0x3C).all().item())
        del t_parent
        display_carveout._carveouts.pop().close()
    finally:
        proc.kill()
        proc.wait()

    # Reclaimed immediately after child SIGKILL: full usable capacity fits cleanly.
    reclaim_mib = 1968 if cap >= (1968 << 20) else (cap >> 20)
    t_full = display_carveout.allocate((reclaim_mib << 20,), torch.uint8, "cuda")
    assert t_full is not None
    t_full[0] = 7
    t_full[-1] = 9
    torch.cuda.synchronize()
    assert int(t_full[0].item()) == 7 and int(t_full[-1].item()) == 9
    del t_full
    display_carveout._carveouts.pop().close()


@needs_cuda
@needs_rm
def test_tiny_carveout_below_128mib_skips_completely(required, monkeypatch):
    """When host firmware DISPLAY_FRM has < 128 MiB free, the carve-out is
    left untouched and all weights stay in ordinary CUDA memory."""
    def _tiny_reserve(nbytes, *, device_index, cacheable=True):
        if nbytes >= (128 << 20):
            raise OSError(errno.ENOMEM, "NV_ESC_RM_ALLOC failed: status=0x51")
        raise AssertionError(f"unexpected tiny carve-out alloc of {nbytes} bytes")

    monkeypatch.setattr(display_carveout, "_reserve_piece", _tiny_reserve)
    model = _model("cuda")
    assert display_carveout._reserve_over_reserved is False
    assert display_carveout.usable_capacity_bytes() == 0
    assert display_carveout.required() is False
    assert display_carveout._carveouts == []
    assert (
        display_carveout.allocate(
            (105 << 20,), torch.uint8, "cuda", optional=True, cacheable=False
        )
        is None
    )
    assert display_carveout._carveouts == []
    display_carveout.confirm_streamed_weights(model, torch.device("cuda"))


@needs_cuda
@needs_rm
def test_best_effort_0acum028_probe_and_drafter_heads_tracking(required, monkeypatch):
    """On BIOS 0ACUM028 (~496 MiB free), best-effort probe claims up to 432 MiB
    (leaving 64 MiB console floor), falls back cleanly when oversized vocab tables
    exceed 432 MiB, and tracks Track 2 drafter heads in carve-out."""
    real_piece = display_carveout._reserve_piece

    def _cap_496m(nbytes, *, device_index, cacheable=True):
        if nbytes > (496 << 20):
            raise OSError(errno.ENOMEM, "NV_ESC_RM_ALLOC failed: status=0x51")
        return real_piece(nbytes, device_index=device_index, cacheable=cacheable)

    monkeypatch.setattr(display_carveout, "_reserve_piece", _cap_496m)

    # Oversized 600 MiB mandatory vocab table falls back cleanly to None (ordinary CUDA)
    big = display_carveout.allocate((600 << 20,), torch.uint8, "cuda", optional=False)
    assert big is None
    assert display_carveout.usable_capacity_bytes() == (432 << 20)
    assert display_carveout._best_effort_carveout is True

    # Track 2 drafter heads (e.g. 160 MiB + 20 MiB + 16 MiB = 196 MiB) fit cleanly!
    w_lm_q = display_carveout.allocate(
        (160 << 20,), torch.uint8, "cuda", optional=True, cacheable=True
    )
    w_lm_sf = display_carveout.allocate(
        (20 << 20,), torch.uint8, "cuda", optional=True, cacheable=True
    )
    w_mw_q = display_carveout.allocate(
        (16 << 20,), torch.uint8, "cuda", optional=True, cacheable=True
    )
    assert w_lm_q is not None and w_lm_sf is not None and w_mw_q is not None
    assert display_carveout.total_bytes() == (196 << 20)

    # confirm_streamed_weights tracks drafter accelerated heads cleanly (not orphaned!)
    root = torch.nn.Module()
    root.markov_w2 = torch.nn.Module()
    root.markov_w2._drafter_mxfp4_lm_weights = (w_lm_q, w_lm_sf.view(torch.uint32), 1024, 5120)
    root.markov_w2._drafter_mxfp8_mw_weights = (w_mw_q, torch.empty(1, device="cuda"), 16)
    display_carveout.confirm_streamed_weights(root, torch.device("cuda"))


@needs_cuda
@pytest.mark.parametrize("compact_embedding", [True, False])
def test_deferred_lm_head_after_compaction(required, monkeypatch, compact_embedding):
    """TP1 promotes a packed head when it fits and verifies genuine overflow."""
    from spark_ds41.worker.packed_bf16 import PackedBf16LmHeadMethod

    # Scaled pool: limit=240 MiB, embed=128->96 MiB, lm_head=128->96 MiB,
    # markov_w1=16 MiB, markov_w2=16->12 MiB (pre=288 > 240, post=220 <= 240).
    pool_limit = (240 if compact_embedding else 200) << 20
    room = 64 << 20  # for a screen, as in the real reserve
    monkeypatch.setattr(display_carveout, "_reserve_piece", _Reserve(pool_limit + room).piece)
    monkeypatch.setattr(display_carveout, "_MAX_TOTAL_BYTES", pool_limit)
    monkeypatch.setattr(display_carveout, "_MIN_WEIGHT_BYTES", 16 << 20)
    monkeypatch.setattr(display_carveout, "_probe_carveout_capacity", lambda _: pool_limit)
    monkeypatch.setitem(
        sys.modules,
        "spark_ds41.tilelang.vocab",
        types.SimpleNamespace(pack_bf16_weight=_pack),
    )

    class _VocabModule(torch.nn.Module):
        pass

    monkeypatch.setattr(display_carveout, "VocabParallelEmbedding", _VocabModule)

    method = object.__new__(PackedBf16LmHeadMethod)
    method.tilelang = False

    # The two uncompressed tables exceed either capacity.
    model = torch.nn.Module()
    model.embed_tokens = _VocabModule()
    embed_data = display_carveout.allocate(
        (16384, 4096), torch.bfloat16, "cuda:0", packed=True
    )
    assert embed_data is not None
    model.embed_tokens.weight = torch.nn.Parameter(embed_data, requires_grad=False)
    assert display_carveout.total_bytes() == 128 << 20

    model.lm_head = _VocabModule()
    with torch.device("cuda:0"):
        method.create_weights(
            model.lm_head,
            input_size_per_partition=4096,
            output_partition_sizes=[16384],
            input_size=4096,
            output_size=16384,
            params_dtype=torch.bfloat16,
        )
    assert not display_carveout.holds(model.lm_head.weight)
    assert getattr(model.lm_head.weight, "_display_carveout_deferred", False)
    assert display_carveout.total_bytes() == 128 << 20

    if not compact_embedding:
        # Keep the original embedding. The compact head still exceeds the
        # remaining capacity, but a smaller screen table must fit.
        method.process_weights_after_loading(model.lm_head)
        assert not display_carveout.holds(model.lm_head.weight)
        wq = display_carveout.allocate(
            (16384, 4096), torch.uint8, "cuda:0", optional=True, cacheable=False
        )
        assert wq is not None
        model.lm_head._carveout_screen_wq = wq
        assert display_carveout.total_bytes() == 192 << 20
        display_carveout.confirm_streamed_weights(model, torch.device("cuda:0"))
        model.extra_small = _VocabModule()
        model.extra_small.weight = torch.nn.Parameter(
            torch.empty((2048, 1024), dtype=torch.bfloat16, device="cuda:0"),
            requires_grad=False,
        )
        monkeypatch.setattr(display_carveout, "_MIN_WEIGHT_BYTES", 2 << 20)
        with pytest.raises(RuntimeError, match="extra_small.weight"):
            display_carveout.confirm_streamed_weights(model, torch.device("cuda:0"))
        return

    # 2) embed_tokens compacts 128 -> 96 MiB, freeing 32 MiB back to the pool.
    packed_embed = _pack(model.embed_tokens.weight.data)
    compacted_embed = display_carveout.compact(packed_embed.values)
    model.embed_tokens.weight = torch.nn.Parameter(compacted_embed, requires_grad=False)
    assert display_carveout.holds(model.embed_tokens.weight)
    assert display_carveout.total_bytes() == 96 << 20

    # 3) lm_head packs 128 -> 96 MiB and promotes into a cacheable carve-out buffer.
    method.process_weights_after_loading(model.lm_head)
    assert display_carveout.holds(model.lm_head.weight)
    assert display_carveout._carveouts[-1].cacheable is True
    assert display_carveout.total_bytes() == 192 << 20
    expected_row = torch.arange(6144, dtype=torch.uint8, device="cuda:0")
    assert torch.equal(model.lm_head.weight[0], expected_row)

    # 4) Drafter markov_w1 (16 MiB) and markov_w2 (16 -> 12 MiB) fit directly.
    drafter = torch.nn.Module()
    w1_data = display_carveout.allocate((16384, 512), torch.bfloat16, "cuda:0")
    assert w1_data is not None
    drafter.markov_w1 = torch.nn.Embedding(16384, 512, _weight=w1_data, _freeze=True)
    drafter.markov_w1._display_carveout_required = True
    drafter.markov_w2 = _VocabModule()
    with torch.device("cuda:0"):
        method.create_weights(
            drafter.markov_w2,
            input_size_per_partition=512,
            output_partition_sizes=[16384],
            input_size=512,
            output_size=16384,
            params_dtype=torch.bfloat16,
        )
    assert display_carveout.holds(drafter.markov_w2.weight)
    method.process_weights_after_loading(drafter.markov_w2)
    assert display_carveout.holds(drafter.markov_w2.weight)
    assert display_carveout.total_bytes() == 220 << 20
    assert len(display_carveout._carveouts) == 4

    # 5) Confirmation succeeds with all 4 tables held in carve-out buffers.
    display_carveout.confirm_streamed_weights(model, torch.device("cuda:0"), drafter)


@needs_cuda
@pytest.mark.parametrize("screen_mib,ordinary_mib", [(0, 0), (2, 0), (4, 0), (6, 2), (24, 20)])
def test_a_screen_costs_no_more_than_it_holds(
    required, monkeypatch, screen_mib, ordinary_mib
):
    """One Spark's three tables at an eighth of their size, with a screen in the reserve.

    The packed embedding takes 96 of 256 MiB. The screen begins at 176, so neither side of
    it has the 96 MiB for the packed head in one block. A picture is 4 to 8 MiB here.
    """
    from spark_ds41.worker.packed_bf16 import PackedBf16LmHeadMethod

    mib = 1 << 20
    screen = (176 * mib, (176 + screen_mib) * mib) if screen_mib else None
    reserve = _Reserve(256 * mib, screen)
    monkeypatch.setattr(display_carveout, "_reserve_piece", reserve.piece)
    monkeypatch.setattr(display_carveout, "_MAX_TOTAL_BYTES", 248 * mib)
    monkeypatch.setattr(display_carveout, "_CONSOLE_HEADROOM_BYTES", 8 * mib)
    monkeypatch.setattr(display_carveout, "_MIN_PICTURE_BYTES", 4 * mib)
    monkeypatch.setattr(display_carveout, "_PICTURE_STEP_BYTES", 2 * mib)
    monkeypatch.setattr(display_carveout, "_MIN_WEIGHT_BYTES", 16 * mib)
    monkeypatch.setattr(display_carveout, "_MIN_OVER_RESERVED_BYTES", 64 * mib)
    monkeypatch.setitem(
        sys.modules,
        "spark_ds41.tilelang.vocab",
        types.SimpleNamespace(pack_bf16_weight=_pack),
    )
    warnings = []
    monkeypatch.setattr(
        display_carveout.logger, "warning", lambda text, *args: warnings.append(text % args)
    )

    class _Layer(torch.nn.Module):
        pass

    monkeypatch.setattr(display_carveout, "VocabParallelEmbedding", _Layer)
    method = object.__new__(PackedBf16LmHeadMethod)
    method.tilelang = False

    model = torch.nn.Module()
    model.embed_tokens = _Layer()
    embedding = display_carveout.allocate(
        (16384, 4096), torch.bfloat16, "cuda:0", packed=True
    )
    model.lm_head = _Layer()
    with torch.device("cuda:0"):
        method.create_weights(model.lm_head, 4096, [16384], 4096, 16384, torch.bfloat16)
    assert not display_carveout.holds(model.lm_head.weight)  # 128 + 128 > 248
    model.embed_tokens.weight = torch.nn.Parameter(
        display_carveout.compact(_pack(embedding).values), requires_grad=False
    )
    del embedding
    method.process_weights_after_loading(model.lm_head)
    drafter = torch.nn.Module()
    table = display_carveout.allocate(
        (28672, 1024), torch.bfloat16, "cuda:0", optional=True, spill=True
    )
    table.fill_(3)
    drafter.markov_w1 = torch.nn.Embedding(28672, 1024, _weight=table, _freeze=True)
    drafter.markov_w1._display_carveout_required = True

    row = torch.arange(6144, device="cuda:0").to(torch.uint8)
    assert bool((model.embed_tokens.weight == row).all())
    assert bool((model.lm_head.weight == row).all())
    assert bool((drafter.markov_w1.weight == 3).all())
    assert display_carveout.total_bytes() == (248 - ordinary_mib) * mib
    # What is left is one block, and a picture fits into it.
    assert reserve.largest_free() == (256 - screen_mib - 248 + ordinary_mib) * mib
    assert reserve.largest_free() >= 4 * mib
    display_carveout.confirm_streamed_weights(model, torch.device("cuda:0"), drafter)
    if ordinary_mib:
        assert len(warnings) == 1
        assert warnings[0].startswith(f"{ordinary_mib}.0 MiB of vocabulary tables are in ordinary")
        assert f"markov_w1.weight {ordinary_mib}.0 MiB" in warnings[0]
    else:
        assert not warnings
    for carveout in list(display_carveout._carveouts):
        carveout.close()
    assert reserve.used == ([screen] if screen else [])


def test_allow_deferred_respects_required_flag_and_fails_loud_on_broken_rm(
    tables, monkeypatch
):
    """allow_deferred=True must stay off when _REQUIRED=False and still fail
    loud on non-ENOMEM RM errors when _REQUIRED=True."""
    monkeypatch.setattr(display_carveout, "_REQUIRED", False)
    monkeypatch.setattr(display_carveout, "_RM_NODE", "/nonexistent/nvidiactl")
    assert (
        display_carveout.allocate(
            (8192, 4096), torch.bfloat16, "cuda:0", allow_deferred=True
        )
        is None
    )

    monkeypatch.setattr(display_carveout, "_REQUIRED", True)
    monkeypatch.setattr(
        display_carveout,
        "_probe_carveout_capacity",
        lambda _idx: (_ for _ in ()).throw(
            OSError(errno.ENOENT, "No such file or directory")
        ),
    )
    # Even when exceeding _MAX_TOTAL_BYTES, a broken RM node fails loud.
    with pytest.raises(RuntimeError, match="display carve-out cannot hold"):
        display_carveout.allocate(
            (display_carveout._MAX_TOTAL_BYTES + (2 << 20),),
            torch.uint8,
            "cuda:0",
            allow_deferred=True,
        )
