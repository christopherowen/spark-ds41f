# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spark_ds41 import cluster_features
from spark_ds41.direct_io import direct_loader
from vllm.v1.worker.gpu_worker import Worker


def _make_worker(
    *,
    requested_gib: float = 101.5,
    kv_gib: float = 4.90625,
    tp_size: int = 3,
    has_speculator: bool = True,
    draft_tp: int | None = None,
) -> Worker:
    worker = Worker.__new__(Worker)
    worker.device = torch.device("cuda:0")
    worker.requested_memory = int(requested_gib * (1024**3))
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=int(kv_gib * (1024**3)) if kv_gib > 0 else None
    )
    worker.parallel_config = SimpleNamespace(tensor_parallel_size=tp_size)
    worker.speculative_config = (
        SimpleNamespace(
            method="dspark",
            draft_tensor_parallel_size=(draft_tp if draft_tp is not None else tp_size),
        )
        if has_speculator
        else None
    )
    worker._contiguous_pool_anchor = None
    worker._contiguous_pool_bytes = 0
    worker._contiguous_pool_range = (0, 0)
    return worker


def _buddyinfo_o13(o13_count: int) -> str:
    return (
        "Node 0, zone      DMA      4   4   4   4   4   4   4   4   0   0   0   0   0   0\n"
        f"Node 0, zone   Normal     10  10  10  10  10  10  10  10  10  10  10  10  10 {o13_count}\n"
    )


def _pagetypeinfo_unmov_sub(o12_count: int, o13_movable: int) -> str:
    # Each order-12 block on 64 KiB kernel is 256 MiB
    return (
        "Page block order: 13\n"
        f"Node    0, zone   Normal, type    Unmovable      0 0 0 0 0 0 0 0 0 0 0 0 {o12_count} 0\n"
        f"Node    0, zone   Normal, type      Movable      0 0 0 0 0 0 0 0 0 0 0 0 0 {o13_movable}\n"
    )


def _meminfo_avail_gib(gib: float) -> str:
    kb = int(gib * 1024 * 1024)
    return f"MemTotal:       129798656 kB\nMemAvailable:   {kb} kB\n"


def _patch_uma_64k(
    monkeypatch,
    *,
    o13_count: int = 205,
    avail_gib: float = 115.5,
    o12_unmov: int = 32,
    is_integrated: bool = True,
):
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.current_platform.is_cuda", lambda: True)
    monkeypatch.setattr(
        torch._C,
        "_accelerator_getAllocatorSettings",
        lambda: "garbage_collection_threshold:0.6",
    )
    monkeypatch.setattr("os.sysconf", lambda _name: 65536)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(is_integrated=is_integrated),
    )
    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs):
        if str(self) == "/proc/buddyinfo":
            return _buddyinfo_o13(o13_count)
        if str(self) == "/proc/meminfo":
            return _meminfo_avail_gib(avail_gib)
        if str(self) == "/proc/pagetypeinfo":
            return _pagetypeinfo_unmov_sub(o12_unmov, o13_count)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)


class _FakeBuf:
    def __getitem__(self, _idx):
        return self

    def zero_(self):
        return self


def test_preallocate_skips_when_expandable_segments_enabled(monkeypatch):
    worker = _make_worker()
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.current_platform.is_cuda", lambda: True)
    monkeypatch.setattr(
        torch._C,
        "_accelerator_getAllocatorSettings",
        lambda: "expandable_segments:True,garbage_collection_threshold:0.6",
    )
    assert worker._preallocate_contiguous_cuda_pool() == 0
    assert worker._contiguous_pool_anchor is None


def test_preallocate_skips_on_unsupported_page_size(monkeypatch):
    worker = _make_worker()
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.current_platform.is_cuda", lambda: True)
    monkeypatch.setattr(
        torch._C,
        "_accelerator_getAllocatorSettings",
        lambda: "garbage_collection_threshold:0.6",
    )
    monkeypatch.setattr("os.sysconf", lambda _name: 16384)
    assert worker._preallocate_contiguous_cuda_pool() == 0


def test_preallocate_activates_on_4k_uma_kernel(monkeypatch):
    worker = _make_worker(requested_gib=101.5, kv_gib=2.5, tp_size=4)
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.current_platform.is_cuda", lambda: True)
    monkeypatch.setattr(
        torch._C,
        "_accelerator_getAllocatorSettings",
        lambda: "garbage_collection_threshold:0.6",
    )
    monkeypatch.setattr("os.sysconf", lambda _name: 4096)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(is_integrated=True),
    )
    buddy_4k = "Node 0, zone Normal 0 0 0 0 0 0 0 0 0 500 500 500 500 3000\n"
    pti_4k = (
        "Page block order: 9\n"
        "Node 0, zone Normal, type Unmovable 0 0 0 0 0 0 0 1024 512 0 0 0 0 0\n"
    )
    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs):
        if str(self) == "/proc/buddyinfo":
            return buddy_4k
        if str(self) == "/proc/meminfo":
            return _meminfo_avail_gib(117.0)
        if str(self) == "/proc/pagetypeinfo":
            return pti_4k
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    alloc_sizes: list[int] = []
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: (alloc_sizes.append(int(shape[0])) or _FakeBuf())
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.torch.accelerator.empty_cache", lambda: None)
    try:
        got = worker._preallocate_contiguous_cuda_pool()
        assert got == int(4.0 * (1024**3))
        assert worker._contiguous_pool_max_bytes == int(99.0 * (1024**3))
        assert alloc_sizes == [int(1.0 * (1024**3)), int(4.0 * (1024**3)), 2 * 1024 * 1024]
        assert direct_loader._PREALLOCATED_CUDA_POOL_BYTES == int(4.0 * (1024**3))
        assert direct_loader._PREALLOCATED_CUDA_POOL_FRONT_CLEAN is True
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_preallocate_skips_on_discrete_gpu_64k_host(monkeypatch):
    worker = _make_worker()
    _patch_uma_64k(monkeypatch, is_integrated=False)
    assert worker._preallocate_contiguous_cuda_pool() == 0
    assert worker._contiguous_pool_anchor is None


def test_preallocate_skips_when_order13_low(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6")
    monkeypatch.setattr(
        torch.cuda.memory, "_set_allocator_settings", lambda _s: None, raising=False
    )
    worker = _make_worker()
    worker.vllm_config = SimpleNamespace()
    _patch_uma_64k(monkeypatch, o13_count=20, avail_gib=118.0, o12_unmov=4)
    monkeypatch.setattr(worker, "_is_uvm_memory_saver_loaded", lambda: True)
    assert worker._configure_allocator_before_cuda_init() is False
    assert worker._preallocate_contiguous_cuda_pool() == 0
    assert (
        torch.cuda.is_available() is False
        or "expandable_segments" not in __import__("os").environ["PYTORCH_CUDA_ALLOC_CONF"]
    )


def test_allocator_fallback_engages_only_without_uvm_memory_saver(monkeypatch):
    import os

    applied_settings: list[str] = []
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6")
    monkeypatch.setattr(
        torch.cuda.memory,
        "_set_allocator_settings",
        lambda s: applied_settings.append(str(s)),
        raising=False,
    )
    worker = _make_worker()
    worker.vllm_config = SimpleNamespace()
    _patch_uma_64k(monkeypatch, o13_count=0, avail_gib=118.0, o12_unmov=4)
    monkeypatch.setattr(worker, "_is_uvm_memory_saver_loaded", lambda: True)
    assert worker._configure_allocator_before_cuda_init() is False
    assert worker._preallocate_contiguous_cuda_pool() == 0
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "garbage_collection_threshold:0.6"
    assert applied_settings == []

    monkeypatch.setattr(worker, "_is_uvm_memory_saver_loaded", lambda: False)
    assert worker._configure_allocator_before_cuda_init() is True
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"].startswith("expandable_segments:True,")


def test_preallocate_excludes_kv_and_soaks_unmovable_sub_o13(monkeypatch):
    worker = _make_worker(requested_gib=101.5, kv_gib=4.90625, tp_size=3)
    _patch_uma_64k(monkeypatch, o13_count=205, avail_gib=115.5, o12_unmov=32)

    alloc_sizes: list[int] = []
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: (alloc_sizes.append(int(shape[0])) or _FakeBuf())
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.torch.accelerator.empty_cache", lambda: None)
    try:
        got = worker._preallocate_contiguous_cuda_pool()
        expected_pool = int(4.0 * (1024**3))
        expected_soak = int(8.0 * (1024**3))
        assert got == expected_pool
        assert worker._contiguous_pool_max_bytes == int(96.5 * (1024**3))
        assert alloc_sizes == [expected_soak, expected_pool, 2 * 1024 * 1024]
        assert worker._contiguous_pool_anchor is not None
        assert direct_loader._PREALLOCATED_CUDA_POOL_BYTES == expected_pool
        assert direct_loader._PREALLOCATED_CUDA_POOL_FRONT_CLEAN is True
        assert direct_loader._PREALLOCATED_CUDA_POOL_RESIZE_CB is not None
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_preallocate_caps_soak_and_marks_front_dirty_when_unmov_large(monkeypatch):
    worker = _make_worker(requested_gib=101.5, kv_gib=4.90625, tp_size=3)
    _patch_uma_64k(monkeypatch, o13_count=190, avail_gib=21.0, o12_unmov=60)

    alloc_sizes: list[int] = []
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: (alloc_sizes.append(int(shape[0])) or _FakeBuf())
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.torch.accelerator.empty_cache", lambda: None)
    try:
        got = worker._preallocate_contiguous_cuda_pool()
        assert got == int(4.0 * (1024**3))
        assert alloc_sizes[0] == int(9.0 * (1024**3))
        assert direct_loader._PREALLOCATED_CUDA_POOL_FRONT_CLEAN is False
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_resize_keeps_bootstrap_on_exact_fit_and_grows_for_tp3(monkeypatch):
    worker = _make_worker(requested_gib=101.5, kv_gib=4.90625, tp_size=3, has_speculator=False)
    _patch_uma_64k(monkeypatch, o13_count=205, avail_gib=115.5, o12_unmov=16)

    alloc_sizes: list[int] = []
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: (alloc_sizes.append(int(shape[0])) or _FakeBuf())
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.torch.accelerator.empty_cache", lambda: None)
    try:
        assert worker._preallocate_contiguous_cuda_pool() == int(4.0 * (1024**3))
        before_calls = len(alloc_sizes)
        # 1.2 GiB model + 1.5 GiB ws + 1.0 GiB other = 3.7 -> 4.0 GiB exact fit on bootstrap
        final_bytes, clean = worker._resize_contiguous_cuda_pool_for_model(
            int(1.2 * (1024**3)), max_moe_bytes=0
        )
        assert final_bytes == int(4.0 * (1024**3))
        assert clean is True
        assert len(alloc_sizes) == before_calls

        worker_tp3 = _make_worker(requested_gib=101.5, kv_gib=4.90625, tp_size=3, has_speculator=True)
        assert worker_tp3._preallocate_contiguous_cuda_pool() == int(4.0 * (1024**3))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)
        # TP3: 92.86 GiB weights + 2.3 GiB max_moe + 2.67 GiB draft -> clamped to 96.5 GiB ceiling
        tp3_bytes, tp3_clean = worker_tp3._resize_contiguous_cuda_pool_for_model(
            int(92.86 * (1024**3)), max_moe_bytes=int(2.3 * (1024**3))
        )
        assert tp3_bytes == int(96.5 * (1024**3))
        assert tp3_clean is True
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


@pytest.mark.parametrize(
    ("tp_size", "kv_gib", "weights_gib", "max_moe_gib", "has_spec", "expected_initial_gib", "expected_final_gib"),
    [
        # TP1 (EXPERT_SLOTS=96): 10.1 GiB + 1.5 ws + 8.0 draft(tp1) = 19.6 -> 20.0 GiB
        (1, 8.0, 10.1, 0.0, True, 93.5, 20.0),
        # TP2 (EXPERT_SLOTS=240): 10.1 GiB + 1.5 ws + 4.0 draft(tp2) = 15.6 -> 16.0 GiB
        (2, 8.0, 10.1, 0.0, True, 93.5, 16.0),
        # TP4: 70.5 GiB + 1.7 moe + 2.0 draft(tp4) = 74.2 -> 74.5 GiB (saves 10.5 GiB)
        (4, 16.5, 70.5, 1.7, True, 85.0, 74.5),
        # TP5: 58.5 GiB + 1.5 ws + 1.6 draft(tp5) = 61.6 -> 62.0 GiB (saves 15.5 GiB)
        (5, 24.0, 58.5, 1.4, True, 77.5, 62.0),
        # TP6 (device Engram): 81.0 GiB + 1.5 ws + 1.33 draft(tp6) = 83.83 -> 84.0 GiB
        (6, 13.0, 81.0, 1.2, True, 88.5, 84.0),
        # TP7 (device Engram): 70.0 GiB + 1.5 ws + 1.14 draft(tp7) = 72.64 -> 73.0 GiB
        (7, 16.0, 70.0, 1.0, True, 85.5, 73.0),
        # TP8 (device Engram): 61.5 GiB + 1.5 ws + 1.0 draft(tp8) = 64.0 -> 64.0 GiB
        (8, 25.5, 61.5, 0.9, True, 76.0, 64.0),
        # Small 14 GiB model without speculator: 14.0 + 1.5 + 1.0 = 16.5 GiB
        (1, 8.0, 14.0, 0.5, False, 93.5, 16.5),
    ],
)
def test_resize_shrinks_pool_universally_across_all_shapes(
    monkeypatch,
    tp_size,
    kv_gib,
    weights_gib,
    max_moe_gib,
    has_spec,
    expected_initial_gib,
    expected_final_gib,
):
    worker = _make_worker(
        requested_gib=101.5, kv_gib=kv_gib, tp_size=tp_size, has_speculator=has_spec
    )
    _patch_uma_64k(monkeypatch, o13_count=205, avail_gib=115.5, o12_unmov=16)

    alloc_sizes: list[int] = []
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: (alloc_sizes.append(int(shape[0])) or _FakeBuf())
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.torch.accelerator.empty_cache", lambda: None)
    # Simulate 4 GiB bootstrap segment releasing cleanly down to 0 reserved
    reserved_seq = iter([int(4.0 * (1024**3)), 0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: next(reserved_seq, 0))
    try:
        got_init = worker._preallocate_contiguous_cuda_pool()
        assert got_init == int(4.0 * (1024**3))
        assert worker._contiguous_pool_max_bytes == int(expected_initial_gib * (1024**3))
        final_bytes, clean = worker._resize_contiguous_cuda_pool_for_model(
            int(weights_gib * (1024**3)), max_moe_bytes=int(max_moe_gib * (1024**3))
        )
        assert final_bytes == int(expected_final_gib * (1024**3))
        assert clean is True
        assert direct_loader._PREALLOCATED_CUDA_POOL_BYTES == final_bytes
        assert direct_loader._PREALLOCATED_CUDA_POOL_RESIZE_CB is None
        # Second call (e.g. draft model load) is a no-op
        assert worker._resize_contiguous_cuda_pool_for_model(int(2.5 * (1024**3))) == (
            final_bytes,
            True,
        )
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_resize_falls_back_gracefully_if_external_tensor_pins_scratch(monkeypatch):
    worker = _make_worker(requested_gib=101.5, kv_gib=16.5, tp_size=4, has_speculator=False)
    _patch_uma_64k(monkeypatch, o13_count=205, avail_gib=115.5, o12_unmov=8)

    monkeypatch.setattr(torch, "empty", lambda shape, **kw: _FakeBuf())
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.torch.accelerator.empty_cache", lambda: None)
    # Simulate an external CUDA allocation keeping the 4 GiB bootstrap segment pinned across empty_cache()
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda _dev=None: int(4.0 * (1024**3))
    )
    try:
        assert worker._preallocate_contiguous_cuda_pool() == int(4.0 * (1024**3))
        final_bytes, clean = worker._resize_contiguous_cuda_pool_for_model(
            int(0.4 * (1024**3)), max_moe_bytes=0
        )
        assert final_bytes == int(4.0 * (1024**3))
        assert clean is True
        assert worker._contiguous_pool_anchor is not None
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_evacuate_and_restore_preserves_cuda_tensors_and_aliases():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    worker = _make_worker()
    torch.cuda.empty_cache()
    # Allocate a real 64 MiB CUDA pool and place a tensor + aliased view inside it
    pool = torch.empty((64 * 1024**2,), dtype=torch.uint8, device="cuda:0")
    pool_ptr = int(pool.data_ptr())
    pool_end = pool_ptr + 64 * 1024**2
    del pool
    anchor = torch.empty((2 * 1024**2,), dtype=torch.uint8, device="cuda:0")
    worker._contiguous_pool_anchor = anchor
    worker._contiguous_pool_range = (pool_ptr, pool_end)

    base = torch.arange(2048 * 256, dtype=torch.float32, device="cuda:0").reshape(2048, 256)
    view = base[10:20, :32]
    assert pool_ptr <= int(base.untyped_storage().data_ptr()) < pool_end
    expected_base = base.cpu().clone()
    expected_view = view.cpu().clone()

    evac_bytes, groups, snapshots = worker._evacuate_tensors_in_pool_range(pool_ptr, pool_end)
    try:
        assert evac_bytes >= base.element_size() * base.numel()
        assert base.numel() == 0
        assert view.numel() == 0
        # Anchor must NOT be evacuated
        assert anchor.numel() == 2 * 1024**2
    finally:
        worker._restore_evacuated_tensors(groups, snapshots)

    assert torch.equal(base.cpu(), expected_base)
    assert torch.equal(view.cpu(), expected_view)
    assert base.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()
    del base, view, anchor
    torch.cuda.empty_cache()


def test_bind_weight_arena_invokes_resize_cb_and_skips_sponge(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Parameter(
                torch.empty((1024, 1024), dtype=torch.float32, device="cuda")
            )
            self.experts_w = torch.nn.Parameter(
                torch.empty((1024, 1024), dtype=torch.float32, device="cuda")
            )

    model = TinyModel()
    resize_calls: list[tuple[int, int]] = []

    def fake_resize(total_bytes: int, max_moe_bytes: int):
        resize_calls.append((total_bytes, max_moe_bytes))
        direct_loader.set_preallocated_cuda_pool_bytes(64 * 1024**2, front_clean=True)
        return 64 * 1024**2, True

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 64 * 1024**2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 2 * 1024**2)
    direct_loader.set_preallocated_cuda_pool_bytes(
        128 * 1024**2, front_clean=True, resize_cb=fake_resize
    )
    sponge_called = False

    def fail_sponge(*args, **kwargs):
        nonlocal sponge_called
        sponge_called = True
        return []

    monkeypatch.setattr(direct_loader, "_allocate_order13_sponge", fail_sponge)
    try:
        arena = direct_loader.bind_weight_arena(
            model,
            device=torch.device("cuda:0"),
            sponge_min_model_bytes=1024,
        )
        assert arena is not None
        assert not sponge_called
        assert len(resize_calls) == 1
        assert resize_calls[0][0] == 8 * 1024**2
        assert direct_loader._PREALLOCATED_CUDA_POOL_RESIZE_CB is None
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_allocate_soaked_pool_anchors_inside_pool_with_prior_cached_free():
    """Even when >512 MiB of stale cached-free memory exists before pool
    allocation (e.g. PP1 speculator/runner init), empty_cache() clears it so
    the 2 MiB anchor always lands inside [pool_ptr, pool_end) and keeps the
    pool pinned across subsequent empty_cache() calls."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    worker = _make_worker(requested_gib=101.5, kv_gib=24.0, tp_size=2)
    worker.device = torch.device("cuda:0")
    worker._contiguous_pool_max_bytes = 256 * 1024**2
    worker._contiguous_pool_finalized = False
    worker._contiguous_pool_front_clean = True

    stale = [torch.empty((4 * 1024**2,), dtype=torch.uint8, device="cuda:0") for _ in range(150)]
    del stale
    assert torch.cuda.memory_reserved("cuda:0") >= 512 * 1024**2

    pool_bytes = 256 * 1024**2
    try:
        worker._allocate_soaked_contiguous_pool(pool_bytes)
        pool_ptr, pool_end = worker._contiguous_pool_range
        anchor = worker._contiguous_pool_anchor
        assert anchor is not None
        assert pool_ptr <= int(anchor.data_ptr()) < pool_end
        torch.cuda.empty_cache()
        assert torch.cuda.memory_reserved("cuda:0") >= pool_bytes
    finally:
        worker._release_contiguous_cuda_pool()
        torch.cuda.empty_cache()


def test_bind_weight_arena_releases_pool_atomically_on_fallback(monkeypatch):
    """If cached_free_bytes < total_bytes and bind_weight_arena falls back to
    the buddy sponge, release_cb must run BEFORE sponge allocation so the
    pre-allocated pool and buddy sponge/arena are never double-held."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Parameter(
                torch.empty((1024, 1024), dtype=torch.float32, device="cuda")
            )

    model = TinyModel()
    events: list[str] = []

    def fake_release():
        events.append("release")
        direct_loader.set_preallocated_cuda_pool_bytes(0)

    def fake_sponge(*args, **kwargs):
        events.append("sponge")
        assert direct_loader._PREALLOCATED_CUDA_POOL_BYTES == 0
        return []

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 2 * 1024**2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 1 * 1024**2)
    monkeypatch.setattr(direct_loader, "_allocate_order13_sponge", fake_sponge)
    direct_loader.set_preallocated_cuda_pool_bytes(
        64 * 1024**2, front_clean=True, release_cb=fake_release
    )
    try:
        arena = direct_loader.bind_weight_arena(
            model,
            device=torch.device("cuda:0"),
            sponge_min_model_bytes=1024,
        )
        assert arena is not None
        assert events == ["release", "sponge"]
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_resize_does_not_keep_pool_when_cached_free_below_model_bytes(monkeypatch):
    """Fast-keep path must not report Keeping when cached_free_bytes < model_bytes."""
    worker = _make_worker(requested_gib=101.5, kv_gib=24.0, tp_size=2)
    old_bytes = 77 * 1024**3 + 512 * 1024**2
    model_bytes = 70 * 1024**3
    worker._contiguous_pool_bytes = old_bytes
    worker._contiguous_pool_max_bytes = old_bytes
    worker._contiguous_pool_finalized = False
    worker._contiguous_pool_front_clean = True
    worker._contiguous_pool_range = (0, 0)

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 1024**3)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 512 * 1024**2)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    realloc_calls: list[int] = []

    def fake_alloc(desired_bytes: int):
        realloc_calls.append(desired_bytes)
        worker._contiguous_pool_bytes = desired_bytes
        worker._contiguous_pool_front_clean = True
        return 0, 0, 114 * 1024**3, True

    monkeypatch.setattr(worker, "_allocate_soaked_contiguous_pool", fake_alloc)
    try:
        new_bytes, _ = worker._resize_contiguous_cuda_pool_for_model(model_bytes, 0)
        assert len(realloc_calls) == 1
        assert new_bytes == realloc_calls[0]
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_hot_tier_reservation_places_drafter_ahead_of_target_moe():
    """Inside a pre-allocated contiguous pool, target dense arena lands past the
    front Unmovable guard, and trim_held_weight_arena_sponges opens the reserved
    low-offset Order-13 hot-tier window so the drafter lands ahead of target MoE."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )

    class _FakeMoEMethod(FusedMoEMethodBase):
        moe = None

        def create_weights(self, *a, **kw):
            pass

        def apply(self, *a, **kw):
            pass

        def get_fused_moe_quant_config(self, *a, **kw):
            return None

    class _FakeMoELayer(torch.nn.Module):
        def __init__(self, mib: int):
            super().__init__()
            self.quant_method = _FakeMoEMethod.__new__(_FakeMoEMethod)
            self.w13 = torch.nn.Parameter(
                torch.empty((mib * 1024 * 256,), dtype=torch.float32, device="cuda:0")
            )
            self.w2 = torch.nn.Parameter(
                torch.empty((mib * 1024 * 128,), dtype=torch.float32, device="cuda:0")
            )

    class _FakeTarget(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Parameter(
                torch.empty((16 * 1024 * 256,), dtype=torch.float32, device="cuda:0")
            )
            self.moe0 = _FakeMoELayer(32)
            self.moe1 = _FakeMoELayer(32)

    class _FakeDrafter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Parameter(
                torch.empty((16 * 1024 * 256,), dtype=torch.float32, device="cuda:0")
            )

    worker = _make_worker(requested_gib=4.0, kv_gib=0.0, tp_size=3)
    worker.device = torch.device("cuda:0")
    pool_bytes = int(1.5 * (1024**3))
    try:
        worker._allocate_soaked_contiguous_pool(pool_bytes)
        pool_ptr, pool_end = worker._contiguous_pool_range
        direct_loader.set_preallocated_cuda_pool_bytes(
            pool_bytes,
            front_clean=False,
            pool_range=(pool_ptr, pool_end),
        )
        with direct_loader.hold_weight_arena_sponge(worker.device):
            target = _FakeTarget()
            t_arena = direct_loader.bind_weight_arena(
                target,
                device=worker.device,
                sponge_min_model_bytes=1024,
                retain_sponge=True,
            )
            assert t_arena is not None
            assert hasattr(target, "_direct_pool_front_guard")
            assert hasattr(target, "_direct_hot_tier_guard")
            assert direct_loader.defer_weight_arena_sponge_release(target) is True

            direct_loader.trim_held_weight_arena_sponges(worker.device)
            assert not hasattr(target, "_direct_hot_tier_guard")

            drafter = _FakeDrafter()
            d_arena = direct_loader.bind_weight_arena(
                drafter,
                device=worker.device,
                sponge_min_model_bytes=1024,
                retain_sponge=True,
            )
            assert d_arena is not None

        t_arena_ptr = int(t_arena.data_ptr())
        d_arena_ptr = int(d_arena.data_ptr())
        t_moe0_ptr = int(target.moe0.w13.untyped_storage().data_ptr())
        assert pool_ptr + (250 << 20) <= t_arena_ptr < d_arena_ptr < t_moe0_ptr < pool_end
        del target, drafter, t_arena, d_arena
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)
        worker._release_contiguous_cuda_pool()
        torch.cuda.empty_cache()


def test_preallocate_skips_under_expert_offload_without_expandable_segments(monkeypatch):
    """Expert-offloaded shapes (TP1/TP2) keep routed MoE weights in host-pinned
    slot cache rather than PyTorch's caching allocator. Skipping the monolithic
    contiguous CUDA pool avoids pinning multi-GiB unreturnable slack in Segment #1
    (and rank-0/rank-1 asymmetry) while keeping native cudaMalloc (no
    expandable_segments fallback) so direct_loader's buddy hugepage sponge places
    target and draft weights into exact-fit contiguous blocks."""
    import os

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6")

    def offloading(**settings):
        return SimpleNamespace(
            additional_config={"expert_offload": {"slots": "auto", **settings}}
        )

    worker_tp1 = _make_worker(requested_gib=20.0, kv_gib=3.0, tp_size=1, has_speculator=True)
    worker_tp1.vllm_config = offloading(offload_dspark=True)
    _patch_uma_64k(monkeypatch, o13_count=205, avail_gib=116.5, o12_unmov=1)
    monkeypatch.setattr(worker_tp1, "_is_uvm_memory_saver_loaded", lambda: True)
    alloc_sizes: list[int] = []
    monkeypatch.setattr(
        torch, "empty", lambda shape, **kw: (alloc_sizes.append(int(shape[0])) or _FakeBuf())
    )
    monkeypatch.setattr("vllm.v1.worker.gpu_worker.torch.accelerator.empty_cache", lambda: None)
    try:
        assert worker_tp1._configure_allocator_before_cuda_init() is False
        assert worker_tp1._preallocate_contiguous_cuda_pool() == 0
        assert worker_tp1._contiguous_pool_anchor is None
        assert direct_loader._PREALLOCATED_CUDA_POOL_BYTES == 0
        assert alloc_sizes == []
        assert "expandable_segments" not in os.environ["PYTORCH_CUDA_ALLOC_CONF"]

        # TP2 (resident DSpark, offloaded target MoE) also skips cleanly without expandable_segments.
        worker_tp2 = _make_worker(requested_gib=16.0, kv_gib=3.0, tp_size=2, has_speculator=True)
        worker_tp2.vllm_config = offloading()
        monkeypatch.setattr(worker_tp2, "_is_uvm_memory_saver_loaded", lambda: True)
        assert worker_tp2._preallocate_contiguous_cuda_pool() == 0
        assert worker_tp2._contiguous_pool_anchor is None
        assert direct_loader._PREALLOCATED_CUDA_POOL_BYTES == 0
        assert alloc_sizes == []
        assert "expandable_segments" not in os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)


def test_release_held_buddy_sponges_and_offload_front_guard_cleanup(monkeypatch):
    """Held buddy sponges must release before GlobalExpertSlotPool allocates pinned
    host slots while preserving _direct_hot_tier_guard, and _direct_pool_front_guard
    must release on hold_weight_arena_sponge exit when expert offload is active."""
    from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool

    meta = ExpertPackMeta(
        num_experts=384,
        hidden=5120,
        intermediate=1536,
        block_N=64,
        n_blocks_13=48,
        k_full_13=40,
        k_blocks_13=40,
        tail_13=0,
        n_blocks_2=80,
        k_full_2=12,
        k_blocks_2=12,
        tail_2=0,
        w13_tiles_slot_bytes=8 << 20,
        w13_codes_slot_bytes=1 << 20,
        w13_tails_slot_bytes=0,
        w13_base_slot_bytes=4096,
        w13_meta_aligned_bytes=4096,
        w2_tiles_slot_bytes=8 << 20,
        w2_codes_slot_bytes=1 << 20,
        w2_tails_slot_bytes=0,
        w2_base_slot_bytes=4096,
        w2_meta_aligned_bytes=4096,
    )
    pool = GlobalExpertSlotPool(meta, total_slots=100, allocate_on_init=False)
    GlobalExpertSlotPool.set_active_pool(pool)
    monkeypatch.setattr(
        cluster_features,
        "_CONFIGURED_EXPERT_OFFLOAD",
        cluster_features.ExpertOffloadConfig(slots=-1),
    )
    try:
        est = direct_loader._pending_offload_pool_bytes()
        assert est > (100 * (18 << 20))

        model = torch.nn.Linear(4, 4)
        model._direct_buddy_sponge = [torch.zeros(16)]
        model._direct_buddy_sponge_target_bsz = 512 << 20
        model._direct_hot_tier_guard = torch.zeros(16)
        model._direct_pool_front_guard = torch.zeros(16)

        with direct_loader.hold_weight_arena_sponge(torch.device("cpu")):
            assert direct_loader.defer_weight_arena_sponge_release(model) is True
            direct_loader.release_held_buddy_sponges(torch.device("cpu"))
            assert not hasattr(model, "_direct_buddy_sponge")
            assert hasattr(model, "_direct_hot_tier_guard")
            assert hasattr(model, "_direct_pool_front_guard")

        assert not hasattr(model, "_direct_hot_tier_guard")
        assert not hasattr(model, "_direct_pool_front_guard")
    finally:
        GlobalExpertSlotPool.set_active_pool(None)


def test_layer_blocks_keep_layers_whole_and_in_order():
    arena = {i: (10, []) for i in range(9)}
    moe = {100 + i: (90, []) for i in range(7)}
    layer_of = {0: None, 8: "model.layers.99"} | {i: f"model.layers.{i}" for i in range(1, 8)}
    layer_of |= {100 + i: f"model.layers.{i + 1}" for i in range(6)} | {106: None}
    rest, blocks = direct_loader._split_into_layer_blocks(arena, moe, layer_of, 4)
    # A layer without experts (7, 99) and what belongs to no layer stay outside.
    assert (list(rest[0]), list(rest[1])) == ([0, 7, 8], [106])
    assert [(list(a), list(m)) for a, m in blocks] == [
        ([1, 2, 3, 4], [100, 101, 102, 103]),
        ([5, 6], [104, 105]),
    ]
    assert direct_loader._layer_prefix("model.layers.12.mlp.gate.weight") == "model.layers.12"
    assert direct_loader._layer_prefix("lm_head.weight") is None


def test_dense_weights_lie_in_front_of_their_layers_experts(monkeypatch):
    """In the pre-allocated pool the target's layers lie one block after the other,
    dense weights first, and keep their values."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )

    class _MoEMethod(FusedMoEMethodBase):
        moe = None

        def create_weights(self, *a, **kw):
            pass

        def apply(self, *a, **kw):
            pass

        def get_fused_moe_quant_config(self, *a, **kw):
            return None

    def weight(mib: float) -> torch.nn.Parameter:
        return torch.nn.Parameter(
            torch.zeros(int(mib * 2**20), dtype=torch.uint8, device="cuda:0"),
            requires_grad=False,
        )

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention, self.norm = weight(4), weight(0.01)
            self.experts = torch.nn.Module()
            self.experts.quant_method = _MoEMethod.__new__(_MoEMethod)
            self.experts.w13, self.experts.w2 = weight(24), weight(12)

    class _Target(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(_Layer() for _ in range(5))
            self.head = weight(8)

    split = direct_loader._split_into_layer_blocks
    monkeypatch.setattr(
        direct_loader, "_split_into_layer_blocks", lambda a, m, of: split(a, m, of, 2)
    )
    worker = _make_worker(requested_gib=4.0, kv_gib=0.0, tp_size=3)
    worker.device = torch.device("cuda:0")
    pool_bytes = int(1.5 * (1024**3))
    try:
        worker._allocate_soaked_contiguous_pool(pool_bytes)
        pool_ptr, pool_end = worker._contiguous_pool_range
        direct_loader.set_preallocated_cuda_pool_bytes(
            pool_bytes, front_clean=False, pool_range=(pool_ptr, pool_end)
        )
        target = _Target()
        for i, layer in enumerate(target.layers):
            layer.norm.data.fill_(i + 1)
        with direct_loader.hold_weight_arena_sponge(worker.device):
            arena = direct_loader.bind_weight_arena(
                target, device=worker.device, sponge_min_model_bytes=1024, retain_sponge=True
            )
        layout = direct_loader.layer_layout(target)
        parts = [layout[f"layers.{i}"][kind] for i in (0, 1) for kind in ("dense",)]
        parts += [layout[f"layers.{i}"]["experts"] for i in (0, 1)]
        parts += [layout["layers.2"]["dense"], layout["layers.3"]["dense"]]
        parts += [layout["layers.2"]["experts"], layout["layers.3"]["experts"]]
        parts += [layout["layers.4"]["dense"], layout["layers.4"]["experts"]]
        assert int(arena.data_ptr()) == int(target.head.data_ptr()) < parts[0][0]
        assert all(a[1] <= b[0] for a, b in zip(parts, parts[1:])), parts
        assert pool_ptr <= parts[0][0] and parts[-1][1] <= pool_end
        for i, layer in enumerate(target.layers):
            assert layer.attention._direct_arena_backed
            assert layer.norm.eq(i + 1).all() and layer.norm.numel() == int(0.01 * 2**20)
        del target, arena
    finally:
        direct_loader.set_preallocated_cuda_pool_bytes(0)
        worker._release_contiguous_cuda_pool()
        torch.cuda.empty_cache()
