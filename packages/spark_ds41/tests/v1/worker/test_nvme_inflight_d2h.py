# SPDX-License-Identifier: Apache-2.0
"""Tests for SparkNVMeOffloadingWorker in-flight D2H tracking and AsyncOutputSlot UVA bypass."""

from __future__ import annotations

import array
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_ds41.kv_offload import worker as nvme_worker_mod
from spark_ds41.kv_offload.spec import NVMeLoadStoreSpec
from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker
from vllm.utils.inflight_d2h import begin_inflight_d2h, has_inflight_d2h
from vllm.v1.kv_offload.base import DevicePointers, TransferResult
from vllm.v1.worker.gpu import async_utils


class _ControllableEngine:
    def __init__(self) -> None:
        self.pending: list[int] = []
        self.ready: list[TransferResult] = []
        self.fail_submit: bool = False

    def submit(self, *, job_id: int, is_store: bool, **kwargs) -> bool:
        del is_store, kwargs
        if self.fail_submit:
            return False
        self.pending.append(int(job_id))
        return True

    def finish(self, job_id: int) -> None:
        jid = int(job_id)
        if jid in self.pending:
            self.pending.remove(jid)
        self.ready.append(
            TransferResult(job_id=jid, success=True, transfer_size=4096, transfer_time=0.001)
        )

    def poll_finished(self) -> list[TransferResult]:
        out, self.ready = self.ready, []
        return out

    def wait(self, job_ids: set[int]) -> None:
        for jid in list(job_ids):
            if jid in self.pending:
                self.finish(jid)

    def close(self) -> None:
        self.pending.clear()
        self.ready.clear()


def test_nvme_store_registers_and_clears_inflight_d2h(tmp_path, monkeypatch):
    has_inflight_d2h()
    assert not has_inflight_d2h()

    kv_buf = torch.zeros((2, 4096), dtype=torch.uint8)
    kv_caches = SimpleNamespace(
        tensors=[SimpleNamespace(page_size_bytes=4096, tensor=kv_buf)]
    )
    w = SparkNVMeOffloadingWorker(
        kv_caches=kv_caches,
        ring_path=str(tmp_path / "kv.ring"),
        num_slots=4,
        boot_epoch=0x1234,
        use_native=False,
    )
    fake_eng = _ControllableEngine()
    w._engine.close()
    w._engine = fake_eng
    w._is_cuda = True
    monkeypatch.setattr(w, "_current_cuda_stream_handle", lambda: 0)

    buf = (ctypes.c_uint8 * 4096)()
    ptrs = DevicePointers(
        ptrs=array.array("Q", [ctypes.addressof(buf)]),
        sizes=array.array("Q", [4096]),
        group_block_counts=(1,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    spec = NVMeLoadStoreSpec(
        slot_ids=array.array("i", [0]),
        generations=array.array("Q", [1]),
        key_hashes=array.array("Q", [99]),
        boot_epoch=0x1234,
    )

    try:
        # Load (H2D) must not mark D2H active.
        assert w.submit_load(10, spec, ptrs)
        assert not has_inflight_d2h()
        fake_eng.finish(10)
        assert len(w.get_finished()) == 1

        # Store (D2H) marks D2H active immediately and clears as soon as engine finishes,
        # even before get_finished() is called.
        assert w.submit_store(11, ptrs, spec)
        assert has_inflight_d2h()

        fake_eng.finish(11)
        assert not has_inflight_d2h()
        done = w.get_finished()
        assert len(done) == 1 and done[0].job_id == 11 and done[0].success

        # Failed submission immediately releases its handle.
        fake_eng.fail_submit = True
        assert not w.submit_store(12, ptrs, spec)
        assert not has_inflight_d2h()
    finally:
        w.shutdown()
        assert not has_inflight_d2h()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA UVA")
def test_async_output_slot_uses_uva_when_d2h_inflight():
    has_inflight_d2h()
    slot = async_utils.AsyncOutputSlot(max_num_reqs=8, max_sampled_cols=8)
    src = torch.tensor([[101, 202], [303, 404]], dtype=torch.int64, device="cuda")

    # Idle: uses AsyncOutputSlot's pre-pinned slab (no UVA lease slot).
    idle_np = slot.copy_sampled(src)
    torch.cuda.synchronize()
    assert idle_np.tolist() == [[101, 202], [303, 404]]
    base_idle = idle_np.base
    while isinstance(base_idle, np.ndarray):
        base_idle = base_idle.base
    assert getattr(base_idle, "_slot", None) is None

    # Active bulk D2H: bypasses DMA via async_copy_to_np UVA SM write.
    handle = begin_inflight_d2h()
    try:
        active_np = slot.copy_sampled(src)
        torch.cuda.synchronize()
        assert active_np.tolist() == [[101, 202], [303, 404]]
        base_act = active_np.base
        while isinstance(base_act, np.ndarray):
            base_act = base_act.base
        assert getattr(base_act, "_slot", None) is not None
    finally:
        handle.mark_done()
        assert not has_inflight_d2h()
        _ = nvme_worker_mod
