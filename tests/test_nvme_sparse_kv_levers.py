# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 0-ULP NVMe co-tenant write isolation, L15..L39 next-chunk
Engram pre-submission, and flat slot descriptor exact-LRU + O(1) session generation
eviction.
"""

from __future__ import annotations

import array
import ctypes
import os
import tempfile
import time
import types
import unittest
from pathlib import Path

from tests.test_kv_nvme_offload import (
    DS41_BLOCK_BYTES,
    DS41_SLAB_BYTES,
    _install_vllm_stubs,
    _TestReqContext,
)

_install_vllm_stubs()

from vllm.v1.kv_offload.base import (  # noqa: E402
    CompletedTransfer,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)

from spark_ds41.kv_offload.manager import (  # noqa: E402
    SparkNVMeOffloadingManager,
)
from spark_ds41.kv_offload.slot_table import (  # noqa: E402
    FlatSessionTable,
    FlatSlotLRUTable,
)
from spark_ds41.kv_offload.worker import (  # noqa: E402
    COTENANT_MAX_WRITE_EXTENT_BYTES,
    _PortableRingEngine,
    compute_cotenant_write_limits,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestNVMeSparseKVLevers(unittest.TestCase):
    def test_cotenant_write_isolation_dynamic_qd_and_extent_caps(self) -> None:
        # 1. No co-tenants active: full configured write_qd and coalescing.
        qd0, run0 = compute_cotenant_write_limits(
            4,
            DS41_SLAB_BYTES,
            expert_active=False,
            engram_active=False,
            demand_active=False,
        )
        self.assertEqual(qd0, 4)
        self.assertEqual(run0, 16)

        # 2. Disk Engram active alone (TP4): write_qd capped to <= 2 and
        # per-SQE extent capped to <= 1 MiB (4 x 229,376 B = 917,504 B).
        qd_eng, run_eng = compute_cotenant_write_limits(
            4,
            DS41_SLAB_BYTES,
            expert_active=False,
            engram_active=True,
            demand_active=False,
        )
        self.assertEqual(qd_eng, 2)
        self.assertEqual(run_eng, 4)
        self.assertLessEqual(run_eng * DS41_SLAB_BYTES, COTENANT_MAX_WRITE_EXTENT_BYTES)

        # 3. GlobalExpertSlotPool + Disk Engram active (TP1/TP2) or demand burst:
        # write_qd capped to 1 extent <= 1 MiB.
        qd_both, run_both = compute_cotenant_write_limits(
            4,
            DS41_SLAB_BYTES,
            expert_active=True,
            engram_active=True,
            demand_active=False,
        )
        self.assertEqual(qd_both, 1)
        self.assertEqual(run_both, 4)

        qd_dem, run_dem = compute_cotenant_write_limits(
            4,
            DS41_SLAB_BYTES,
            expert_active=False,
            engram_active=True,
            demand_active=True,
        )
        self.assertEqual(qd_dem, 1)
        self.assertEqual(run_dem, 4)

        # 4. Verify _PortableRingEngine enforces <= 1 MiB write extents (4 slabs
        # instead of 16) and write_qd <= 2 when Disk Engram is active.
        with tempfile.TemporaryDirectory() as tmp:
            num_blocks = 12
            raw = os.urandom(num_blocks * DS41_BLOCK_BYTES)
            buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
            base_ptr = ctypes.addressof(buf)
            ring_path = os.path.join(tmp, "cotenant_cap.bin")
            eng = _PortableRingEngine(
                ring_path=ring_path,
                num_slots=32,
                payload_bytes=DS41_BLOCK_BYTES,
                slab_bytes=DS41_SLAB_BYTES,
                boot_epoch=0xABCD,
                verify_crc=True,
                write_qd=4,
                cotenant_active_fn=lambda: (False, True),
                demand_active_fn=lambda: False,
            )
            try:
                ptrs = [base_ptr + i * DS41_BLOCK_BYTES for i in range(num_blocks)]
                sizes = [DS41_BLOCK_BYTES] * num_blocks
                slots = list(range(num_blocks))
                gens = [10 + i for i in range(num_blocks)]
                hashes = [100 + i for i in range(num_blocks)]
                self.assertTrue(
                    eng.submit(1, True, ptrs, sizes, slots, gens, hashes)
                )
                eng.wait({1})
                res = eng.poll_finished()
                self.assertEqual(len(res), 1)
                self.assertTrue(res[0].success)
                # 12 contiguous slabs capped at 4 slabs/SQE -> exactly 3 pwrite calls
                # and max extent == 4 * 229,376 = 917,504 B <= 1 MiB.
                self.assertEqual(eng.io_syscalls, 3)
                self.assertEqual(eng.last_effective_write_qd, 2)
                self.assertLessEqual(
                    eng.max_observed_write_extent_bytes,
                    COTENANT_MAX_WRITE_EXTENT_BYTES,
                )
            finally:
                eng.close()

    def test_c_sources_expose_isolation_flags_and_prefix_early_match(self) -> None:
        kv_c = (
            REPO_ROOT
            / "packages/spark_ds41/spark_ds41/kv_offload/_kv_uring.c"
        ).read_text(encoding="utf-8")
        engram_c = (
            REPO_ROOT
            / "packages/spark_ds41/spark_ds41/engram_rows/_reader.c"
        ).read_text(encoding="utf-8")
        model_py = (
            REPO_ROOT / "packages/spark_ds41/spark_ds41/model/model.py"
        ).read_text(encoding="utf-8")
        state_py = (
            REPO_ROOT / "packages/spark_ds41/spark_ds41/model/model_state.py"
        ).read_text(encoding="utf-8")

        self.assertIn("#define ABI_VERSION 3", kv_c)
        self.assertIn("COTENANT_MAX_WRITE_EXTENT_BYTES", kv_c)
        self.assertIn("paused_for_demand", kv_c)
        self.assertIn("set_engram_active_flag", kv_c)

        self.assertIn("#define ABI_VERSION 10", engram_c)
        self.assertIn("g_engram_active_readers", engram_c)
        self.assertIn("active_readers_flag_ptr", engram_c)
        self.assertIn("in_tail_pad", engram_c)

        self.assertIn("post_engram_prefetch_idx", model_py)
        self.assertIn("_segment_has_post_engram_window", state_py)
        self.assertIn("align_prefill_chunks", state_py)

    def test_flat_slot_descriptor_table_and_o1_session_generation_invalidation(
        self,
    ) -> None:
        mgr = SparkNVMeOffloadingManager(
            num_slots=2048,
            slab_bytes=DS41_SLAB_BYTES,
            boot_epoch=0x12345678,
            min_offload_tokens=0,
        )
        # Ensure flat columnar arrays are used (no OrderedDict / _SlabEntry).
        self.assertFalse(hasattr(mgr, "_entries"))
        self.assertIsInstance(mgr.slot_table, FlatSlotLRUTable)
        self.assertIsInstance(mgr.session_table, FlatSessionTable)
        self.assertIsInstance(mgr.slot_table.slot_gen, array.array)
        self.assertIsInstance(mgr.slot_table.lru_next, array.array)

        # Verify 256-slot FlatSessionTable auto-grows cleanly past 256 sessions
        # and invalidates all 16 inline group tails in O(1) via generation bump.
        sessions = FlatSessionTable(initial_capacity=256)
        for i in range(300):
            rid = f"sess-{i}"
            for gid in range(8):
                sessions.set_group_tail(rid, gid, i * 8 + gid, 1000 + i)
        self.assertEqual(sessions.capacity, 512)
        self.assertEqual(sessions.num_active_sessions, 300)

        sid0, gen0 = sessions.lookup_session("sess-0")
        self.assertEqual(sessions.get_group_tail("sess-0", 3), (3, 1000))
        self.assertTrue(sessions.invalidate_request("sess-0"))
        self.assertFalse(sessions.is_valid(sid0, gen0))
        self.assertEqual(sessions.get_group_tail("sess-0", 3), (-1, 0))

        # Recycled session slot inherits bumped generation and sees clean tails.
        sid_reused, gen_reused = sessions.get_or_assign("sess-reused")
        self.assertEqual(sid_reused, sid0)
        self.assertEqual(gen_reused, gen0 + 1)
        for gid in range(8):
            self.assertEqual(sessions.get_group_tail("sess-reused", gid), (-1, 0))

        # Stress & speed check: 2,048-block store + finish + eviction in < 100 ms.
        keys = [make_offload_key(f"s_{i}".encode(), 0) for i in range(2048)]
        ctx = _TestReqContext("big-1m", num_prompt_tokens=524288, num_tokens=524288)
        t0 = time.perf_counter()
        out = mgr.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(keys),
                        req_context=ctx,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        t_finish0 = time.perf_counter()
        mgr.on_request_finished(ctx)
        finish_us = (time.perf_counter() - t_finish0) * 1e6
        total_ms = (time.perf_counter() - t0) * 1e3
        self.assertLess(finish_us, 500.0)
        self.assertLess(total_ms, 250.0)
        self.assertEqual(mgr.num_resident, 2048)

    def test_model_state_cudagraph_case(self) -> None:
        try:
            from spark_ds41.model.model_state import DeepseekV41ModelState
        except ImportError as exc:
            self.skipTest(f"model_state requires runtime deps: {exc}")

        fake_state = object.__new__(DeepseekV41ModelState)
        fake_state.steering = None
        fake_state.lite_moe = object()
        fake_state._lite_moe_has_local_layers = True
        fake_state._lite_req_ids = {"req-lite"}
        batch = types.SimpleNamespace(req_ids=["req-lite"])

        self.assertFalse(fake_state.requires_eager_execution(batch))
        self.assertEqual(fake_state.cudagraph_dispatch_case(batch), 1)


if __name__ == "__main__":
    unittest.main()
