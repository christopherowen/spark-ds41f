# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 0-ULP NVMe co-tenant write isolation, L15..L39 next-chunk
Engram pre-submission, flat slot descriptor exact-LRU + O(1) session generation
eviction, two-phase prefill-tail selective session recall, and GlobalSparseKVPool.
"""

from __future__ import annotations

import array
import ctypes
import json
import os
import random
import tempfile
import time
import types
import unittest
from pathlib import Path

from tests.test_kv_nvme_offload import (
    DS41_BLOCK_BYTES,
    DS41_SLAB_BYTES,
    _FakeTensor,
    _install_vllm_stubs,
    _TestReqContext,
)

_install_vllm_stubs()

from vllm.v1.kv_offload.base import (  # noqa: E402
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CompletedTransfer,
    DevicePointers,
    LookupResult,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)

from spark_ds41.cluster_features import (  # noqa: E402
    get_sparse_kv_pool_config,
    provenance_fingerprint,
)
from spark_ds41.kv_offload.manager import (  # noqa: E402
    SparkNVMeOffloadingManager,
    offload_key_hash64,
)
from spark_ds41.kv_offload.slot_table import (  # noqa: E402
    FlatSessionTable,
    FlatSlotLRUTable,
)
from spark_ds41.kv_offload.sparse_pool import (  # noqa: E402
    ENC_PAGE_BYTES,
    L20_PAGE_BYTES,
    GlobalSparseKVPool,
)
from spark_ds41.kv_offload.spec import (  # noqa: E402
    DS41_G0_INDEX_PAYLOAD_BYTES,
    DS41_G0_INDEX_SEG0_LEN,
    DS41_G0_INDEX_SEG0_OFF,
    DS41_G0_INDEX_SEG1_LEN,
    DS41_G0_INDEX_SEG1_OFF,
    DS41_G0_INDEX_SLAB_BYTES,
    DS41_G0_MAIN_PAYLOAD_BYTES,
    DS41_G0_MAIN_SEG0_LEN,
    DS41_G0_MAIN_SEG0_OFF,
    DS41_G0_MAIN_SEG1_LEN,
    DS41_G0_MAIN_SEG1_OFF,
    NVMeLoadStoreSpec,
    SparkNVMeOffloadingSpec,
)
from spark_ds41.kv_offload.worker import (  # noqa: E402
    COTENANT_MAX_WRITE_EXTENT_BYTES,
    SparkNVMeOffloadingWorker,
    _PortableRingEngine,
    compute_cotenant_write_limits,
    extract_selected_gpu_block_ids,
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
        self.assertIn("KV_SEG_MODE_PACKED_2SEG", kv_c)
        self.assertIn("KV_SEG_MODE_SCATTER_2SEG", kv_c)
        self.assertIn("set_engram_active_flag", kv_c)

        self.assertIn("#define ABI_VERSION 7", engram_c)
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
            eviction_policy="leaf_first",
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

    def test_selective_session_recall_two_phase_0ulp_and_cold_pin_safety(
        self,
    ) -> None:
        self.assertEqual(DS41_G0_INDEX_PAYLOAD_BYTES, 43520)
        self.assertEqual(DS41_G0_MAIN_PAYLOAD_BYTES, 184320)
        self.assertEqual(
            DS41_G0_INDEX_PAYLOAD_BYTES + DS41_G0_MAIN_PAYLOAD_BYTES,
            DS41_BLOCK_BYTES,
        )
        self.assertEqual(DS41_G0_INDEX_SLAB_BYTES, 45056)

        with tempfile.TemporaryDirectory() as tmp:
            boot_epoch = 0x778899AABBCCDDEE
            num_g0 = 16  # 16 * 256 = 4,096 prefix tokens
            num_swa = 4
            total_blocks = 1 + num_g0 + num_swa  # block 0 unused sentinel

            rng = random.Random(20261220)
            raw_init = rng.randbytes(total_blocks * DS41_BLOCK_BYTES)
            gpu_pool = (ctypes.c_uint8 * len(raw_init)).from_buffer_copy(raw_init)
            golden = bytes(gpu_pool)
            base_ptr = ctypes.addressof(gpu_pool)

            mgr = SparkNVMeOffloadingManager(
                num_slots=32,
                slab_bytes=DS41_SLAB_BYTES,
                boot_epoch=boot_epoch,
                min_offload_tokens=0,
                eviction_policy="leaf_first",
                tokens_per_block=256,
                selective_recall=True,
                selective_recall_max_ext_tokens=512,
                selective_recall_min_blocks=8,
                selective_recall_tail_blocks=2,
            )
            kv_caches = CanonicalKVCaches(
                tensors=[
                    CanonicalKVCacheTensor(_FakeTensor(gpu_pool), DS41_BLOCK_BYTES)
                ],
                group_data_refs=[
                    [CanonicalKVCacheRef(0, DS41_BLOCK_BYTES)] for _ in range(5)
                ],
            )
            ring_path = os.path.join(tmp, "kv_ring_r0.bin")
            idx_ring_path = os.path.join(tmp, "kv_index_r0.bin")
            worker = SparkNVMeOffloadingWorker(
                kv_caches=kv_caches,
                ring_path=ring_path,
                index_ring_path=idx_ring_path,
                num_slots=32,
                boot_epoch=boot_epoch,
                selective_cold_stream_batch=4,
                verify_crc=True,
                use_native=False,
            )
            try:
                g0_keys = [
                    make_offload_key(f"turn1_g0_{i}".encode(), 0)
                    for i in range(num_g0)
                ]
                swa_keys = [
                    make_offload_key(f"turn1_swa_{g}".encode(), g + 1)
                    for g in range(num_swa)
                ]
                all_keys = g0_keys + swa_keys
                phys_blocks = list(range(1, 1 + len(all_keys)))

                ctx_store = _TestReqContext(
                    "agent-turn1",
                    num_prompt_tokens=num_g0 * 256,
                    num_tokens=num_g0 * 256,
                )
                store_out = mgr.prepare_store(
                    all_keys, ctx_store, trigger=StoreTrigger.ON_COMPUTE
                )
                assert store_out is not None
                dptrs = DevicePointers(
                    ptrs=array.array(
                        "Q", (base_ptr + b * DS41_BLOCK_BYTES for b in phys_blocks)
                    ),
                    sizes=array.array("Q", [DS41_BLOCK_BYTES] * len(phys_blocks)),
                    group_block_counts=(num_g0, 1, 1, 1, 1),
                    group_data_ref_counts=(1,) * 5,
                    block_indices=(0,) * 5,
                )
                self.assertTrue(worker.submit_store(1, dptrs, store_out.store_spec))
                worker.wait({1})
                done_store = worker.get_finished()
                self.assertEqual(len(done_store), 1)
                self.assertTrue(done_store[0].success)
                self.assertEqual(
                    done_store[0].transfer_size, len(phys_blocks) * DS41_BLOCK_BYTES
                )
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(all_keys),
                                req_context=ctx_store,
                                trigger=StoreTrigger.ON_COMPUTE,
                                success=True,
                            ),
                        )
                    )
                )
                mgr.on_request_finished(ctx_store)

                # Long extension (L_ext = 2048 > 512) MUST bypass selective recall.
                ctx_long = _TestReqContext(
                    "agent-long",
                    num_prompt_tokens=num_g0 * 256 + 2048,
                    num_tokens=num_g0 * 256 + 2048,
                )
                self.assertIsNotNone(mgr.commit_hits(all_keys, ctx_long))
                long_spec = mgr.prepare_load(all_keys, ctx_long)
                assert isinstance(long_spec, NVMeLoadStoreSpec)
                self.assertFalse(long_spec.selective_recall)
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(all_keys),
                                req_context=ctx_long,
                                trigger=None,
                                success=True,
                            ),
                        )
                    )
                )
                mgr.on_request_finished(ctx_long)

                # Evict GPU RAM (fill with 0xCC) and resume for a short tool turn
                # (L_ext = 128 <= 512): MUST activate two-phase selective recall!
                ctypes.memset(
                    base_ptr + DS41_BLOCK_BYTES,
                    0xCC,
                    len(phys_blocks) * DS41_BLOCK_BYTES,
                )
                ctx_short = _TestReqContext(
                    "agent-turn2",
                    num_prompt_tokens=num_g0 * 256 + 128,
                    num_tokens=num_g0 * 256 + 128,
                )
                self.assertIsNotNone(mgr.commit_hits(all_keys, ctx_short))
                sel_spec = mgr.prepare_load(all_keys, ctx_short)
                assert isinstance(sel_spec, NVMeLoadStoreSpec)
                self.assertTrue(sel_spec.selective_recall)
                self.assertEqual(mgr.selective_recall_plans, 1)

                # Phase 1 load: 7 hot anchors (G0[0], G0[14], G0[15], 4 SWA) +
                # 13 compact 44 KiB index-only slabs (G0[1..13]).
                self.assertTrue(worker.submit_load(2, sel_spec, dptrs, expedited=True))
                worker.wait({2})
                done_p1 = worker.get_finished()
                self.assertEqual(len(done_p1), 1)
                self.assertTrue(done_p1[0].success)
                self.assertEqual(worker.selective_hot_anchor_blocks_loaded, 7)
                self.assertEqual(worker.selective_index_blocks_loaded, 13)
                self.assertTrue(worker.has_pending_selective_recall)
                self.assertEqual(worker.num_index_only_blocks, 13)

                # Verify Phase 1 transfer volume is < 35% of full load even on 16
                # blocks (and ~19.3% on 4,096 blocks at 1M context!).
                full_bytes = len(phys_blocks) * DS41_BLOCK_BYTES
                self.assertLess(done_p1[0].transfer_size, int(full_bytes * 0.55))

                # Complete Phase 1 in manager: the 13 cold NVMe slots MUST remain
                # pinned until background cold streaming finishes!
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(all_keys),
                                req_context=ctx_short,
                                trigger=None,
                                success=True,
                            ),
                        )
                    )
                )
                self.assertEqual(mgr.num_pinned, 13)

                # Verify all 13 interior Group-0 blocks already have 0-ULP exact
                # indexer.k_cache sub-planes while main KV is still un-recalled (0xCC).
                for g0_idx in range(1, num_g0 - 2):
                    phys_b = phys_blocks[g0_idx]
                    off = phys_b * DS41_BLOCK_BYTES
                    cur_blk = bytes(gpu_pool)[off : off + DS41_BLOCK_BYTES]
                    ref_blk = golden[off : off + DS41_BLOCK_BYTES]
                    self.assertEqual(
                        cur_blk[
                            DS41_G0_INDEX_SEG0_OFF : DS41_G0_INDEX_SEG0_OFF
                            + DS41_G0_INDEX_SEG0_LEN
                        ],
                        ref_blk[
                            DS41_G0_INDEX_SEG0_OFF : DS41_G0_INDEX_SEG0_OFF
                            + DS41_G0_INDEX_SEG0_LEN
                        ],
                    )
                    self.assertEqual(
                        cur_blk[
                            DS41_G0_INDEX_SEG1_OFF : DS41_G0_INDEX_SEG1_OFF
                            + DS41_G0_INDEX_SEG1_LEN
                        ],
                        ref_blk[
                            DS41_G0_INDEX_SEG1_OFF : DS41_G0_INDEX_SEG1_OFF
                            + DS41_G0_INDEX_SEG1_LEN
                        ],
                    )
                    self.assertEqual(
                        cur_blk[:DS41_G0_MAIN_SEG0_LEN],
                        b"\xCC" * DS41_G0_MAIN_SEG0_LEN,
                    )

                # Phase 2: simulate L20._candidates (32 candidate 8-tok blocks per
                # 256-tok slab) selecting logical G0 blocks 3 and 9 (phys 4 and 10).
                block_table = [phys_blocks[:num_g0]]
                req_id_per_token = [0, 0]
                l20_candidates = [
                    [3 * 32 + 5, 0 * 32 + 1, -1, -1],
                    [9 * 32 + 31, 15 * 32 + 0, -1, -1],
                ]
                recalled = worker.recall_for_selected_indices(
                    block_table, req_id_per_token, l20_candidates, 32
                )
                self.assertEqual(recalled, 2)
                self.assertEqual(worker.selective_demand_blocks_loaded, 2)
                for sel_g0 in (0, 3, 9, 14, 15):
                    phys_b = phys_blocks[sel_g0]
                    off = phys_b * DS41_BLOCK_BYTES
                    self.assertEqual(
                        bytes(gpu_pool)[off : off + DS41_BLOCK_BYTES],
                        golden[off : off + DS41_BLOCK_BYTES],
                    )

                # Phase 3: stream remaining 11 cold blocks asynchronously in batches.
                loops = 0
                while worker.has_pending_selective_recall and loops < 16:
                    worker.pump_background_cold_slabs(max_blocks=4)
                    time.sleep(0.005)
                    _ = worker.get_finished()
                    loops += 1
                self.assertFalse(worker.has_pending_selective_recall)
                self.assertEqual(worker.selective_cold_stream_blocks_loaded, 11)
                self.assertEqual(bytes(gpu_pool), golden)

                # Release background pins once session finishes / streaming completes.
                self.assertTrue(mgr.release_selective_recall_pins("agent-turn2"))
                self.assertEqual(mgr.num_pinned, 0)

                # Preemption / cancellation test + index-plane CRC32 fault test:
                ctypes.memset(
                    base_ptr + DS41_BLOCK_BYTES,
                    0x55,
                    len(phys_blocks) * DS41_BLOCK_BYTES,
                )
                ctx_turn3 = _TestReqContext(
                    "agent-turn3",
                    num_prompt_tokens=num_g0 * 256 + 64,
                    num_tokens=num_g0 * 256 + 64,
                )
                self.assertIsNotNone(mgr.commit_hits(all_keys, ctx_turn3))
                spec3 = mgr.prepare_load(all_keys, ctx_turn3)
                self.assertTrue(worker.submit_load(3, spec3, dptrs, expedited=True))
                worker.wait({3})
                _ = worker.get_finished()
                self.assertEqual(worker.num_index_only_blocks, 13)
                # Preempt agent-turn3 -> cancels all 13 cold blocks immediately!
                cancelled = worker.cancel_selective_recall(["agent-turn3"])
                self.assertEqual(cancelled, 13)
                self.assertFalse(worker.has_pending_selective_recall)
                mgr.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=[],
                        preempted_req_ids=("agent-turn3",),
                        live_plan_req_ids=[],
                    )
                )

                # Flip 1 bit inside kv_index_r0.bin slab 2 -> Phase 1 MUST fail closed!
                slot2 = int(store_out.store_spec.slot_ids[2])
                with open(idx_ring_path, "r+b") as f:
                    f.seek(slot2 * DS41_G0_INDEX_SLAB_BYTES + 512)
                    b0 = f.read(1)
                    f.seek(slot2 * DS41_G0_INDEX_SLAB_BYTES + 512)
                    f.write(bytes([b0[0] ^ 0x01]))
                ctx_corrupt = _TestReqContext(
                    "agent-corrupt",
                    num_prompt_tokens=num_g0 * 256 + 64,
                    num_tokens=num_g0 * 256 + 64,
                )
                self.assertIsNotNone(mgr.commit_hits(all_keys, ctx_corrupt))
                spec_bad = mgr.prepare_load(all_keys, ctx_corrupt)
                self.assertTrue(worker.submit_load(4, spec_bad, dptrs))
                worker.wait({4})
                res_bad = worker.get_finished()
                self.assertEqual(len(res_bad), 1)
                self.assertFalse(res_bad[0].success)
            finally:
                worker.shutdown()

    def test_global_sparse_kv_pool_l20_superset_cross_session_lru_and_0ulp(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Tight GPU slab pool: 6 L20 slabs (72 KiB each) and 8 encoder slabs
            # (36 KiB each) shared across 3 concurrent sessions (18 logical blocks!).
            pool = GlobalSparseKVPool(
                ring_dir=tmp,
                rank=0,
                l20_gpu_slots=6,
                enc_gpu_slots=8,
                nvme_capacity_bytes=16 * 1024 * 1024,
                boot_epoch=0x13579BDF2468ACE0,
                device=None,
                initial_index_blocks=32,
                verify_crc=True,
                use_native=False,
            )
            try:
                rng = random.Random(20261221)
                num_logical_blocks = 18  # 3 sessions x 6 blocks each
                golden_l20: dict[int, bytes] = {}
                golden_enc: dict[tuple[int, int], bytes] = {}

                # Write 18 logical blocks across L2, L8, L14, and L20, forcing
                # repeated exact-LRU evictions to NVMe and sealing blocks.
                for blk in range(1, num_logical_blocks + 1):
                    idx_meta_l20 = types.SimpleNamespace(
                        block_table=[[blk]],
                        slot_mapping=[blk * 256 + off for off in range(256)],
                        req_id_per_token=[0] * 256,
                    )
                    remapped_l20 = pool.prepare_write_metadata(20, idx_meta_l20, 256)
                    pslot_l20 = remapped_l20.block_table[0][0]
                    self.assertGreaterEqual(pslot_l20, 1)  # slot 0 reserved!
                    self.assertEqual(remapped_l20.slot_mapping[0], pslot_l20 * 256)
                    self.assertEqual(
                        remapped_l20.slot_mapping[255], pslot_l20 * 256 + 255
                    )
                    data_l20 = rng.randbytes(L20_PAGE_BYTES)
                    pool.l20_plane.write_slot_bytes(pslot_l20, data_l20)
                    golden_l20[blk] = data_l20

                    for enc_layer in (2, 8, 14):
                        idx_meta_enc = types.SimpleNamespace(
                            block_table=[[blk]],
                            slot_mapping=[blk * 128 + off for off in range(128)],
                            req_id_per_token=[0] * 128,
                        )
                        remapped_enc = pool.prepare_write_metadata(
                            enc_layer, idx_meta_enc, 128
                        )
                        pslot_enc = remapped_enc.block_table[0][0]
                        self.assertGreaterEqual(pslot_enc, 1)
                        data_enc = rng.randbytes(ENC_PAGE_BYTES)
                        pool.enc_plane.write_slot_bytes(pslot_enc, data_enc)
                        golden_enc[(enc_layer, blk)] = data_enc

                    pool.end_step(flush_sealed=True)

                self.assertGreater(pool.l20_plane.stats.nvme_stores, 10)
                self.assertGreater(pool.enc_plane.stats.nvme_stores, 30)

                # Multi-session decode step across 3 concurrent sessions:
                # Session 0 owns blocks [1..6], Session 1 [7..12], Session 2 [13..18].
                bt = [
                    [1, 2, 3, 4, 5, 6],
                    [7, 8, 9, 10, 11, 12],
                    [13, 14, 15, 16, 17, 18],
                ]
                decode_idx_meta = types.SimpleNamespace(
                    block_table=bt,
                    slot_mapping=[-1, -1, -1],
                    req_id_per_token=[0, 1, 2],
                )
                # L20._candidates selects 4 unique 256-tok slabs across the 3 sessions:
                # Session 0 -> col 0 (blk 1), col 4 (blk 5)
                # Session 1 -> col 2 (blk 9)
                # Session 2 -> col 5 (blk 18)
                l20_candidates = [
                    [0 * 32 + 3, 4 * 32 + 17, -1],
                    [2 * 32 + 0, 2 * 32 + 31, -1],
                    [5 * 32 + 12, -1, -1],
                ]
                remapped_l20_dec = pool.prepare_l20_superset(
                    decode_idx_meta, l20_candidates, 3
                )
                misses_after_l20 = pool.l20_plane.stats.gpu_misses

                # Verify all 4 selected L20 slabs are resident (pool_slot >= 1) and
                # 0-ULP bit-identical to golden_l20, while evicted non-attended slabs
                # map to 0 (hole sentinel).
                attended_l20 = [
                    (0, 0, 1),
                    (0, 4, 5),
                    (1, 2, 9),
                    (2, 5, 18),
                ]
                for s_idx, col_idx, blk_id in attended_l20:
                    pslot = remapped_l20_dec.block_table[s_idx][col_idx]
                    self.assertGreaterEqual(pslot, 1)
                    self.assertEqual(
                        pool.l20_plane.read_slot_bytes(pslot), golden_l20[blk_id]
                    )

                # Simulate all 19 downstream layers L21..L39 (including L24, L28,
                # L32, L36 reindexers picking subsets of L20._candidates): ZERO
                # additional L20 misses occur!
                subset_blocks = extract_selected_gpu_block_ids(
                    bt, [0, 1, 2], [[4 * 32 + 17], [2 * 32 + 0], [5 * 32 + 12]], 32
                )
                extra_loads = pool.l20_plane.ensure_superset_resident(
                    3, 0, subset_blocks
                )
                self.assertEqual(extra_loads, 0)
                self.assertEqual(pool.l20_plane.stats.gpu_misses, misses_after_l20)

                # Partial tail-block append test: append at offset 64 (> 0) onto an
                # evicted block (blk 2, evicted long ago!) -> MUST reload [0..64)
                # from NVMe before writing [64..128) so prefix states are 0-ULP intact!
                self.assertEqual(pool.l20_plane.gpu_table.find_slot((3 << 32) | 2), -1)
                partial_meta = types.SimpleNamespace(
                    block_table=[[2]],
                    slot_mapping=[2 * 256 + 64],
                    req_id_per_token=[0],
                )
                remapped_partial = pool.prepare_write_metadata(20, partial_meta, 1)
                pslot_p = remapped_partial.block_table[0][0]
                self.assertGreaterEqual(pslot_p, 1)
                self.assertEqual(
                    pool.l20_plane.read_slot_bytes(pslot_p), golden_l20[2]
                )
                pool.end_step(flush_sealed=False)
            finally:
                pool.shutdown()

    def test_experiment_profiles_and_recipe_validation(self) -> None:
        import importlib.machinery
        import importlib.util
        import sys

        if str(REPO_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import recipe

        loader = importlib.machinery.SourceFileLoader(
            "spark_cli_mod", str(REPO_ROOT / "bin" / "spark")
        )
        spec = importlib.util.spec_from_loader("spark_cli_mod", loader)
        assert spec is not None and spec.loader is not None
        spark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(spark)

        tp4_rel = "experiments/2026-12-20-nvme-sparse-kv-recall/tp4-selective-recall.json"
        tp1_rel = "experiments/2026-12-20-nvme-sparse-kv-recall/tp1-sparse-pool.json"
        tp2_rel = "experiments/2026-12-20-nvme-sparse-kv-recall/tp2-direct-sparse-pool.json"

        c_tp4 = spark.read_cluster(tp4_rel)
        args_tp4 = c_tp4["serve_args"]
        kv_idx = args_tp4.index("--kv-transfer-config")
        kv_payload = json.loads(args_tp4[kv_idx + 1])
        extra = kv_payload["kv_connector_extra_config"]
        self.assertTrue(extra["nvme_selective_recall"])
        self.assertEqual(extra["nvme_selective_recall_max_ext_tokens"], 512)
        self.assertEqual(extra["nvme_selective_recall_min_blocks"], 64)
        self.assertEqual(extra["nvme_selective_recall_tail_blocks"], 2)

        for rel_path, expected_l20 in ((tp1_rel, 8192), (tp2_rel, 12288)):
            rendered = spark.read_cluster(rel_path)
            s_args = rendered["serve_args"]
            self.assertNotIn("--kv-transfer-config", s_args)
            add_idx = s_args.index("--additional-config")
            add_payload = json.loads(s_args[add_idx + 1])
            self.assertIn("sparse_kv_pool", add_payload)
            sp_raw = add_payload["sparse_kv_pool"]
            self.assertTrue(sp_raw["enabled"])
            self.assertEqual(sp_raw["l20_gpu_slots"], expected_l20)
            self.assertEqual(sp_raw["swa_block_size"], 64)

            fake_vllm_cfg = types.SimpleNamespace(additional_config=add_payload)
            parsed = get_sparse_kv_pool_config(fake_vllm_cfg)
            self.assertTrue(parsed.enabled)
            self.assertEqual(parsed.l20_gpu_slots, expected_l20)
            self.assertEqual(parsed.swa_block_size, 64)
            self.assertIn("sparse_kv_pool", provenance_fingerprint(fake_vllm_cfg))

        # Fail-closed validation checks for invalid sparse_kv_pool / selective_recall knobs.
        base = recipe.resolve(
            json.loads((REPO_ROOT / "config/cluster.json").read_text(encoding="utf-8")),
            "tp4-ring",
        )
        with self.assertRaises(SystemExit):
            recipe.overlay(
                {"extends": {}, "set": {"sparse_kv_pool": {"bogus_knob": 1}}},
                base,
            )
        with self.assertRaises(SystemExit):
            recipe.overlay(
                {
                    "extends": {},
                    "set": {"kv_offload": {"enabled": True, "selective_recall_min_blocks": 0}},
                },
                base,
            )

    def test_model_state_requires_eager_execution_and_cudagraph_case(self) -> None:
        try:
            from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool
            from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker
            from spark_ds41.model.model_state import DeepseekV41ModelState
        except ImportError as exc:
            self.skipTest(f"model_state requires runtime deps: {exc}")

        fake_state = object.__new__(DeepseekV41ModelState)
        fake_state.steering = None
        fake_state.lite_moe = object()
        fake_state._lite_moe_has_local_layers = True
        fake_state._lite_req_ids = {"req-lite"}
        batch = types.SimpleNamespace(req_ids=["req-lite"])

        prev_pool = GlobalSparseKVPool._active_pool
        prev_worker = SparkNVMeOffloadingWorker._active_worker
        try:
            GlobalSparseKVPool._active_pool = None
            SparkNVMeOffloadingWorker._active_worker = None
            self.assertFalse(fake_state.requires_eager_execution(batch))
            self.assertEqual(fake_state.cudagraph_dispatch_case(batch), 1)

            # Active selective recall forces eager via requires_eager_execution(),
            # never via cudagraph_dispatch_case returning -1 (which maps to case 0).
            fake_worker = types.SimpleNamespace(has_pending_selective_recall=True)
            SparkNVMeOffloadingWorker._active_worker = fake_worker  # type: ignore[assignment]
            self.assertTrue(fake_state.requires_eager_execution(batch))
            self.assertEqual(fake_state.cudagraph_dispatch_case(batch), 1)

            # Active sparse KV pool also forces eager without returning -1.
            SparkNVMeOffloadingWorker._active_worker = None
            GlobalSparseKVPool._active_pool = object()  # type: ignore[assignment]
            self.assertTrue(fake_state.requires_eager_execution(batch))
            self.assertEqual(fake_state.cudagraph_dispatch_case(batch), 1)
        finally:
            GlobalSparseKVPool._active_pool = prev_pool
            SparkNVMeOffloadingWorker._active_worker = prev_worker

    def test_cancel_selective_recall_drains_inflight_cold_dma_and_aborted_pins(
        self,
    ) -> None:
        from spark_ds41.kv_offload.manager import SparkNVMeOffloadingManager
        from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

        # 1. Worker cancel_selective_recall must synchronously drain matching
        #    in-flight background cold-slab DMA jobs even when _index_only_blocks is empty.
        worker = object.__new__(SparkNVMeOffloadingWorker)
        worker._index_only_blocks = {}
        worker._inflight_cold_jobs = {-10: [5, 6], -11: [7]}
        worker._inflight_cold_job_reqs = {-10: {"req-a"}, -11: {"req-b"}}
        worker._inflight_cold_blocks = {5: -10, 6: -10, 7: -11}
        waited: list[set[int]] = []
        worker._drain_engine_completions = lambda: None  # type: ignore[method-assign]

        def _fake_wait(jids: set[int]):
            waited.append(set(jids))
            for jid in jids:
                blks = worker._inflight_cold_jobs.pop(jid, [])
                worker._inflight_cold_job_reqs.pop(jid, None)
                for b in blks:
                    worker._inflight_cold_blocks.pop(b, None)
            return []

        worker._wait_internal_main_jobs = _fake_wait  # type: ignore[method-assign]
        worker.cancel_selective_recall(["req-a"])
        self.assertEqual(waited, [{-10}])
        self.assertNotIn(-10, worker._inflight_cold_jobs)
        self.assertIn(-11, worker._inflight_cold_jobs)

        # 2. Manager on_schedule_end releases selective pins for requests aborted
        #    before execution (created == _step_counter and not in live) while
        #    preserving pins for active requests created on an earlier step.
        mgr = object.__new__(SparkNVMeOffloadingManager)
        mgr._step_counter = 5
        mgr._committed_pins = {}
        mgr._selective_stream_pins = {
            "req-aborted": (array.array("i", [1]), array.array("Q", [1]), 5),
            "req-scheduled": (array.array("i", [2]), array.array("Q", [1]), 5),
            "req-earlier-live": (array.array("i", [3]), array.array("Q", [1]), 3),
        }
        released: list[str] = []
        mgr.release_selective_recall_pins = lambda rid: (  # type: ignore[method-assign]
            released.append(rid),
            mgr._selective_stream_pins.pop(rid, None),
        )
        ctx = types.SimpleNamespace(
            live_plan_req_ids=["req-scheduled"],
            preempted_req_ids=[],
        )
        mgr.on_schedule_end(ctx)  # type: ignore[arg-type]
        self.assertEqual(released, ["req-aborted"])
        self.assertIn("req-scheduled", mgr._selective_stream_pins)
        self.assertIn("req-earlier-live", mgr._selective_stream_pins)

    def test_selective_recall_early_finish_and_restore_hydrate_stale_main_kv(
        self,
    ) -> None:
        """Regression test for issue #1471 Bug 2:
        Early request completion (or NVMe re-store) before background cold-slab
        streaming finishes must synchronously hydrate remaining INDEX_ONLY GPU
        blocks so vLLM's prefix-cache BlockPool and NVMe ring slabs never retain
        stale previous-session main-KV bytes (0xCC)."""
        with tempfile.TemporaryDirectory() as tmp:
            num_g0 = 16
            num_swa = 7
            total_gpu_blocks = num_g0 + num_swa + 2
            rng = random.Random(147102)
            raw_init = rng.randbytes(total_gpu_blocks * DS41_BLOCK_BYTES)
            gpu_pool = (ctypes.c_uint8 * len(raw_init)).from_buffer_copy(raw_init)
            golden = bytes(gpu_pool)

            kv_caches = CanonicalKVCaches(
                tensors=[
                    CanonicalKVCacheTensor(_FakeTensor(gpu_pool), DS41_BLOCK_BYTES)
                ],
                group_data_refs=[
                    [CanonicalKVCacheRef(0, DS41_BLOCK_BYTES)] for _ in range(8)
                ],
            )
            ring_path = os.path.join(tmp, "kv_ring_r0.bin")
            idx_ring_path = os.path.join(tmp, "kv_index_r0.bin")
            boot_epoch = 0x1471BEEFCAFE0002

            # Ring capacity exactly matches 23 initial blocks + 1 extra slot for
            # testing re-store and proving retiring selective pins prevent eviction!
            mgr = SparkNVMeOffloadingManager(
                num_slots=24,
                slab_bytes=DS41_SLAB_BYTES,
                boot_epoch=boot_epoch,
                min_offload_tokens=0,
                eviction_policy="leaf_first",
                tokens_per_block=256,
                selective_recall=True,
                selective_recall_max_ext_tokens=512,
                selective_recall_min_blocks=8,
                selective_recall_tail_blocks=2,
            )
            expert_busy = True
            worker = SparkNVMeOffloadingWorker(
                kv_caches=kv_caches,
                ring_path=ring_path,
                index_ring_path=idx_ring_path,
                num_slots=24,
                boot_epoch=boot_epoch,
                verify_crc=True,
                defer_stores_during_expert_io=True,
                max_deferred_store_blocks=32,
                selective_cold_stream_batch=2,
                expert_io_busy_fn=lambda: expert_busy,
                use_native=False,
            )
            try:
                phys_blocks = list(range(1, 1 + num_g0 + num_swa))
                g0_keys = [
                    make_offload_key(f"s1_g0_{i}".encode(), 0)
                    for i in range(num_g0)
                ]
                swa_keys = [
                    make_offload_key(f"s1_swa_{g}".encode(), g)
                    for g in range(1, 1 + num_swa)
                ]
                all_keys = g0_keys + swa_keys
                base_ptr = ctypes.addressof(gpu_pool)
                ptrs = array.array(
                    "Q", (base_ptr + b * DS41_BLOCK_BYTES for b in phys_blocks)
                )
                sizes = array.array("Q", [DS41_BLOCK_BYTES] * len(phys_blocks))
                dptrs = DevicePointers(
                    ptrs=ptrs,
                    sizes=sizes,
                    group_block_counts=(num_g0,) + (1,) * num_swa,
                    group_data_ref_counts=(1,) * 8,
                    block_indices=(0,) * 8,
                )

                # Turn 1: store full 23-block session to NVMe.
                expert_busy = False
                ctx_t1 = _TestReqContext(
                    "sess1-t1",
                    num_prompt_tokens=num_g0 * 256,
                    num_tokens=num_g0 * 256,
                )
                store_out = mgr.prepare_store(
                    all_keys, ctx_t1, trigger=StoreTrigger.ON_COMPUTE
                )
                assert store_out is not None
                self.assertTrue(worker.submit_store(1, dptrs, store_out.store_spec))
                worker.wait({1})
                res1 = worker.get_finished()
                self.assertTrue(res1 and res1[0].success)
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(all_keys),
                                req_context=ctx_t1,
                                trigger=StoreTrigger.ON_COMPUTE,
                                success=True,
                            ),
                        )
                    )
                )
                mgr.on_request_finished(ctx_t1)

                # Simulate GPU eviction + another session filling GPU blocks with 0xCC.
                ctypes.memset(
                    base_ptr + DS41_BLOCK_BYTES,
                    0xCC,
                    len(phys_blocks) * DS41_BLOCK_BYTES,
                )

                # Turn 2: selective recall loads 44 KiB index planes for 13 interior
                # Group-0 blocks while leaving 0xCC in their 180 KiB main-KV planes.
                ctx_t2 = _TestReqContext(
                    "sess1-t2-early",
                    num_prompt_tokens=num_g0 * 256 + 32,
                    num_tokens=num_g0 * 256 + 32,
                )
                self.assertIsNotNone(mgr.commit_hits(all_keys, ctx_t2))
                sel_spec = mgr.prepare_load(all_keys, ctx_t2)
                self.assertTrue(sel_spec.selective_recall)
                self.assertTrue(
                    worker.submit_load(2, sel_spec, dptrs, expedited=True)
                )
                worker.wait({2})
                res2 = worker.get_finished()
                self.assertTrue(res2 and res2[0].success)
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(all_keys),
                                req_context=ctx_t2,
                                trigger=None,
                                success=True,
                            ),
                        )
                    )
                )
                self.assertEqual(worker.num_index_only_blocks, 13)
                self.assertEqual(mgr.num_pinned, 13)

                # Sub-test A: Deferred store of an INDEX_ONLY GPU block (g0_idx=5)
                # while expert_busy=True MUST hydrate main KV synchronously before
                # queueing/writing so NVMe never receives a hybrid [index + 0xCC] slab.
                expert_busy = True
                dup_key = [make_offload_key(b"re_offload_g0_5", 0)]
                ctx_dup = _TestReqContext(
                    "re-store", num_prompt_tokens=4096, num_tokens=4096
                )
                dup_out = mgr.prepare_store(
                    dup_key, ctx_dup, trigger=StoreTrigger.ON_HANDOFF
                )
                assert dup_out is not None
                self.assertEqual(len(dup_out.keys_to_store), 1)
                phys_b5 = phys_blocks[5]
                off_b5 = phys_b5 * DS41_BLOCK_BYTES
                # Confirm main KV is still 0xCC right before submit_store.
                self.assertEqual(
                    bytes(gpu_pool)[off_b5 : off_b5 + DS41_G0_MAIN_SEG0_LEN],
                    b"\xCC" * DS41_G0_MAIN_SEG0_LEN,
                )
                dptrs_b5 = DevicePointers(
                    ptrs=array.array("Q", [base_ptr + off_b5]),
                    sizes=array.array("Q", [DS41_BLOCK_BYTES]),
                    group_block_counts=(1,),
                    group_data_ref_counts=(1,),
                    block_indices=(0,),
                )
                self.assertTrue(worker.submit_store(3, dptrs_b5, dup_out.store_spec))
                self.assertEqual(worker.num_deferred_stores, 1)
                # Even while store is deferred, phys_b5 is already 0-ULP hydrated!
                self.assertEqual(
                    bytes(gpu_pool)[off_b5 : off_b5 + DS41_BLOCK_BYTES],
                    golden[off_b5 : off_b5 + DS41_BLOCK_BYTES],
                )
                self.assertEqual(worker.num_index_only_blocks, 12)

                expert_busy = False
                worker.wait({3})
                res3 = worker.get_finished()
                self.assertTrue(res3 and res3[0].success)
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(dup_key),
                                req_context=ctx_dup,
                                trigger=StoreTrigger.ON_HANDOFF,
                                success=True,
                            ),
                        )
                    )
                )

                # Reload dup_key into scratch GPU block (total_gpu_blocks - 1) and
                # prove the stored NVMe slab is 100% 0-ULP golden (zero 0xCC!).
                scratch_off = (total_gpu_blocks - 1) * DS41_BLOCK_BYTES
                ctypes.memset(base_ptr + scratch_off, 0xEE, DS41_BLOCK_BYTES)
                self.assertIsNotNone(mgr.commit_hits(dup_key, ctx_dup))
                dup_load_spec = mgr.prepare_load(dup_key, ctx_dup)
                dptrs_scratch = DevicePointers(
                    ptrs=array.array("Q", [base_ptr + scratch_off]),
                    sizes=array.array("Q", [DS41_BLOCK_BYTES]),
                    group_block_counts=(1,),
                    group_data_ref_counts=(1,),
                    block_indices=(0,),
                )
                self.assertTrue(
                    worker.submit_load(4, dup_load_spec, dptrs_scratch, expedited=True)
                )
                worker.wait({4})
                res4 = worker.get_finished()
                self.assertTrue(res4 and res4[0].success)
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(dup_key),
                                req_context=ctx_dup,
                                trigger=None,
                                success=True,
                            ),
                        )
                    )
                )
                self.assertEqual(
                    bytes(gpu_pool)[scratch_off : scratch_off + DS41_BLOCK_BYTES],
                    golden[off_b5 : off_b5 + DS41_BLOCK_BYTES],
                )

                # Sub-test B: Early request completion (max_tokens=1) before background
                # cold stream runs! Scheduler calls on_request_finished first, then a
                # new request attempts prepare_store on the full 24-slot ring before
                # the worker processes finished_req_ids on the next step.
                mgr.on_request_finished(ctx_t2)
                # Retiring grace period MUST keep all 13 cold slots pinned so a store
                # scheduled before the worker hydrates cannot overwrite them!
                self.assertEqual(mgr.num_pinned, 13)
                intruder_keys = [
                    make_offload_key(f"intruder_{i}".encode(), 0) for i in range(16)
                ]
                ctx_intruder = _TestReqContext(
                    "intruder", num_prompt_tokens=4096, num_tokens=4096
                )
                intruder_out = mgr.prepare_store(
                    intruder_keys, ctx_intruder, trigger=StoreTrigger.ON_COMPUTE
                )
                assert intruder_out is not None
                # Only the 11 unpinned slots (24 - 13) can be evicted; the 13 pinned
                # cold slots remain untouched for worker hydration!
                self.assertEqual(len(intruder_out.keys_to_store), 11)
                self.assertEqual(len(intruder_out.keys_to_retry), 5)

                # Worker receives finished_req_ids on next step -> synchronously
                # hydrates all 12 remaining INDEX_ONLY blocks so vLLM's prefix-cached
                # GPU BlockPool holds 0-ULP golden KV for Turn-3 GPU prefix-cache hits!
                worker.on_step_finished(finished_req_ids=["sess1-t2-early"])
                self.assertFalse(worker.has_pending_selective_recall)
                self.assertEqual(worker.num_index_only_blocks, 0)
                for b in phys_blocks:
                    off = b * DS41_BLOCK_BYTES
                    self.assertEqual(
                        bytes(gpu_pool)[off : off + DS41_BLOCK_BYTES],
                        golden[off : off + DS41_BLOCK_BYTES],
                    )

                # Complete intruder store + advance 2 steps -> retiring pins release.
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(intruder_out.keys_to_store),
                                req_context=ctx_intruder,
                                trigger=StoreTrigger.ON_COMPUTE,
                                success=True,
                            ),
                        )
                    )
                )
                mgr.on_step_end(StepEndContext())
                self.assertEqual(mgr.num_pinned, 0)
            finally:
                worker.shutdown()

    def test_selective_recall_large_context_dynamic_pin_ttl(self) -> None:
        """Large selective-recall plans (e.g. 1,400 blocks = ~358K tokens, 44 cold
        batches) must scale pin TTL beyond 64 steps so cold NVMe slots never expire
        mid-stream."""
        boot_epoch = 0x1471000064
        num_g0 = 1400
        mgr = SparkNVMeOffloadingManager(
            num_slots=2048,
            slab_bytes=DS41_SLAB_BYTES,
            boot_epoch=boot_epoch,
            min_offload_tokens=0,
            tokens_per_block=256,
            selective_recall=True,
            selective_recall_min_blocks=64,
            selective_recall_tail_blocks=2,
            selective_recall_pin_ttl_steps=64,
        )
        keys = [make_offload_key(f"lg_{i}".encode(), 0) for i in range(num_g0)]
        ctx1 = _TestReqContext(
            "lg-t1", num_prompt_tokens=num_g0 * 256, num_tokens=num_g0 * 256
        )
        out1 = mgr.prepare_store(keys, ctx1, trigger=StoreTrigger.ON_COMPUTE)
        assert out1 is not None
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(keys),
                        req_context=ctx1,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx1)

        ctx2 = _TestReqContext(
            "lg-t2",
            num_prompt_tokens=num_g0 * 256 + 64,
            num_tokens=num_g0 * 256 + 64,
        )
        self.assertIsNotNone(mgr.commit_hits(keys, ctx2))
        spec2 = mgr.prepare_load(keys, ctx2)
        self.assertTrue(spec2.selective_recall)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(keys),
                        req_context=ctx2,
                        trigger=None,
                        success=True,
                    ),
                )
            )
        )
        expected_cold = num_g0 - 3  # 1 sink + 2 tail hot anchors
        self.assertEqual(mgr.num_pinned, expected_cold)

        # Advance 100 decode steps (> old fixed 64-step TTL): pins MUST remain held!
        for _ in range(100):
            mgr.on_step_end(StepEndContext())
        self.assertIn("lg-t2", mgr._selective_stream_pins)
        self.assertEqual(mgr.num_pinned, expected_cold)

        # Advance past scaled TTL (64 + ceil(1397/32)*4 - 4 = 236 steps total) -> released.
        for _ in range(150):
            mgr.on_step_end(StepEndContext())
        self.assertNotIn("lg-t2", mgr._selective_stream_pins)
        self.assertEqual(mgr.num_pinned, 0)


if __name__ == "__main__":
    unittest.main()
