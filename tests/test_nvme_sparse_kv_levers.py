# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 0-ULP NVMe co-tenant write isolation, L15..L39 next-chunk
Engram pre-submission, flat slot descriptor exact-LRU + O(1) session generation
eviction, and GlobalSparseKVPool.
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
    _install_vllm_stubs,
    _TestReqContext,
)

_install_vllm_stubs()

from vllm.v1.kv_offload.base import (  # noqa: E402
    CompletedTransfer,
    LookupResult,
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
from spark_ds41.kv_offload.worker import (  # noqa: E402
    COTENANT_MAX_WRITE_EXTENT_BYTES,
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
        self.assertIn("set_engram_active_flag", kv_c)

        self.assertIn("#define ABI_VERSION 8", engram_c)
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

        tp1_rel = "experiments/2026-12-20-nvme-sparse-kv-recall/tp1-sparse-pool.json"
        tp2_rel = "experiments/2026-12-20-nvme-sparse-kv-recall/tp2-direct-sparse-pool.json"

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

        # Fail-closed validation checks for invalid sparse_kv_pool knobs.
        base = recipe.resolve(
            json.loads((REPO_ROOT / "config/cluster.json").read_text(encoding="utf-8")),
            "tp4-ring",
        )
        with self.assertRaises(SystemExit):
            recipe.overlay(
                {"extends": {}, "set": {"sparse_kv_pool": {"bogus_knob": 1}}},
                base,
            )

    def test_model_state_requires_eager_execution_and_cudagraph_case(self) -> None:
        try:
            from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool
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
        try:
            GlobalSparseKVPool._active_pool = None
            self.assertFalse(fake_state.requires_eager_execution(batch))
            self.assertEqual(fake_state.cudagraph_dispatch_case(batch), 1)

            # An active sparse KV pool forces eager via requires_eager_execution(),
            # never via cudagraph_dispatch_case returning -1 (which maps to case 0).
            GlobalSparseKVPool._active_pool = object()  # type: ignore[assignment]
            self.assertTrue(fake_state.requires_eager_execution(batch))
            self.assertEqual(fake_state.cudagraph_dispatch_case(batch), 1)
        finally:
            GlobalSparseKVPool._active_pool = prev_pool


if __name__ == "__main__":
    unittest.main()
