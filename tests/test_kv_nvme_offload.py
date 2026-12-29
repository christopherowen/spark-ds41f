# SPDX-License-Identifier: Apache-2.0
"""Host-only unit tests for SparkNVMeKVConnector, manager, spec, and worker.

Runs cleanly on macOS / CPU without vLLM or CUDA installed by providing minimal
in-process stubs for vLLM's ``v1.kv_offload.base`` and ``OffloadingConnector``
interfaces matching the pinned vLLM ABI.
"""

from __future__ import annotations

import array
import ctypes
import os
import random
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


_INSTALLED_STUB_MODULES: list[str] = []


def _install_vllm_stubs() -> None:
    """Install minimal vLLM interface stubs only when real vLLM is unavailable."""
    if "vllm.v1.kv_offload.base" in sys.modules:
        return
    try:
        import vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector  # noqa: F401
        import vllm.v1.kv_offload.base  # noqa: F401
        return
    except ImportError:
        pass

    def _ensure_pkg(name: str) -> types.ModuleType:
        parts = name.split(".")
        cur = ""
        mod = None
        for p in parts:
            cur = f"{cur}.{p}" if cur else p
            if cur not in sys.modules:
                m = types.ModuleType(cur)
                m.__path__ = []  # type: ignore[attr-defined]
                sys.modules[cur] = m
                _INSTALLED_STUB_MODULES.append(cur)
                if "." in cur:
                    parent, attr = cur.rsplit(".", 1)
                    setattr(sys.modules[parent], attr, m)
            mod = sys.modules[cur]
        assert mod is not None
        return mod

    _ensure_pkg("vllm.v1.metrics.cache_hit_source")
    _ensure_pkg("vllm.v1.kv_offload.base")
    _ensure_pkg("vllm.v1.kv_offload.config")
    _ensure_pkg("vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector")

    class CacheHitSource(Enum):
        DISK = "disk"

    sys.modules["vllm.v1.metrics.cache_hit_source"].CacheHitSource = CacheHitSource  # type: ignore[attr-defined]

    class Medium(Enum):
        STORAGE = "storage"

    class Locality(Enum):
        LOCAL = "local"

    class LookupResult(Enum):
        HIT = "hit"
        MISS = "miss"
        HIT_PENDING = "hit_pending"
        RETRY = "retry"

    class StoreTrigger(Enum):
        ON_COMPUTE = "on_compute"
        ON_HANDOFF = "on_handoff"

    @dataclass(frozen=True, slots=True)
    class ReqContext:
        req_id: str
        kv_transfer_params: dict | None = None
        kv_hints: object | None = None
        session_id: str | None = field(default=None, kw_only=True)
        load_tier_filter: object | None = None
        num_computed_tokens: int | None = None
        num_in_flight_tokens: int | None = None
        num_prompt_tokens: int | None = None
        num_tokens: int | None = None

        def get_offload_key_position(self, key: object) -> int | None:
            del key
            return None

    @dataclass
    class RequestOffloadingContext:
        pass

    @dataclass
    class ScheduleEndContext:
        new_req_ids: list[str] = field(default_factory=list)
        preempted_req_ids: tuple[str, ...] = ()
        live_plan_req_ids: list[str] = field(default_factory=list)

    class LoadStoreSpec:
        pass

    class BlockIDsLoadStoreSpec(LoadStoreSpec):
        def __init__(self, block_ids: list[int]):
            self.block_ids = array.array("i", block_ids)

    @dataclass
    class PrepareStoreOutput:
        keys_to_store: list
        store_spec: LoadStoreSpec
        evicted_keys: list
        keys_to_retry: list = field(default_factory=list)

    @dataclass
    class OffloadingEvent:
        keys: list
        medium: Medium
        removed: bool
        locality: Locality | None = None
        ownership: str | None = None
        removal_expected: bool = False
        metadata_only: bool = False
        req_id: str | None = None
        positions: list[int | None] | None = None

    @dataclass(frozen=True)
    class CompletedTransfer:
        keys: tuple
        req_context: ReqContext
        trigger: StoreTrigger | None
        success: bool = True

    @dataclass(frozen=True)
    class StepEndContext:
        transfers: tuple = ()

    @dataclass(frozen=True)
    class StepResult:
        pending: bool = False
        events: list = field(default_factory=list)
        stats: object | None = None

    @dataclass
    class CanonicalKVCacheTensor:
        tensor: object
        page_size_bytes: int

    @dataclass
    class CanonicalKVCacheRef:
        tensor_idx: int
        page_size_bytes: int
        mapping: object | None = None

    @dataclass
    class CanonicalKVCaches:
        tensors: list
        group_data_refs: list

    @dataclass
    class DevicePointers:
        ptrs: array.array
        sizes: array.array
        group_block_counts: tuple[int, ...]
        group_data_ref_counts: tuple[int, ...]
        block_indices: tuple[int, ...]

    @dataclass
    class TransferResult:
        job_id: int
        success: bool
        transfer_size: int | None = None
        transfer_time: float | None = None

    class OffloadingManager:
        pass

    class OffloadingWorker:
        pass

    class OffloadingSpec:
        supports_canonical_layout = False
        extra_config_keys = frozenset(
            {
                "access_mode",
                "offload_prompt_only",
                "self_describing_kv_events",
                "store_trigger",
            }
        )

        @classmethod
        def get_extra_config_keys(cls, extra_config):
            del extra_config
            return cls.extra_config_keys

        def __init__(self, config):
            self.config = config
            self.extra_config = config.extra_config
            self.replicated_layout = False
            self.async_init = False
            self.offload_prompt_only = bool(
                self.extra_config.get("offload_prompt_only", True)
            )
            self.tokens_per_block = tuple(g.tokens_per_block for g in config.groups)
            self.tokens_per_hash = config.cache.tokens_per_hash
            self.blocks_per_chunk = config.cache.blocks_per_chunk

    def make_offload_key(block_hash: bytes, group_idx: int) -> bytes:
        return block_hash + group_idx.to_bytes(4, "big")

    def get_offload_group_idx(key: bytes) -> int:
        return int.from_bytes(key[-4:], "big")

    base = sys.modules["vllm.v1.kv_offload.base"]
    for name, obj in {
        "BlockIDsLoadStoreSpec": BlockIDsLoadStoreSpec,
        "CanonicalKVCacheRef": CanonicalKVCacheRef,
        "CanonicalKVCacheTensor": CanonicalKVCacheTensor,
        "CanonicalKVCaches": CanonicalKVCaches,
        "CompletedTransfer": CompletedTransfer,
        "DevicePointers": DevicePointers,
        "LoadStoreSpec": LoadStoreSpec,
        "Locality": Locality,
        "LookupResult": LookupResult,
        "Medium": Medium,
        "OffloadKey": object,
        "OffloadingEvent": OffloadingEvent,
        "OffloadingManager": OffloadingManager,
        "OffloadingSpec": OffloadingSpec,
        "OffloadingWorker": OffloadingWorker,
        "PrepareStoreOutput": PrepareStoreOutput,
        "ReqContext": ReqContext,
        "RequestOffloadingContext": RequestOffloadingContext,
        "ScheduleEndContext": ScheduleEndContext,
        "StepEndContext": StepEndContext,
        "StepResult": StepResult,
        "StoreTrigger": StoreTrigger,
        "TransferResult": TransferResult,
        "get_offload_group_idx": get_offload_group_idx,
        "make_offload_key": make_offload_key,
    }.items():
        setattr(base, name, obj)

    class KVConnectorRole(Enum):
        SCHEDULER = "scheduler"
        WORKER = "worker"

    sys.modules["vllm.distributed.kv_transfer.kv_connector.v1"].KVConnectorRole = (  # type: ignore[attr-defined]
        KVConnectorRole
    )

    class OffloadingConnector:
        def __init__(self, vllm_config, role, kv_cache_config):
            self.vllm_config = vllm_config
            self.role = role
            self.kv_cache_config = kv_cache_config
            self.connector_worker = (
                types.SimpleNamespace(_is_store_writer=False)
                if role == KVConnectorRole.WORKER
                else None
            )
            self.connector_scheduler = (
                types.SimpleNamespace() if role == KVConnectorRole.SCHEDULER else None
            )

        @classmethod
        def get_required_kvcache_layout(cls, vllm_config):
            return "LBHNC"

    sys.modules[
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector"
    ].OffloadingConnector = OffloadingConnector  # type: ignore[attr-defined]


_install_vllm_stubs()

PKG_ROOT = Path(__file__).resolve().parents[1] / "packages" / "spark_ds41"
if str(PKG_ROOT) not in sys.path:
    # Last: the package has a `tests` of its own, which must not hide this one.
    sys.path.append(str(PKG_ROOT))

from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole  # noqa: E402
from vllm.v1.kv_offload.base import (  # noqa: E402
    CanonicalKVCacheRef,
    CanonicalKVCacheTensor,
    CanonicalKVCaches,
    CompletedTransfer,
    DevicePointers,
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)

from spark_ds41.kv_offload.connector import SparkNVMeKVConnector  # noqa: E402
from spark_ds41.kv_offload.manager import (  # noqa: E402
    SparkNVMeOffloadingManager,
    offload_key_hash64,
)
from spark_ds41.kv_offload.spec import (  # noqa: E402
    NVMeLoadStoreSpec,
    SparkNVMeOffloadingSpec,
    align_up,
)
from spark_ds41.kv_offload.worker import (  # noqa: E402
    TRAILER_STRUCT,
    SparkNVMeOffloadingWorker,
    pack_slab_trailer,
    stream_handle,
    verify_slab_trailer,
)

# Exact DeepSeek-V4.1-Flash packed BLHNC block size (40 layers, TP1..TP8):
# 3*(36864+8704) + (73728+17408) = 227,840 B (222.50 KiB).
DS41_BLOCK_BYTES = 227840
DS41_SLAB_BYTES = align_up(DS41_BLOCK_BYTES, 4096)  # 229,376 B (224.00 KiB)


def _TestReqContext(
    req_id: str,
    num_prompt_tokens: int | None = None,
    num_tokens: int | None = None,
) -> ReqContext:
    """The context vLLM's scheduler makes for a request; its own class, so a change of it shows here."""
    return ReqContext(
        req_id=req_id, num_prompt_tokens=num_prompt_tokens, num_tokens=num_tokens
    )


class _FakeTensor:
    def __init__(self, buf: ctypes.Array) -> None:
        self._buf = buf
        self.device = types.SimpleNamespace(type="cpu", index=0)

    def data_ptr(self) -> int:
        return ctypes.addressof(self._buf)


class TestDS41NVMeKVOffload(unittest.TestCase):
    def test_slab_geometry_and_trailer_crc(self) -> None:
        self.assertEqual(DS41_SLAB_BYTES, 229376)
        self.assertEqual(DS41_SLAB_BYTES % 4096, 0)
        self.assertGreaterEqual(DS41_SLAB_BYTES - DS41_BLOCK_BYTES, TRAILER_STRUCT.size)

        payload = os.urandom(DS41_BLOCK_BYTES)
        import zlib

        crc = zlib.crc32(payload) & 0xFFFFFFFF
        tr = pack_slab_trailer(0xCAFEBABE, 42, 0x123456789ABCDEF0, 7, DS41_BLOCK_BYTES, crc)
        self.assertTrue(
            verify_slab_trailer(
                tr,
                expected_boot_epoch=0xCAFEBABE,
                expected_generation=42,
                expected_key_hash64=0x123456789ABCDEF0,
                expected_slot_id=7,
                expected_payload_bytes=DS41_BLOCK_BYTES,
                payload=payload,
            )
        )
        # Single-bit flip in payload MUST fail verification.
        corrupted = bytearray(payload)
        corrupted[12345] ^= 0x01
        self.assertFalse(
            verify_slab_trailer(
                tr,
                expected_boot_epoch=0xCAFEBABE,
                expected_generation=42,
                expected_key_hash64=0x123456789ABCDEF0,
                expected_slot_id=7,
                expected_payload_bytes=DS41_BLOCK_BYTES,
                payload=bytes(corrupted),
            )
        )
        # Cleared CRC flag bit MUST fail verification when verify_crc=True.
        tr_no_crc = pack_slab_trailer(
            0xCAFEBABE, 42, 0x123456789ABCDEF0, 7, DS41_BLOCK_BYTES, 0, flags=0
        )
        self.assertFalse(
            verify_slab_trailer(
                tr_no_crc,
                expected_boot_epoch=0xCAFEBABE,
                expected_generation=42,
                expected_key_hash64=0x123456789ABCDEF0,
                expected_slot_id=7,
                expected_payload_bytes=DS41_BLOCK_BYTES,
                payload=payload,
                verify_crc=True,
            )
        )
        # Wrong boot epoch MUST fail verification.
        self.assertFalse(
            verify_slab_trailer(
                tr,
                expected_boot_epoch=0xDEADBEEF,
                expected_generation=42,
                expected_key_hash64=0x123456789ABCDEF0,
                expected_slot_id=7,
                expected_payload_bytes=DS41_BLOCK_BYTES,
                payload=payload,
            )
        )

    def test_connector_blhnc_layout_and_writer_override(self) -> None:
        from unittest.mock import patch
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
            OffloadingConnector,
        )

        self.assertEqual(SparkNVMeKVConnector.get_required_kvcache_layout(None), "BLHNC")
        self.assertFalse(SparkNVMeKVConnector.requires_piecewise_for_cudagraph({}))

        extra: dict = {}

        def _fake_super_init(self_conn, vllm_config, role, kv_cache_config):
            self_conn.connector_worker = types.SimpleNamespace(_is_store_writer=False)

        cfg = types.SimpleNamespace(
            kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config=extra)
        )
        with patch.object(OffloadingConnector, "__init__", _fake_super_init):
            conn = SparkNVMeKVConnector(cfg, KVConnectorRole.WORKER, kv_cache_config=None)
        self.assertEqual(extra["spec_name"], "SparkNVMeOffloadingSpec")
        self.assertEqual(extra["blocks_per_chunk"], 1)
        self.assertFalse(extra["offload_prompt_only"])
        self.assertTrue(conn.connector_worker._is_store_writer)

    def test_manager_eviction_pin_safety_and_min_tokens(self) -> None:
        mgr = SparkNVMeOffloadingManager(
            num_slots=4,
            slab_bytes=DS41_SLAB_BYTES,
            boot_epoch=0x11223344,
            min_offload_tokens=4096,
        )

        # Tiny prompt (< 4096 tokens) is skipped cleanly without retries or writes.
        tiny_ctx = _TestReqContext(req_id="tiny", num_prompt_tokens=1024, num_tokens=1024)
        k_tiny = [make_offload_key(b"tiny0", 0)]
        out_tiny = mgr.prepare_store(k_tiny, tiny_ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.assertIsNotNone(out_tiny)
        self.assertEqual(out_tiny.keys_to_store, [])
        self.assertEqual(out_tiny.keys_to_retry, [])
        self.assertEqual(mgr.lookup(k_tiny[0], tiny_ctx), LookupResult.MISS)

        # Eligible prompt (>= 4096 tokens) fills all 4 slabs.
        ctx1 = _TestReqContext(req_id="r1", num_prompt_tokens=8192, num_tokens=8192)
        keys = [make_offload_key(f"blk{i}".encode(), 0) for i in range(4)]
        out1 = mgr.prepare_store(keys, ctx1, trigger=StoreTrigger.ON_COMPUTE)
        assert out1 is not None
        self.assertEqual(out1.keys_to_store, keys)
        self.assertEqual(out1.keys_to_retry, [])
        self.assertEqual(mgr.num_pinned, 4)
        # While store is in flight, lookup returns HIT_PENDING (not HIT).
        self.assertEqual(mgr.lookup(keys[0], ctx1), LookupResult.HIT_PENDING)

        # While all 4 slabs are pinned in flight, a 5th key MUST defer via keys_to_retry.
        k_extra = [make_offload_key(b"blk4", 0), make_offload_key(b"blk5", 0)]
        out_full = mgr.prepare_store(k_extra, ctx1, trigger=StoreTrigger.ON_COMPUTE)
        assert out_full is not None
        self.assertEqual(out_full.keys_to_store, [])
        self.assertEqual(out_full.keys_to_retry, k_extra)

        # Complete store across all ranks -> slabs become ready and unpinned.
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
        self.assertEqual(mgr.num_resident, 4)
        self.assertEqual(mgr.num_pinned, 0)
        self.assertEqual(mgr.lookup(keys[0], ctx1), LookupResult.HIT)

        # Pin keys[1] via commit_hits + prepare_load.
        ctx2 = _TestReqContext(req_id="r2", num_prompt_tokens=8192, num_tokens=8192)
        self.assertIsNotNone(mgr.commit_hits([keys[1]], ctx2))
        load_spec = mgr.prepare_load([keys[1]], ctx2)
        self.assertIsInstance(load_spec, NVMeLoadStoreSpec)
        self.assertEqual(mgr.num_pinned, 1)

        # Storing blk4 evicts the prompt's last block: its prefix stays usable.
        out_evict = mgr.prepare_store([k_extra[0]], ctx1, trigger=StoreTrigger.ON_COMPUTE)
        assert out_evict is not None
        self.assertEqual(out_evict.keys_to_store, [k_extra[0]])
        self.assertEqual(out_evict.evicted_keys, [keys[3]])
        self.assertEqual(mgr.lookup(keys[1], ctx2), LookupResult.HIT)

        # Release load pin.
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=(keys[1],), req_context=ctx2, trigger=None, success=True
                    ),
                )
            )
        )
        self.assertEqual(mgr.num_pinned, 1)  # Only k_extra[0] store still pinned.

        # Failed store rolls back entry and returns slot to free list.
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=(k_extra[0],),
                        req_context=ctx1,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=False,
                    ),
                )
            )
        )
        self.assertEqual(mgr.lookup(k_extra[0], ctx1), LookupResult.MISS)
        self.assertEqual(mgr.num_pinned, 0)

        # Unscheduled commit_hits pin is cleaned up by on_schedule_end.
        ctx3 = _TestReqContext(req_id="r3", num_prompt_tokens=8192, num_tokens=8192)
        self.assertIsNotNone(mgr.commit_hits([keys[0]], ctx3))
        self.assertEqual(mgr.num_pinned, 1)
        mgr.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=[]
            )
        )
        self.assertEqual(mgr.num_pinned, 0)

    def test_worker_bit_exact_roundtrip_and_corruption_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            num_gpu_blocks = 12
            rng = random.Random(20261218)
            raw_init = rng.randbytes(num_gpu_blocks * DS41_BLOCK_BYTES)
            gpu_pool = (ctypes.c_uint8 * len(raw_init)).from_buffer_copy(raw_init)
            golden = bytes(gpu_pool)

            kv_caches = CanonicalKVCaches(
                tensors=[CanonicalKVCacheTensor(_FakeTensor(gpu_pool), DS41_BLOCK_BYTES)],
                group_data_refs=[[CanonicalKVCacheRef(0, DS41_BLOCK_BYTES)] for _ in range(8)],
            )
            ring_path = os.path.join(tmp, "kv_ring_r0.bin")
            boot_epoch = 0x55AA123456789ABC
            worker = SparkNVMeOffloadingWorker(
                kv_caches=kv_caches,
                ring_path=ring_path,
                num_slots=32,
                boot_epoch=boot_epoch,
                verify_crc=True,
                use_native=False,
            )
            try:
                # Simulate offloading 4 G0 FullAttn+Indexer blocks + 7 G1..G7 SWA blocks.
                src_blocks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
                keys = [make_offload_key(f"g0_{i}".encode(), 0) for i in range(4)] + [
                    make_offload_key(f"swa_{g}".encode(), g) for g in range(1, 8)
                ]
                slots = list(range(len(src_blocks)))
                gens = [100 + i for i in range(len(src_blocks))]
                hashes = [offload_key_hash64(k) for k in keys]

                base_ptr = ctypes.addressof(gpu_pool)
                ptrs = array.array(
                    "Q", (base_ptr + b * DS41_BLOCK_BYTES for b in src_blocks)
                )
                sizes = array.array("Q", [DS41_BLOCK_BYTES] * len(src_blocks))
                dev_ptrs = DevicePointers(
                    ptrs=ptrs,
                    sizes=sizes,
                    group_block_counts=(4, 1, 1, 1, 1, 1, 1, 1),
                    group_data_ref_counts=(1,) * 8,
                    block_indices=(0,) * 8,
                )
                spec = NVMeLoadStoreSpec(slots, gens, hashes, boot_epoch)

                self.assertTrue(worker.submit_store(1, dev_ptrs, spec))
                worker.wait({1})
                res = worker.get_finished()
                self.assertEqual(len(res), 1)
                self.assertTrue(res[0].success)
                self.assertEqual(res[0].transfer_size, len(src_blocks) * DS41_BLOCK_BYTES)

                # Clobber GPU blocks (simulate RAM eviction + reuse by another session).
                for b in src_blocks:
                    ctypes.memset(base_ptr + b * DS41_BLOCK_BYTES, 0xEE, DS41_BLOCK_BYTES)
                self.assertNotEqual(bytes(gpu_pool), golden)

                # Reload from NVMe -> MUST be 0-ULP bit-identical!
                self.assertTrue(worker.submit_load(2, spec, dev_ptrs, expedited=True))
                worker.wait({2})
                res2 = worker.get_finished()
                self.assertEqual(len(res2), 1)
                self.assertTrue(res2[0].success)
                self.assertEqual(
                    bytes(gpu_pool),
                    golden,
                    "NVMe restored KV blocks diverged from golden GPU KV!",
                )

                # Fault injection: flip 1 bit on disk inside slab 3 -> MUST fail closed!
                with open(ring_path, "r+b") as f:
                    f.seek(3 * DS41_SLAB_BYTES + 4096)
                    b = f.read(1)
                    f.seek(3 * DS41_SLAB_BYTES + 4096)
                    f.write(bytes([b[0] ^ 0x80]))

                self.assertTrue(worker.submit_load(3, spec, dev_ptrs))
                worker.wait({3})
                res3 = worker.get_finished()
                self.assertEqual(len(res3), 1)
                self.assertFalse(res3[0].success)
            finally:
                worker.shutdown()

    def test_spec_zero_knob_defaults(self) -> None:
        cfg = types.SimpleNamespace(
            engine_id="eng-test-123",
            extra_config={},
            groups=[types.SimpleNamespace(tokens_per_block=256)],
            cache=types.SimpleNamespace(tokens_per_hash=128, blocks_per_chunk=1),
            parallel=types.SimpleNamespace(rank=2),
            worker_kv_bytes_per_block=DS41_BLOCK_BYTES,
            canonical_layout=False,
            enable_kv_cache_events=False,
        )
        spec = SparkNVMeOffloadingSpec(cfg)
        self.assertFalse(spec.offload_prompt_only)
        self.assertFalse(spec.replicated_layout)
        self.assertEqual(spec.slab_bytes, DS41_SLAB_BYTES)
        self.assertEqual(spec.min_offload_tokens, 4096)
        self.assertEqual(spec.num_slots, (64 * 1024**3) // DS41_SLAB_BYTES)
        # Restores load whole blocks unless a profile asks for the two-phase recall.
        self.assertTrue(spec.get_ring_file_path().endswith("kv_ring_r2.bin"))
        self.assertIsInstance(spec.get_manager(), SparkNVMeOffloadingManager)

        # A former setting may only name the value that is left.
        for name, only, other in (
            ("nvme_eviction_policy", "leaf_first", "lru"),
            ("nvme_defer_stores_during_expert_io", True, False),
            ("nvme_verify_crc", True, False),
            ("offload_prompt_only", False, True),
        ):
            cfg.extra_config = {name: only}
            SparkNVMeOffloadingSpec(cfg)
            cfg.extra_config = {name: other}
            with self.assertRaisesRegex(ValueError, name):
                SparkNVMeOffloadingSpec(cfg)

    def test_default_stream_is_named_so_the_engine_waits_for_it(self) -> None:
        # Handle 0 tells the engine there is nothing to wait for.
        self.assertEqual(stream_handle(types.SimpleNamespace(cuda_stream=0)), 1)
        self.assertEqual(stream_handle(types.SimpleNamespace(cuda_stream=0x7F00)), 0x7F00)

    def test_the_oldest_block_goes_while_every_end_of_a_chain_is_in_use(self) -> None:
        mgr = SparkNVMeOffloadingManager(
            num_slots=8,
            slab_bytes=DS41_SLAB_BYTES,
            boot_epoch=0x55667788,
            min_offload_tokens=0,
        )

        def stored(keys, context) -> None:
            transfer = CompletedTransfer(
                keys=tuple(keys),
                req_context=context,
                trigger=StoreTrigger.ON_COMPUTE,
                success=True,
            )
            mgr.on_step_end(StepEndContext(transfers=(transfer,)))

        # One conversation fills the ring, and its last block is still being written: the
        # only end of a chain is pinned, and every stored block has a block after it.
        ctx_a = _TestReqContext(req_id="a", num_prompt_tokens=2048, num_tokens=2048)
        chain = [make_offload_key(f"A_{i}".encode(), 0) for i in range(8)]
        mgr.prepare_store(chain[:7], ctx_a, trigger=StoreTrigger.ON_COMPUTE)
        stored(chain[:7], ctx_a)
        mgr.prepare_store(chain[7:], ctx_a, trigger=StoreTrigger.ON_COMPUTE)

        # Another request's blocks still get their slots: the longest unused ones.
        ctx_b = _TestReqContext(req_id="b", num_prompt_tokens=768, num_tokens=768)
        blocks = [make_offload_key(f"B_{i}".encode(), 0) for i in range(3)]
        out = mgr.prepare_store(blocks[:2], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        self.assertEqual(out.keys_to_store, blocks[:2])
        self.assertEqual(out.evicted_keys, chain[:2])

        # With the last block written there is an end that can go again, and it goes first.
        stored(chain[7:], ctx_a)
        out = mgr.prepare_store(blocks[2:], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        self.assertEqual(out.evicted_keys, chain[7:])

        # Nothing stored is free of pins: the store waits, and nothing is evicted.
        mgr.reset_cache()
        mgr.prepare_store(chain, ctx_a, trigger=StoreTrigger.ON_COMPUTE)
        out = mgr.prepare_store(blocks[:1], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        self.assertEqual((out.keys_to_store, out.evicted_keys), ([], []))
        self.assertEqual(out.keys_to_retry, blocks[:1])

    def test_manager_leaf_first_eviction_preserves_prefixes_and_shared_roots(self) -> None:
        mgr = SparkNVMeOffloadingManager(
            num_slots=8,
            slab_bytes=DS41_SLAB_BYTES,
            boot_epoch=0x55667788,
            min_offload_tokens=0,
        )
        # Store an 8-block causal prefix chain A_0..A_7 filling all 8 ring slots.
        ctx_a = _TestReqContext(req_id="sess-a", num_prompt_tokens=2048, num_tokens=2048)
        chain_a = [make_offload_key(f"A_{i}".encode(), 0) for i in range(8)]
        out_a = mgr.prepare_store(chain_a, ctx_a, trigger=StoreTrigger.ON_COMPUTE)
        assert out_a is not None
        self.assertEqual(list(out_a.store_spec.slot_ids), list(range(8)))
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(chain_a),
                        req_context=ctx_a,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_a)

        # Store a 3-block prompt B_0..B_2: leaf_first MUST trim tail blocks
        # A_7, A_6, A_5 backward (preserving A_0..A_4 left-to-right prefix!)
        # and sort reclaimed slots ascending [5, 6, 7] for contiguous NVMe writes.
        ctx_b = _TestReqContext(req_id="sess-b", num_prompt_tokens=768, num_tokens=768)
        chain_b = [make_offload_key(f"B_{i}".encode(), 0) for i in range(3)]
        out_b = mgr.prepare_store(chain_b, ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out_b is not None
        self.assertEqual(out_b.evicted_keys, [chain_a[7], chain_a[6], chain_a[5]])
        self.assertEqual(list(out_b.store_spec.slot_ids), [5, 6, 7])
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(chain_b),
                        req_context=ctx_b,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        for kept in chain_a[:5]:
            self.assertEqual(mgr.lookup(kept, ctx_a), LookupResult.HIT)
        for trimmed in chain_a[5:]:
            self.assertEqual(mgr.lookup(trimmed, ctx_a), LookupResult.MISS)

        # Shared system-prompt root test: branch C off A_0..A_1, then evict 4 slabs.
        # Even if A_0..A_1 were older, they have live children (A_2 and C_2) so
        # leaf_first trims leaves first and never punches a root hole in A_0..A_1.
        mgr.reset_cache()
        root = [make_offload_key(f"SYS_{i}".encode(), 0) for i in range(2)]
        branch_old = [make_offload_key(f"OLD_{i}".encode(), 0) for i in range(3)]
        branch_new = [make_offload_key(f"NEW_{i}".encode(), 0) for i in range(3)]

        ctx_old = _TestReqContext(req_id="old", num_prompt_tokens=1280, num_tokens=1280)
        out_old = mgr.prepare_store(
            root + branch_old, ctx_old, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out_old is not None
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(root + branch_old),
                        req_context=ctx_old,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )

        ctx_new = _TestReqContext(req_id="new", num_prompt_tokens=1280, num_tokens=1280)
        self.assertIsNotNone(mgr.commit_hits(root, ctx_new))
        _ = mgr.prepare_load(root, ctx_new)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(root), req_context=ctx_new, trigger=None, success=True
                    ),
                )
            )
        )
        out_new = mgr.prepare_store(branch_new, ctx_new, trigger=StoreTrigger.ON_COMPUTE)
        assert out_new is not None
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(branch_new),
                        req_context=ctx_new,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        self.assertEqual(mgr.num_resident, 8)

        # Evict 3 slabs for an unrelated request: ONLY branch_old leaves
        # (OLD_2, OLD_1, OLD_0) are trimmed; shared root SYS_0..SYS_1 and
        # newer branch NEW_0..NEW_2 remain 100% resident!
        ctx_other = _TestReqContext(req_id="other", num_prompt_tokens=768, num_tokens=768)
        other_keys = [make_offload_key(f"OTH_{i}".encode(), 0) for i in range(3)]
        out_other = mgr.prepare_store(
            other_keys, ctx_other, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out_other is not None
        self.assertEqual(
            out_other.evicted_keys,
            [branch_old[2], branch_old[1], branch_old[0]],
        )
        for rk in root + branch_new:
            self.assertEqual(mgr.lookup(rk, ctx_new), LookupResult.HIT)

        # Lookup-only prefix hit (e.g. root still resident on GPU so commit_hits
        # is skipped and OnComputeStoreHandler offers only the new suffix block):
        # lookup() must still link the causal tail so root stays non-leaf.
        mgr.reset_cache()
        out_seed = mgr.prepare_store(root, ctx_old, trigger=StoreTrigger.ON_COMPUTE)
        assert out_seed is not None
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(root),
                        req_context=ctx_old,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_old)

        ctx_gpu_hit = _TestReqContext(
            req_id="gpu-hit", num_prompt_tokens=1024, num_tokens=1024
        )
        for rk in root:
            self.assertEqual(mgr.lookup(rk, ctx_gpu_hit), LookupResult.HIT)
        suffix = [make_offload_key(f"SUF_{i}".encode(), 0) for i in range(6)]
        out_suf = mgr.prepare_store(suffix, ctx_gpu_hit, trigger=StoreTrigger.ON_COMPUTE)
        assert out_suf is not None
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(suffix),
                        req_context=ctx_gpu_hit,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        # Ring is now full (2 root + 6 suffix = 8). Evicting 1 slab must evict
        # suffix[-1] (SUF_5), NEVER root[1] (SYS_1)!
        ctx_ev = _TestReqContext(req_id="ev1", num_prompt_tokens=256, num_tokens=256)
        out_ev1 = mgr.prepare_store(
            [make_offload_key(b"EV_0", 0)], ctx_ev, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out_ev1 is not None
        self.assertEqual(out_ev1.evicted_keys, [suffix[-1]])
        for rk in root:
            self.assertEqual(mgr.lookup(rk, ctx_gpu_hit), LookupResult.HIT)

        # Split GPU+NVMe hit & sparse SWA window recall:
        # 1. Store Session A (A_0..A_4, 5 blocks) at t1.
        # 2. Store idle Session B (B_0..B_2, 3 blocks) at t2 -> ring full (8/8).
        # 3. At t3, Session A hits A_0..A_2 in GPU RAM and recalls ONLY A_3..A_4
        #    from NVMe (or recalls only the trailing SWA window chunk).
        #    Ancestor warmth propagation MUST refresh A_0..A_2 to t3 so that
        #    evicting 5 slabs trims A's tail (or B's older idle chain B_2..B_0
        #    first!) and NEVER evicts A_0..A_2 ahead of idle B_0..B_2!
        mgr.reset_cache()
        sess_a = [make_offload_key(f"SA_{i}".encode(), 0) for i in range(5)]
        sess_b = [make_offload_key(f"SB_{i}".encode(), 0) for i in range(3)]
        ctx_sa1 = _TestReqContext(req_id="sa1", num_prompt_tokens=1280, num_tokens=1280)
        ctx_sb1 = _TestReqContext(req_id="sb1", num_prompt_tokens=768, num_tokens=768)
        _ = mgr.prepare_store(sess_a, ctx_sa1, trigger=StoreTrigger.ON_COMPUTE)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(sess_a),
                        req_context=ctx_sa1,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_sa1)

        _ = mgr.prepare_store(sess_b, ctx_sb1, trigger=StoreTrigger.ON_COMPUTE)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(sess_b),
                        req_context=ctx_sb1,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_sb1)

        # Now Session A returns: A_0..A_2 hit in GPU RAM, only A_3..A_4 are
        # committed and loaded from NVMe.
        ctx_sa2 = _TestReqContext(req_id="sa2", num_prompt_tokens=1280, num_tokens=1280)
        self.assertIsNotNone(mgr.commit_hits(sess_a[3:], ctx_sa2))
        _ = mgr.prepare_load(sess_a[3:], ctx_sa2)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(sess_a[3:]),
                        req_context=ctx_sa2,
                        trigger=None,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_sa2)

        # Evict 3 slabs: idle Session B (B_2, B_1, B_0) is now OLDER than
        # recently-used Session A, so B_2..B_0 MUST be evicted first while ALL
        # 5 blocks of Session A (including GPU-hit A_0..A_2) stay warm on NVMe!
        ctx_c = _TestReqContext(req_id="sc", num_prompt_tokens=768, num_tokens=768)
        sess_c = [make_offload_key(f"SC_{i}".encode(), 0) for i in range(3)]
        out_c = mgr.prepare_store(sess_c, ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out_c is not None
        self.assertEqual(out_c.evicted_keys, [sess_b[2], sess_b[1], sess_b[0]])
        for ak in sess_a:
            self.assertEqual(mgr.lookup(ak, ctx_sa2), LookupResult.HIT)

        # Backward SWA window lookup (end-1, then end-2) must not regress causal
        # tail pointer away from end-1 when a new suffix block is appended.
        mgr.reset_cache()
        swa = [make_offload_key(f"SWA_{i}".encode(), 2) for i in range(3)]
        ctx_swa1 = _TestReqContext(req_id="swa1", num_prompt_tokens=768, num_tokens=768)
        _ = mgr.prepare_store(swa, ctx_swa1, trigger=StoreTrigger.ON_COMPUTE)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(swa),
                        req_context=ctx_swa1,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_swa1)

        ctx_swa2 = _TestReqContext(req_id="swa2", num_prompt_tokens=1024, num_tokens=1024)
        # Backward probe: SWA_2 first, then SWA_1
        self.assertEqual(mgr.lookup(swa[2], ctx_swa2), LookupResult.HIT)
        self.assertEqual(mgr.lookup(swa[1], ctx_swa2), LookupResult.HIT)
        swa_ext = make_offload_key(b"SWA_3", 2)
        _ = mgr.prepare_store([swa_ext], ctx_swa2, trigger=StoreTrigger.ON_COMPUTE)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=(swa_ext,),
                        req_context=ctx_swa2,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        # SWA_2 must be non-leaf (parent of SWA_3), so filling + evicting 1 slab
        # trims SWA_3 first, never SWA_2!
        fill_keys = [make_offload_key(f"FILL_{i}".encode(), 2) for i in range(5)]
        ctx_fill = _TestReqContext(req_id="fill", num_prompt_tokens=1280, num_tokens=1280)
        out_fill = mgr.prepare_store(fill_keys, ctx_fill, trigger=StoreTrigger.ON_COMPUTE)
        assert out_fill is not None
        self.assertEqual(out_fill.evicted_keys, [swa_ext])
        self.assertEqual(mgr.lookup(swa[2], ctx_swa2), LookupResult.HIT)

        # 100%-GPU-hit extension when NVMe ring is full:
        # OnComputeStoreHandler offers [A_0..A_4, A_5] in a single prepare_store
        # without calling lookup/commit_hits/prepare_load first. Existing A_0..A_4
        # MUST be refreshed before slot eviction so idle B_2 is evicted, NEVER A_4!
        mgr.reset_cache()
        ga = [make_offload_key(f"GA_{i}".encode(), 0) for i in range(5)]
        gb = [make_offload_key(f"GB_{i}".encode(), 0) for i in range(3)]
        ctx_ga1 = _TestReqContext(req_id="ga1", num_prompt_tokens=1280, num_tokens=1280)
        ctx_gb1 = _TestReqContext(req_id="gb1", num_prompt_tokens=768, num_tokens=768)
        _ = mgr.prepare_store(ga, ctx_ga1, trigger=StoreTrigger.ON_COMPUTE)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(ga),
                        req_context=ctx_ga1,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_ga1)
        _ = mgr.prepare_store(gb, ctx_gb1, trigger=StoreTrigger.ON_COMPUTE)
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(gb),
                        req_context=ctx_gb1,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        mgr.on_request_finished(ctx_gb1)

        ga_ext = make_offload_key(b"GA_5", 0)
        ctx_ga2 = _TestReqContext(req_id="ga2", num_prompt_tokens=1536, num_tokens=1536)
        out_ga2 = mgr.prepare_store(
            ga + [ga_ext], ctx_ga2, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out_ga2 is not None
        self.assertEqual(out_ga2.keys_to_store, [ga_ext])
        self.assertEqual(out_ga2.evicted_keys, [gb[2]])
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=(ga_ext,),
                        req_context=ctx_ga2,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        for ak in ga + [ga_ext]:
            self.assertEqual(mgr.lookup(ak, ctx_ga2), LookupResult.HIT)

    def test_worker_coalesced_io_and_expert_demand_store_deferral(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            num_blocks = 16
            rng = random.Random(20261220)
            raw_init = rng.randbytes(num_blocks * DS41_BLOCK_BYTES)
            gpu_pool = (ctypes.c_uint8 * len(raw_init)).from_buffer_copy(raw_init)
            golden = bytes(gpu_pool)

            kv_caches = CanonicalKVCaches(
                tensors=[CanonicalKVCacheTensor(_FakeTensor(gpu_pool), DS41_BLOCK_BYTES)],
                group_data_refs=[[CanonicalKVCacheRef(0, DS41_BLOCK_BYTES)]],
            )
            ring_path = os.path.join(tmp, "kv_ring_coalesce.bin")
            boot_epoch = 0xAABBCCDDEEFF0011
            expert_busy = True

            worker = SparkNVMeOffloadingWorker(
                kv_caches=kv_caches,
                ring_path=ring_path,
                num_slots=32,
                boot_epoch=boot_epoch,
                verify_crc=True,
                max_deferred_store_blocks=32,
                expert_io_busy_fn=lambda: expert_busy,
                use_native=False,
            )
            try:
                base_ptr = ctypes.addressof(gpu_pool)
                ptrs = array.array(
                    "Q", (base_ptr + b * DS41_BLOCK_BYTES for b in range(num_blocks))
                )
                sizes = array.array("Q", [DS41_BLOCK_BYTES] * num_blocks)
                dptrs = DevicePointers(
                    ptrs=ptrs,
                    sizes=sizes,
                    group_block_counts=(num_blocks,),
                    group_data_ref_counts=(1,),
                    block_indices=(0,),
                )
                slots = list(range(num_blocks))
                gens = [200 + i for i in range(num_blocks)]
                hashes = [
                    offload_key_hash64(make_offload_key(f"c_{i}".encode(), 0))
                    for i in range(num_blocks)
                ]
                spec = NVMeLoadStoreSpec(slots, gens, hashes, boot_epoch)

                # While expert NVMe demand I/O is active, background store defers.
                self.assertTrue(worker.submit_store(101, dptrs, spec))
                self.assertEqual(worker.num_deferred_stores, 1)
                self.assertEqual(worker.get_finished(), [])
                self.assertEqual(worker._engine.io_syscalls, 0)  # type: ignore[union-attr]

                # Once expert I/O goes idle, get_finished() flushes the deferred store
                # in a single 16-slab coalesced pwrite syscall.
                expert_busy = False
                _ = worker.get_finished()
                worker.wait({101})
                done1 = worker.get_finished()
                self.assertEqual(worker.num_deferred_stores, 0)
                self.assertEqual(len(done1), 1)
                self.assertTrue(done1[0].success)
                self.assertEqual(worker._engine.io_syscalls, 1)  # type: ignore[union-attr]

                # Clobber and reload all 16 contiguous slabs in a single pread syscall.
                ctypes.memset(base_ptr, 0x33, num_blocks * DS41_BLOCK_BYTES)
                self.assertTrue(worker.submit_load(102, spec, dptrs))
                worker.wait({102})
                done2 = worker.get_finished()
                self.assertEqual(len(done2), 1)
                self.assertTrue(done2[0].success)
                self.assertEqual(bytes(gpu_pool), golden)
                self.assertEqual(worker._engine.io_syscalls, 2)  # type: ignore[union-attr]

                # Preemption safety: wait({job_id}) while expert_busy=True MUST flush
                # immediately rather than deadlocking behind expert demand reads.
                expert_busy = True
                self.assertTrue(worker.submit_store(103, dptrs, spec))
                self.assertEqual(worker.num_deferred_stores, 1)
                worker.wait({103})
                done3 = worker.get_finished()
                self.assertEqual(worker.num_deferred_stores, 0)
                self.assertEqual(len(done3), 1)
                self.assertTrue(done3[0].success)
            finally:
                worker.shutdown()

    def test_tp4_local_rings_and_single_rank_fault_consensus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = 4
            boot_epoch = 0x9988776655443322
            mgr = SparkNVMeOffloadingManager(
                num_slots=16,
                slab_bytes=DS41_SLAB_BYTES,
                boot_epoch=boot_epoch,
                min_offload_tokens=4096,
            )
            rng = random.Random(42)
            # All 4 TP ranks hold identical replicated DSv4.1 MLA KV bytes.
            raw = rng.randbytes(4 * DS41_BLOCK_BYTES)
            pools = [
                (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw) for _ in range(tp)
            ]
            workers = [
                SparkNVMeOffloadingWorker(
                    kv_caches=CanonicalKVCaches(
                        tensors=[CanonicalKVCacheTensor(_FakeTensor(pools[r]), DS41_BLOCK_BYTES)],
                        group_data_refs=[[CanonicalKVCacheRef(0, DS41_BLOCK_BYTES)]],
                    ),
                    ring_path=os.path.join(tmp, f"kv_ring_r{r}.bin"),
                    num_slots=16,
                    boot_epoch=boot_epoch,
                    verify_crc=True,
                    use_native=False,
                )
                for r in range(tp)
            ]
            try:
                ctx = _TestReqContext(req_id="tp4-req", num_prompt_tokens=8192, num_tokens=8192)
                keys = [make_offload_key(f"k{i}".encode(), 0) for i in range(3)]
                store_out = mgr.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
                assert store_out is not None
                for r, w in enumerate(workers):
                    base = ctypes.addressof(pools[r])
                    dptrs = DevicePointers(
                        ptrs=array.array("Q", (base + (i + 1) * DS41_BLOCK_BYTES for i in range(3))),
                        sizes=array.array("Q", [DS41_BLOCK_BYTES] * 3),
                        group_block_counts=(3,),
                        group_data_ref_counts=(1,),
                        block_indices=(0,),
                    )
                    self.assertTrue(w.submit_store(10, dptrs, store_out.store_spec))
                all_ok = True
                for w in workers:
                    w.wait({10})
                    res = w.get_finished()
                    all_ok &= len(res) == 1 and res[0].success
                self.assertTrue(all_ok)
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(keys),
                                req_context=ctx,
                                trigger=StoreTrigger.ON_COMPUTE,
                                success=all_ok,
                            ),
                        )
                    )
                )

                # Corrupt ONLY rank 2's local NVMe file on slab of keys[1].
                slot1 = int(store_out.store_spec.slot_ids[1])
                r2_path = os.path.join(tmp, "kv_ring_r2.bin")
                with open(r2_path, "r+b") as f:
                    f.seek(slot1 * DS41_SLAB_BYTES + 128)
                    b = f.read(1)
                    f.seek(slot1 * DS41_SLAB_BYTES + 128)
                    f.write(bytes([b[0] ^ 0xFF]))

                ctx_reload = _TestReqContext(req_id="tp4-reload", num_prompt_tokens=8192, num_tokens=8192)
                self.assertIsNotNone(mgr.commit_hits(keys, ctx_reload))
                load_spec = mgr.prepare_load(keys, ctx_reload)
                rank_outcomes = []
                for r, w in enumerate(workers):
                    base = ctypes.addressof(pools[r])
                    dptrs = DevicePointers(
                        ptrs=array.array("Q", (base + (i + 1) * DS41_BLOCK_BYTES for i in range(3))),
                        sizes=array.array("Q", [DS41_BLOCK_BYTES] * 3),
                        group_block_counts=(3,),
                        group_data_ref_counts=(1,),
                        block_indices=(0,),
                    )
                    self.assertTrue(w.submit_load(11, load_spec, dptrs))
                for w in workers:
                    w.wait({11})
                    res = w.get_finished()
                    rank_outcomes.append(res[0].success)
                self.assertEqual(rank_outcomes, [True, True, False, True])

                # Scheduler aggregates any-rank failure -> evicts keys cluster-wide.
                mgr.on_step_end(
                    StepEndContext(
                        transfers=(
                            CompletedTransfer(
                                keys=tuple(keys),
                                req_context=ctx_reload,
                                trigger=None,
                                success=all(rank_outcomes),
                            ),
                        )
                    )
                )
                for k in keys:
                    self.assertEqual(mgr.lookup(k, ctx_reload), LookupResult.MISS)
            finally:
                for w in workers:
                    w.shutdown()

    def test_reset_cache_invalidates_and_bumps_generation(self) -> None:
        mgr = SparkNVMeOffloadingManager(
            num_slots=4,
            slab_bytes=DS41_SLAB_BYTES,
            boot_epoch=0x1234,
            min_offload_tokens=0,
        )
        ctx = _TestReqContext(req_id="r0", num_prompt_tokens=4096, num_tokens=4096)
        k = make_offload_key(b"same_hash", 0)
        out1 = mgr.prepare_store([k], ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out1 is not None
        gen1 = int(out1.store_spec.generations[0])
        mgr.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=(k,), req_context=ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
                    ),
                )
            )
        )
        mgr.reset_cache()
        self.assertEqual(mgr.lookup(k, ctx), LookupResult.MISS)
        out2 = mgr.prepare_store([k], ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out2 is not None
        gen2 = int(out2.store_spec.generations[0])
        self.assertGreater(gen2, gen1)

    def test_native_cuda_uring_roundtrip_fault_and_lifecycle(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        from spark_ds41.kv_offload import _native

        try:
            mod = _native.load()
        except Exception as exc:
            self.skipTest(f"native _kv_uring unavailable: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            # Nested non-existent subdir verifies auto-makedirs for native path.
            ring_path = os.path.join(tmp, "nested", "kv_ring_r0.bin")
            device = torch.device("cuda", 0)
            num_blocks = 32
            src = torch.randint(
                0, 256, (num_blocks, DS41_BLOCK_BYTES), dtype=torch.uint8, device=device
            )
            golden = src.clone()
            torch.cuda.synchronize()

            kv_caches = CanonicalKVCaches(
                tensors=[CanonicalKVCacheTensor(src, DS41_BLOCK_BYTES)],
                group_data_refs=[[CanonicalKVCacheRef(0, DS41_BLOCK_BYTES)]],
            )
            boot_epoch = 0xCAFEBABE12345678
            worker = SparkNVMeOffloadingWorker(
                kv_caches=kv_caches,
                ring_path=ring_path,
                num_slots=64,
                boot_epoch=boot_epoch,
                verify_crc=True,
                use_native=True,
            )
            try:
                base = src.data_ptr()
                ptrs = array.array("Q", (base + i * DS41_BLOCK_BYTES for i in range(num_blocks)))
                sizes = array.array("Q", [DS41_BLOCK_BYTES] * num_blocks)
                slots = list(range(num_blocks))
                gens = [1000 + i for i in range(num_blocks)]
                hashes = [
                    offload_key_hash64(make_offload_key(f"gpu_blk_{i}".encode(), 0))
                    for i in range(num_blocks)
                ]
                dptrs = DevicePointers(
                    ptrs=ptrs,
                    sizes=sizes,
                    group_block_counts=(num_blocks,),
                    group_data_ref_counts=(1,),
                    block_indices=(0,),
                )
                spec = NVMeLoadStoreSpec(slots, gens, hashes, boot_epoch)

                self.assertTrue(worker.submit_store(1, dptrs, spec))
                worker.wait({1})
                r1 = worker.get_finished()
                self.assertEqual(len(r1), 1)
                self.assertTrue(r1[0].success)
                self.assertEqual(r1[0].transfer_size, num_blocks * DS41_BLOCK_BYTES)

                # Clobber GPU tensor and reload bit-exact.
                src.fill_(0xAA)
                torch.cuda.synchronize()
                self.assertFalse(torch.equal(src, golden))

                self.assertTrue(worker.submit_load(2, spec, dptrs, expedited=True))
                worker.wait({2})
                r2 = worker.get_finished()
                self.assertEqual(len(r2), 1)
                self.assertTrue(r2[0].success)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(src, golden))

                # Fault injection #1: clear CRC flag bit in trailer of slab 5 -> MUST fail closed!
                flag_off = 5 * DS41_SLAB_BYTES + DS41_SLAB_BYTES - 20
                with open(ring_path, "r+b") as f:
                    f.seek(flag_off)
                    orig_flag = f.read(4)
                    f.seek(flag_off)
                    f.write(b"\x00\x00\x00\x00")
                self.assertTrue(worker.submit_load(3, spec, dptrs))
                worker.wait({3})
                r3 = worker.get_finished()
                self.assertEqual(len(r3), 1)
                self.assertFalse(r3[0].success)

                # Restore flag bit, flip 1 payload bit in slab 7 -> MUST fail closed!
                with open(ring_path, "r+b") as f:
                    f.seek(flag_off)
                    f.write(orig_flag)
                    f.seek(7 * DS41_SLAB_BYTES + 8192)
                    b = f.read(1)
                    f.seek(7 * DS41_SLAB_BYTES + 8192)
                    f.write(bytes([b[0] ^ 0x04]))
                self.assertTrue(worker.submit_load(4, spec, dptrs))
                worker.wait({4})
                r4 = worker.get_finished()
                self.assertEqual(len(r4), 1)
                self.assertFalse(r4[0].success)

                # Double close must be safe and post-close submit must fail cleanly.
                raw_handle = worker._engine.handle
                worker.shutdown()
                worker.shutdown()
                mod.close(raw_handle)
                with self.assertRaises(RuntimeError):
                    mod.submit_job(
                        raw_handle, 99, False, b"", b"", b"", b"", b"", False, 0
                    )
            finally:
                worker.shutdown()


def tearDownModule() -> None:
    for mod_name in reversed(_INSTALLED_STUB_MODULES):
        sys.modules.pop(mod_name, None)
    _INSTALLED_STUB_MODULES.clear()


if __name__ == "__main__":
    unittest.main()
