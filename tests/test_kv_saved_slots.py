# SPDX-License-Identifier: Apache-2.0
"""Conversations saved on NVMe across a restart, a crash and damage to the files.

The real manager and four real workers run over ordinary memory, with the workers'
portable engine (the native one's slab format and checks) and a small ring.
"""

from __future__ import annotations

import array
import contextlib
import ctypes
import errno
import io
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

# Installs the vLLM stand-ins when vLLM is absent.
from tests.test_kv_nvme_offload import (  # noqa: E402
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CompletedTransfer,
    DevicePointers,
    LookupResult,
    SparkNVMeOffloadingManager,
    SparkNVMeOffloadingSpec,
    SparkNVMeOffloadingWorker,
    StepEndContext,
    StoreTrigger,
    _FakeTensor,
    _TestReqContext,
    make_offload_key,
)

import recipe  # noqa: E402
from spark_ds41.kv_offload import saved_slots  # noqa: E402
from spark_ds41.kv_offload import worker as worker_module  # noqa: E402
from spark_ds41.kv_offload.saved_slots import SavedSlots, identity_digest  # noqa: E402
import spark_ds41f as spark  # noqa: E402
from spark_ds41f import lab  # noqa: E402

BLOCK = 8000
SLAB = 8192
RANKS = 4
GPU_BLOCKS = 40

# No expert or Engram reader shares the disk here. Asking for them on every transfer costs a
# failed import of torch each time on a machine without it.
no_neighbours = mock.patch.multiple(
    worker_module, _default_cotenant_active=lambda: (False, False),
    _default_expert_io_busy=lambda: False)


def setUpModule() -> None:
    no_neighbours.start()


def tearDownModule() -> None:
    no_neighbours.stop()


def content(name: str) -> bytes:
    return random.Random(name).randbytes(BLOCK)


def key(name: str) -> bytes:
    return make_offload_key(random.Random(f"key {name}").randbytes(32), 0)


class Engine:
    """One boot: the scheduler's manager and a worker for each rank."""

    def __init__(self, folder: str, *, profile: str = "profile", slots: int = 64,
                 saved: bool = True) -> None:
        self.folder = folder
        stamp = random.Random(profile).getrandbits(64)
        self.manager = SparkNVMeOffloadingManager(
            num_slots=slots, slab_bytes=SLAB, boot_epoch=stamp, min_offload_tokens=0,
            saved=SavedSlots(
                os.path.join(folder, saved_slots.FILE_NAME), num_slots=slots, slab_bytes=SLAB,
                identity=identity_digest(profile, ())) if saved else None)
        self.memory = [(ctypes.c_uint8 * (GPU_BLOCKS * BLOCK))() for _ in range(RANKS)]
        self.workers = [
            SparkNVMeOffloadingWorker(
                kv_caches=CanonicalKVCaches(
                    tensors=[CanonicalKVCacheTensor(_FakeTensor(pool), BLOCK)],
                    group_data_refs=[[CanonicalKVCacheRef(0, BLOCK)]]),
                ring_path=self.ring(rank), num_slots=slots, boot_epoch=stamp,
                use_native=False, expert_io_busy_fn=lambda: False)
            for rank, pool in enumerate(self.memory)]
        self.job = 0

    def ring(self, rank: int) -> str:
        return os.path.join(self.folder, f"kv_ring_r{rank}.bin")

    def _transfer(self, blocks: list[int], spec, store: bool) -> bool:
        self.job += 1
        for worker, pool in zip(self.workers, self.memory):
            base = ctypes.addressof(pool)
            pointers = DevicePointers(
                ptrs=array.array("Q", [base + block * BLOCK for block in blocks]),
                sizes=array.array("Q", [BLOCK] * len(blocks)),
                group_block_counts=(len(blocks),), group_data_ref_counts=(1,), block_indices=(0,))
            if store:
                worker.submit_store(self.job, pointers, spec)
            else:
                worker.submit_load(self.job, spec, pointers)
        done = []
        for worker in self.workers:
            worker.wait({self.job})
            done += [result.success for result in worker.get_finished()]
        return len(done) == RANKS and all(done)

    def save(self, request: str, names: list[str]) -> bool:
        blocks = list(range(1, len(names) + 1))
        for pool in self.memory:
            for block, name in zip(blocks, names):
                ctypes.memmove(ctypes.addressof(pool) + block * BLOCK, content(name), BLOCK)
        context = _TestReqContext(request, 8192, 8192)
        wanted = {key(name): block for name, block in zip(names, blocks)}
        plan = self.manager.prepare_store(list(wanted), context, trigger=StoreTrigger.ON_COMPUTE)
        ok = True
        if plan.keys_to_store:
            ok = self._transfer([wanted[k] for k in plan.keys_to_store], plan.store_spec, True)
            self.manager.on_step_end(StepEndContext(transfers=(CompletedTransfer(
                keys=tuple(plan.keys_to_store), req_context=context,
                trigger=StoreTrigger.ON_COMPUTE, success=ok),)))
        self.manager.on_request_finished(context)
        return ok

    def restore(self, request: str, names: list[str]) -> str:
        """``miss`` (prefill again), ``failed`` (dropped, then prefill again), ``right`` or ``WRONG``."""
        context = _TestReqContext(request, 8192, 8192)
        keys, blocks = [key(name) for name in names], list(range(1, len(names) + 1))
        if any(self.manager.lookup(k, context) is not LookupResult.HIT for k in keys):
            return "miss"
        self.manager.commit_hits(keys, context)
        spec = self.manager.prepare_load(keys, context)
        for pool in self.memory:
            ctypes.memset(ctypes.addressof(pool), 0xCC, GPU_BLOCKS * BLOCK)
        ok = self._transfer(blocks, spec, False)
        self.manager.on_step_end(StepEndContext(transfers=(CompletedTransfer(
            keys=tuple(keys), req_context=context, trigger=None, success=ok),)))
        self.manager.on_request_finished(context)
        if not ok:
            return "failed"
        return "right" if all(
            bytes(pool)[block * BLOCK:(block + 1) * BLOCK] == content(name)
            for pool in self.memory for block, name in zip(blocks, names)) else "WRONG"

    def stop(self) -> None:
        self.manager.shutdown()
        for worker in self.workers:
            worker.shutdown()


def flip(path: str, offset: int) -> None:
    with open(path, "r+b") as handle:
        handle.seek(offset)
        old = handle.read(1)
        handle.seek(offset)
        handle.write(bytes([old[0] ^ 1]))


TALK = [f"talk{i}" for i in range(6)]


class RestartTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.list = os.path.join(self.folder, saved_slots.FILE_NAME)

    def boot(self, **options) -> Engine:
        engine = Engine(self.folder, **options)
        self.addCleanup(engine.stop)
        return engine

    def first_boot(self, **options) -> None:
        engine = Engine(self.folder, **options)
        self.assertTrue(engine.save("a", TALK))
        engine.stop()

    def test_a_conversation_survives_a_restart_and_goes_on(self) -> None:
        self.first_boot()
        engine = self.boot()
        self.assertEqual(engine.restore("b", TALK), "right")
        # The next turn adds blocks beside the old ones, and both survive again.
        self.assertTrue(engine.save("b", [*TALK, "turn2"]))
        engine.stop()
        self.assertEqual(self.boot().restore("c", [*TALK, "turn2"]), "right")

    def test_without_the_list_a_restart_starts_empty(self) -> None:
        self.first_boot(saved=False)
        self.assertEqual(self.boot(saved=False).restore("b", TALK), "miss")

    def test_another_profile_starts_empty_and_cannot_read_the_old_blocks(self) -> None:
        self.first_boot()
        engine = self.boot(profile="another")
        self.assertEqual(engine.restore("b", TALK), "miss")
        # Even with the old slots, generations and keys in hand.
        context = _TestReqContext("x", 8192, 8192)
        plan = engine.manager.prepare_store([key(n) for n in TALK], context,
                                            trigger=StoreTrigger.ON_COMPUTE)
        self.assertFalse(engine._transfer(list(range(1, 7)), plan.store_spec, False))
        engine.stop()
        # And the first profile's list is gone with its blocks.
        self.assertEqual(self.boot().restore("c", TALK), "miss")

    def test_another_ring_size_starts_empty(self) -> None:
        self.first_boot()
        self.assertEqual(self.boot(slots=80).restore("b", TALK), "miss")

    def test_a_reset_holds_across_a_restart(self) -> None:
        engine = Engine(self.folder)
        engine.save("a", TALK)
        engine.manager.reset_cache()
        engine.save("b", ["after"])
        engine.stop()
        engine = self.boot()
        self.assertEqual({engine.restore(name, [name]) for name in TALK}, {"miss"})
        self.assertEqual(engine.restore("d", ["after"]), "right")

    def test_a_faulted_request_drops_stored_and_in_flight_blocks_across_a_restart(self) -> None:
        engine = Engine(self.folder)
        self.assertTrue(engine.save("keep", ["keep0", "keep1"]))
        self.assertTrue(engine.save("donor", TALK[:4]))

        # Start storing two extension blocks for a request sharing TALK[:4],
        # then simulate a numerical fault before the workers report completion.
        bad_ctx = _TestReqContext("bad", 8192, 8192)
        ext_keys = [key(name) for name in TALK[4:]]
        plan = engine.manager.prepare_store(
            [key(name) for name in TALK], bad_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.assertEqual(list(plan.keys_to_store), ext_keys)

        removed = engine.manager.invalidate_request_keys(
            [key(name) for name in TALK], req_id="bad"
        )
        self.assertEqual(removed, len(TALK))

        # Every ready and in-flight key of TALK misses immediately, while the
        # unrelated conversation stays intact.
        probe_ctx = _TestReqContext("probe", 8192, 8192)
        for name in TALK:
            self.assertEqual(engine.manager.lookup(key(name), probe_ctx), LookupResult.MISS)
        self.assertEqual(engine.restore("check-keep-1", ["keep0", "keep1"]), "right")

        # Any trailing finish-step store offer for the faulted request is suppressed.
        after_fault = engine.manager.prepare_store(
            [key(name) for name in TALK], bad_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.assertEqual(after_fault.keys_to_store, [])
        self.assertEqual(after_fault.keys_to_retry, [])

        # When the workers complete the in-flight DMA, poisoned slots are unlinked
        # rather than published or saved to kv_slots.bin.
        ok = engine._transfer([5, 6], plan.store_spec, True)
        self.assertTrue(ok)
        step_res = engine.manager.on_step_end(
            StepEndContext(
                transfers=(
                    CompletedTransfer(
                        keys=tuple(plan.keys_to_store),
                        req_context=bad_ctx,
                        trigger=StoreTrigger.ON_COMPUTE,
                        success=True,
                    ),
                )
            )
        )
        self.assertFalse(any(not ev.removed for ev in step_res.events))
        engine.manager.on_request_finished(bad_ctx)

        for name in TALK:
            self.assertEqual(engine.manager.lookup(key(name), probe_ctx), LookupResult.MISS)
        engine.stop()

        restarted = self.boot()
        self.assertEqual(restarted.restore("retry-prefix", TALK[:4]), "miss")
        self.assertEqual(restarted.restore("retry-full", TALK), "miss")
        self.assertEqual(restarted.restore("check-keep-2", ["keep0", "keep1"]), "right")
        self.assertTrue(restarted.save("recomputed", TALK))
        self.assertEqual(restarted.restore("after-recompute", TALK), "right")

    def test_a_block_damaged_while_down_is_recomputed_and_forgotten(self) -> None:
        self.first_boot()
        flip(os.path.join(self.folder, "kv_ring_r2.bin"), 3 * SLAB + 77)
        engine = self.boot()
        self.assertEqual(engine.restore("b", TALK), "failed")
        self.assertEqual(engine.restore("c", TALK), "miss")
        engine.stop()
        engine = self.boot()
        self.assertEqual(engine.restore("d", TALK), "miss")
        self.assertTrue(engine.save("e", TALK))
        self.assertEqual(engine.restore("f", TALK), "right")

    def test_one_node_that_lost_its_file_costs_a_recompute(self) -> None:
        self.first_boot()
        os.unlink(os.path.join(self.folder, "kv_ring_r1.bin"))
        engine = self.boot()
        self.assertEqual(engine.restore("b", TALK), "failed")
        self.assertTrue(engine.save("c", TALK))
        self.assertEqual(engine.restore("d", TALK), "right")

    def test_a_list_older_than_the_ring_never_serves_the_wrong_block(self) -> None:
        # What a power cut can leave: the list as it was, the slots already reused.
        engine = Engine(self.folder, slots=8)
        engine.save("a", TALK)
        engine.stop()
        kept = Path(self.list).read_bytes()
        engine = Engine(self.folder, slots=8)
        for i in range(4):
            engine.save(f"o{i}", [f"other{i}-{j}" for j in range(6)])
        engine.stop()
        Path(self.list).write_bytes(kept)
        engine = self.boot(slots=8)
        self.assertEqual(engine.restore("b", TALK), "failed")
        self.assertEqual(engine.restore("c", TALK), "miss")

    def test_a_block_evicted_just_before_a_crash_is_not_listed(self) -> None:
        engine = Engine(self.folder, slots=6)
        engine.save("a", TALK)
        # Its slots go to blocks whose copies never finish.
        engine.manager.prepare_store([key(f"new{i}") for i in range(6)], _TestReqContext("b", 8192, 8192),
                                     trigger=StoreTrigger.ON_COMPUTE)
        engine.stop()
        engine = self.boot(slots=6)
        self.assertEqual(engine.manager.slot_table.num_occupied, 0)

    def test_new_blocks_are_numbered_above_the_old_ones_even_if_the_clock_went_back(self) -> None:
        self.first_boot()
        with mock.patch("spark_ds41.kv_offload.manager.time.time_ns", return_value=1):
            engine = self.boot()
        table = engine.manager.slot_table
        old = max(table.slot_gen[table.find_slot(key(name))] for name in TALK)
        engine.save("b", ["new"])
        self.assertGreater(table.slot_gen[table.find_slot(key("new"))], old)

    def test_the_holes_in_the_ring_are_filled_first(self) -> None:
        engine = Engine(self.folder, slots=10)
        engine.save("a", TALK)
        table = engine.manager.slot_table
        holes = sorted(table.find_slot(key(name)) for name in (TALK[1], TALK[4]))
        for slot in holes:
            table.unlink_slot(slot, return_to_free=True)
        engine.manager._saved.clear(holes)
        engine.stop()
        table = self.boot(slots=10).manager.slot_table
        self.assertEqual(table.num_occupied, 4)
        self.assertEqual([table.pop_free_slot() for _ in range(7)], [*holes, 6, 7, 8, 9, -1])

    def test_a_damaged_list_loses_only_what_was_damaged(self) -> None:
        self.first_boot()
        flip(self.list, saved_slots.HEADER_BYTES + 5 * saved_slots.RECORD_BYTES + 20)
        engine = self.boot()
        self.assertEqual(engine.restore("b", TALK[:5]), "right")
        self.assertEqual(engine.restore("c", TALK), "miss")

    def test_a_damaged_or_short_header_starts_empty(self) -> None:
        for damage in (lambda: flip(self.list, 12), lambda: os.truncate(self.list, 20),
                       lambda: os.truncate(self.list, 0),
                       lambda: Path(self.list).write_bytes(random.Random(1).randbytes(9000))):
            self.first_boot()
            damage()
            engine = Engine(self.folder)
            self.assertEqual(engine.restore("b", TALK), "miss")
            self.assertTrue(engine.save("c", TALK))
            engine.stop()

    def test_the_engine_starts_when_the_list_cannot_be_opened(self) -> None:
        os.makedirs(self.list)
        with self.assertLogs(saved_slots.logger, "WARNING") as logs:
            engine = self.boot()
        self.assertIn("will not survive a restart", logs.output[0])
        self.assertTrue(engine.save("a", TALK))
        self.assertEqual(engine.restore("b", TALK), "right")

    def test_a_full_disk_drops_the_list_and_serving_goes_on(self) -> None:
        engine = Engine(self.folder)
        real = os.pwrite

        def full(fd, data, offset):
            if fd == engine.manager._saved._fd:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(fd, data, offset)

        with mock.patch.object(os, "pwrite", full), \
                self.assertLogs(saved_slots.logger, "WARNING") as logs:
            self.assertTrue(engine.save("a", TALK))
            engine.manager._saved._queue.put([])
            engine.manager._saved.close()
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(engine.restore("b", TALK), "right")
        engine.stop()
        self.assertFalse(os.path.exists(self.list))
        self.assertEqual(self.boot().restore("c", TALK), "miss")

    def test_the_rebuilt_table_evicts_like_the_old_one(self) -> None:
        rng = random.Random(7)
        engine = Engine(self.folder, slots=64)
        for step in range(60):
            talk = rng.randrange(8)
            engine.save(f"s{step}", [f"t{talk}-{i}" for i in range(rng.randrange(1, 14))])
        old = engine.manager.slot_table
        # Order is kept by age of each block; touches since are not in the file.
        order = sorted((s for s in range(64) if old.is_occupied(s)), key=lambda s: old.slot_gen[s])
        parents = {s: old._valid_parent(s) for s in order}
        children = {s: old.child_count[s] for s in order}
        keys = {s: old.slot_keys[s] for s in order}
        engine.stop()
        new = self.boot(slots=64).manager.slot_table
        self.assertEqual({s: new.slot_keys[s] for s in range(64) if new.is_occupied(s)}, keys)
        self.assertEqual({s: new._valid_parent(s) for s in order}, parents)
        self.assertEqual({s: new.child_count[s] for s in order}, children)
        self.assertEqual(new.ordered_occupied_keys(), [keys[s] for s in order])
        self.assertEqual((new.num_ready, new.num_pinned_slots), (len(order), 0))
        handed_out = [new.acquire_one_slot(eviction_policy="leaf_first")[0] for _ in range(64)]
        self.assertEqual(sorted(handed_out), list(range(64)))
        self.assertIsNone(new.acquire_one_slot(eviction_policy="leaf_first")[0])

    def test_random_traffic_faults_and_restarts_never_give_a_wrong_block(self) -> None:
        for seed in range(5):
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as self.folder:
                self.list = os.path.join(self.folder, saved_slots.FILE_NAME)
                self.random_traffic(random.Random(seed))

    def random_traffic(self, rng: random.Random) -> None:
        engine, seen = Engine(self.folder, slots=48), {}
        for step in range(500):
            talk = [f"c{rng.randrange(12)}-{i}" for i in range(rng.randrange(1, 8))]
            talk = [name.replace(name.split("-")[0], talk[0].split("-")[0]) for name in talk]
            roll = rng.random()
            if roll < 0.05:
                flip(engine.ring(rng.randrange(RANKS)), rng.randrange(48 * SLAB))
            if roll < 0.45:
                engine.save(f"s{step}", talk)
            else:
                outcome = engine.restore(f"r{step}", talk)
                seen[outcome] = seen.get(outcome, 0) + 1
            if step % 50 == 49:
                engine.stop()
                if rng.random() < 0.3:
                    flip(self.list, rng.randrange(os.path.getsize(self.list)))
                engine = Engine(self.folder, slots=48)
        engine.stop()
        self.assertNotIn("WRONG", seen)
        self.assertGreater(seen["right"], 50)
        self.assertEqual(engine.manager.num_pinned, 0)

    def test_a_killed_engine_leaves_only_good_blocks(self) -> None:
        script = (
            "import sys; sys.path.insert(0, sys.argv[1])\n"
            "from tests.test_kv_saved_slots import Engine, no_neighbours\n"
            "no_neighbours.start()\n"
            "engine = Engine(sys.argv[2], slots=48)\n"
            "print('up', flush=True)\n"
            "for i in range(10**9):\n"
            "    engine.save(f'k{i}', [f'k{i % 40}-{j}' for j in range(6)])\n"
            "    print(i, flush=True)\n")
        kept = 0
        for wait_for in (9, 23, 61):
            process = subprocess.Popen([sys.executable, "-B", "-c", script, str(ROOT), self.folder],
                                       stdout=subprocess.PIPE, text=True)
            with process:
                for line in process.stdout:
                    if line.strip() == str(wait_for):
                        process.send_signal(signal.SIGKILL)
                        break
            engine = Engine(self.folder, slots=48)
            outcomes = [engine.restore(f"r{i}", [f"k{i}-{j}" for j in range(6)]) for i in range(40)]
            engine.stop()
            self.assertNotIn("WRONG", outcomes)
            kept += outcomes.count("right")
        self.assertGreaterEqual(kept, 12)


class IdentityTest(unittest.TestCase):
    def test_a_replaced_file_changes_the_identity(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            adapter = Path(folder, "adapter")
            adapter.mkdir()
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"one")
            os.utime(weights, ns=(1, 1))
            first = identity_digest("p", [str(adapter)])
            self.assertEqual(identity_digest("p", [str(adapter)]), first)
            (adapter / "__pycache__").mkdir()
            (adapter / "__pycache__" / "x.pyc").write_bytes(b"x")
            self.assertEqual(identity_digest("p", [str(adapter)]), first)
            weights.write_bytes(b"two")
            os.utime(weights, ns=(2, 2))
            self.assertNotEqual(identity_digest("p", [str(adapter)]), first)
            self.assertNotEqual(identity_digest("q", [str(adapter)]), first)
            self.assertNotEqual(identity_digest("p", [str(adapter / "gone")]), first)

    def spec(self, engine_id: str, **extra) -> SparkNVMeOffloadingSpec:
        return SparkNVMeOffloadingSpec(types.SimpleNamespace(
            engine_id=engine_id, extra_config=extra,
            groups=[types.SimpleNamespace(tokens_per_block=256)],
            cache=types.SimpleNamespace(tokens_per_hash=256, blocks_per_chunk=1),
            parallel=types.SimpleNamespace(rank=0), worker_kv_bytes_per_block=227840,
            canonical_layout=False, enable_kv_cache_events=False))

    def test_the_stamp_is_the_profiles_and_a_boots_own_without_one(self) -> None:
        one, two = (self.spec(boot, nvme_profile_digest="d") for boot in ("boot1", "boot2"))
        self.assertEqual(one.boot_epoch, two.boot_epoch)
        self.assertNotEqual(one.boot_epoch, self.spec("boot1", nvme_profile_digest="e").boot_epoch)
        self.assertIsNotNone(one.get_saved_slots())
        by_hand = self.spec("boot1")
        self.assertNotEqual(by_hand.boot_epoch, self.spec("boot2").boot_epoch)
        self.assertIsNone(by_hand.get_saved_slots())
        with self.assertRaises(ValueError):
            self.spec("boot1", nvme_profile_digest="d", nvme_verify_crc=False)


def transfer_settings(cluster: dict, rank: int = 0) -> dict:
    args = spark.expected_command(cluster, {"rank": rank, "head": rank == 0})
    return json.loads(args[args.index("--kv-transfer-config") + 1])["kv_connector_extra_config"]


class ProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recipe = json.loads((ROOT / "config/cluster.json").read_text())

    def digest(self, changes: dict | None = None, shape: str = "tp4-ring") -> str:
        cluster = recipe.resolve(self.recipe, shape)
        if changes is not None:
            cluster = recipe.overlay({"extends": {}, "set": changes}, cluster)
        return transfer_settings(cluster)["nvme_profile_digest"]

    def test_the_digest_follows_what_the_engine_is_started_with(self) -> None:
        base = self.digest()
        self.assertEqual(self.digest(), base)
        self.assertEqual(self.digest({}), base)
        # What only tunes the disk traffic leaves the blocks readable.
        self.assertEqual(self.digest({"kv_offload": {"read_qd": 8}}), base)
        changed = [
            self.digest({"environment": {"VLLM_SERVER_DEV_MODE": "1"}}),
            self.digest({"container": {"image": "spark-ds41f:other"}}),
            self.digest({"container": {"expected_labels": {"local.spark-ds41f.vllm.tree": "0" * 40}}}),
            self.digest({"glp": {"alpha": 0.5}}),
            self.digest({"glp": None}),
            self.digest(shape="tp4-switched"),
        ]
        self.assertEqual(len({base, *changed}), 1 + len(changed))

    def test_the_digest_covers_the_sites_own_settings(self) -> None:
        cluster = recipe.resolve(self.recipe, "tp4-ring")
        sited = recipe.with_site_settings(cluster, {"ced": {"replay_window": 512}})
        self.assertNotEqual(transfer_settings(sited)["nvme_profile_digest"], self.digest())

    def test_every_shape_with_the_offload_names_its_inputs(self) -> None:
        digests = {}
        for shape in self.recipe["shapes"]:
            cluster = recipe.resolve(self.recipe, shape)
            if "--kv-transfer-config" not in cluster["serve_args"]:
                self.assertEqual(recipe.with_kv_identity(cluster), cluster["serve_args"])
                continue
            self.assertEqual(transfer_settings(cluster, rank=1), transfer_settings(cluster))
            settings = transfer_settings(cluster)
            digests[shape] = settings["nvme_profile_digest"]
            paths = settings["nvme_identity_paths"]
            self.assertIn(recipe.GLP_TARGET, paths)
            self.assertIn(cluster["environment"][recipe.LORA_DIR], paths)
            self.assertIn(cluster["serve_args"][0], paths)
            # Never a whole Hugging Face hub, nor what the engine writes.
            self.assertFalse({"/hub", "/lora", "/cache", "/models", "/blobs"} & set(paths), shape)
        self.assertGreaterEqual(len(digests), 10)
        self.assertEqual(len(set(digests.values())), len(digests))

    def test_nothing_is_kept_when_a_failed_load_fails_the_request(self) -> None:
        cluster = recipe.resolve(self.recipe, "tp4-ring")
        cluster = recipe.overlay({"extends": {}, "set": {"kv_offload": {"failure_policy": "fail"}}}, cluster)
        self.assertNotIn("nvme_profile_digest", transfer_settings(cluster))

    def test_a_mounted_source_file_is_an_input(self) -> None:
        target = "/opt/vllm/vllm/v1/core/sched/scheduler.py"
        cluster = recipe.resolve(self.recipe, "tp4-ring")
        mounts = [*cluster["container"]["mounts"], ["{checkout}/experiments/x/scheduler.py", target, "ro"]]
        cluster["container"]["mounts"] = mounts
        self.assertIn(target, transfer_settings(cluster)["nvme_identity_paths"])


class EmptyStartTest(unittest.TestCase):
    NODES = {"ssh_user": "user", "nodes": [{"name": "n1", "rank": 0, "head": True}, {"name": "n2", "rank": 1}]}

    def setUp(self) -> None:
        self.cluster = recipe.resolve(json.loads((ROOT / "config/cluster.json").read_text()), "tp4-ring")
        self.cluster["host"]["home"] = "/home/user"

    def forget(self, returncode: int = 0) -> mock.Mock:
        ran = mock.Mock(return_value=types.SimpleNamespace(returncode=returncode, stderr="no", stdout=""))
        with mock.patch.object(spark, "run_ssh", ran), contextlib.redirect_stdout(io.StringIO()):
            spark.forget_saved_kv(self.cluster, self.NODES)
        return ran

    def test_it_removes_the_heads_list_and_nothing_else(self) -> None:
        ran = self.forget()
        ran.assert_called_once()
        self.assertEqual(ran.call_args.args[1]["name"], "n1")
        path = ran.call_args.args[-1]
        ring_dir = transfer_settings(self.cluster)["nvme_ring_dir"]
        self.assertEqual(path, spark.cache_host_directory(self.cluster, f"{ring_dir}/{saved_slots.FILE_NAME}"))

    def test_a_list_that_stays_stops_the_start(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "n1: could not remove"):
            self.forget(returncode=1)

    def test_a_profile_without_the_offload_has_nothing_to_forget(self) -> None:
        self.cluster["kv_offload"] = False
        self.forget().assert_not_called()

    def test_a_lab_arm_starts_empty_unless_it_asks(self) -> None:
        kept = {"config": "a.json", "label": "after", "keep_kv_cache": True}
        self.assertTrue(lab.boot_step("run", kept, "a.json")["keep_kv_cache"])
        self.assertIn("saved conversations kept", lab.describe_step(lab.boot_step("run", kept, "a.json")))
        self.assertNotIn("keep_kv_cache", lab.boot_step("run", {"config": "a.json", "label": "b"}, "a.json"))


if __name__ == "__main__":
    unittest.main()
