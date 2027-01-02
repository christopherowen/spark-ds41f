# SPDX-License-Identifier: Apache-2.0
"""Conversations that continue from an end the drive kept, on the real KV cache manager.

``WithDrive`` gives the engines of ``test_saved_ends`` and ``test_shared_window`` a
drive that is as late as it may be: it reads a save's blocks only when the engine makes
it, and otherwise some steps after it was asked. A block that was handed out without
waiting for its save, or a conversation continued from the wrong blocks, shows up as a
row with another history.
"""

import random
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from spark_ds41.kv_offload.end_transfers import END_JOBS, end_key, is_end_key
from spark_ds41.kv_offload.ends import EndsOnDrive, WorkerMetadata
from spark_ds41.kv_offload.manager import SparkNVMeOffloadingManager
from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker
from spark_ds41.model.saved_ends import WORTH_A_READ
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CanonicalKVCacheRef,
    CanonicalKVCacheTensor,
    LookupResult,
    make_offload_key,
)
from vllm.v1.request import RequestStatus

from . import test_shared_window as shared_window
from .test_prefill_layer_segments import SEQS, _FakeSegConfig, _make_req, _make_scheduler
from .test_saved_ends import BLOCK, NS, Engine, words
from .test_shared_window import SerialEngine

MIN_PROMPT = 1024


class Drive:
    """What ``SparkNVMeKVConnector.keep_ends`` gives the table, without the drive."""

    min_prompt_tokens = MIN_PROMPT

    def __init__(self, seed=0, late=3):
        self.random = random.Random(seed)
        self.late = late
        self.slabs: dict = {}
        self.jobs: dict = {}
        self.asked: list = []
        self.count = self.loads = self.flushed = 0
        self.broken = self.full = False

    def keep_ends(self, waiting):
        self.waiting = waiting
        return self

    def holds(self, keys):
        return all(key in self.slabs for key in keys)

    def store(self, request_id, keys, block_ids, done):
        assert len(set(keys)) == len(keys) == len(block_ids)
        if self.full:
            return None
        self.count += 1
        new = [(k, b) for k, b in zip(keys, block_ids) if k not in self.slabs]
        self.asked.append(["store", self.count, new, done, None])
        return self.count

    def load(self, request_id, keys, block_ids, done):
        assert self.holds(keys)
        assert len(set(block_ids)) == len(block_ids) == len(keys)
        self.count += 1
        self.loads += 1
        self.asked.append(["load", self.count, list(zip(keys, block_ids)), done, None])

    def flush(self, job):
        self.flushed += 1
        self.asked.append(["flush", job, None, None, None])

    def take(self):
        out, self.asked = self.asked, []
        return out

    def begin(self, transfers, pages):
        """The start of a step, before it writes any block."""
        for entry in transfers:
            if entry[0] != "flush":
                entry[4] = self.random.randint(0, self.late)
                self.jobs[entry[1]] = entry
        for kind, job, *_ in transfers:
            if kind == "flush" and job in self.jobs:
                self.jobs[job][4] = 0
        for kind in ("store", "load"):
            for job, entry in self.jobs.items():
                if entry[0] != kind or entry[4] != 0 or self.broken:
                    continue
                for key, block in entry[2]:
                    if kind == "store":
                        self.slabs[key] = dict(pages.get(block, {}))
                    else:
                        pages[block] = dict(self.slabs[key])

    def answer(self):
        """The step's end: what finished, and the others come nearer."""
        for job in [job for job, entry in self.jobs.items() if entry[4] <= 0]:
            self.jobs.pop(job)[3](not self.broken)
        for entry in self.jobs.values():
            entry[4] -= 1


class WithDrive:
    def __init__(self, *args, seed=0, **kwargs):
        super().__init__(*args, seed=seed, **kwargs)
        self.drive = Drive(seed)
        self.transfers = deque()
        self.ends.use_drive(self.drive)

    def admit(self, request, copies):
        self.manager.get_computed_blocks(request)
        if self.drive.waiting(request.request_id):
            return None
        return super().admit(request, copies)

    def schedule(self, waiting):
        self.ends.begin_step(() if self.running else waiting)
        if not super().schedule(waiting):
            if not (self.drive.asked or self.drive.jobs):
                return False
            # A step that runs nothing still talks to the drive.
            self.step += 1
            self.queue.append(([], [], NS()))
        self.transfers.append(self.drive.take())
        return True

    def execute(self):
        self.drive.begin(self.transfers.popleft(), self.pages)
        super().execute()
        self.drive.answer()

    def run_on(self, *requests):
        """Without waiting for the drive at the end."""
        return super().run(*requests)

    def run(self, *requests):
        out = self.run_on(*requests)
        while self.drive.asked or self.drive.jobs:
            self.schedule(deque())
            self.execute()
        assert not self.ends._read_by and not self.ends._waiting and not self.ends._reading
        watched = set(self.ends._by_block)
        assert watched == set(self.pool._reuse_watchers)
        assert self.pool.get_num_free_blocks() == self.pool.num_gpu_blocks - 1
        self.save_long_prompts()
        return out

    def save_long_prompts(self):
        """The connector's part: whole dense blocks of prompts that are not short."""
        done = [name for name, state in self.live.items() if state.request.is_finished()]
        for request in [self.live.pop(name).request for name in done]:
            if request.num_prompt_tokens < MIN_PROMPT:
                continue
            for gid, _, block_hash, key in self.ends._dense_keys(
                request, len(request.block_hashes) * self.pool.hash_block_size
            ):
                cached = self.pool.get_cached_block(block_hash, [gid])
                if cached and key not in self.drive.slabs:
                    self.drive.slabs[key] = dict(self.pages[cached[0].block_id])

    def forget_memory(self):
        """Every block is used for something else."""
        blocks = self.pool.get_new_blocks(self.pool.get_num_free_blocks())
        self.transfers.append(self.drive.take())
        self.queue.append(([], [], NS()))
        self.step += 1
        self.execute()
        for block in blocks:
            self.pages[block.block_id] = {}
        self.pool.free_blocks(blocks)


class DriveEngine(WithDrive, Engine):
    pass


class SharedDriveEngine(WithDrive, SerialEngine):
    pass


@pytest.mark.parametrize("make", [DriveEngine, SharedDriveEngine])
@pytest.mark.parametrize("length", [20, 300, 900, 1500, 2100])
def test_the_next_turn_continues_from_the_drive_as_from_memory(make, length):
    starts = []
    for forget in (False, True):
        engine = make(num_blocks=900)
        prompt, answer = words(length), words(40, 2)
        engine.run(engine.request(prompt, answer))
        if forget:
            engine.forget_memory()
        turn = prompt + answer + words(30, 3)
        starts += engine.run(engine.request(turn, words(12, 4)))
        away = forget and starts[0] >= WORTH_A_READ
        assert engine.drive.loads == int(away)
    assert starts[0] >= length - 2
    assert starts[0] == starts[1]


@pytest.mark.parametrize("make", [DriveEngine, SharedDriveEngine])
def test_an_end_goes_and_comes_more_than_once(make):
    engine = make(num_blocks=900)
    prompt, answer = words(700), words(40, 2)
    engine.run(engine.request(prompt, answer))
    saved = engine.drive.count
    for turn in range(3):
        engine.forget_memory()
        [start] = engine.run(
            engine.request(prompt + answer + words(9, 10 + turn), words(5, turn))
        )
        assert start >= 736
    assert engine.drive.loads == 3 and saved == 1


def test_two_that_wait_for_the_same_end():
    engine = DriveEngine(num_blocks=900)
    prompt, answer = words(700), words(40, 2)
    engine.run(engine.request(prompt, answer))
    engine.forget_memory()
    turns = [prompt + answer + words(9, 10 + i) for i in range(2)]
    starts = engine.run(*[engine.request(turn, words(5, 1)) for turn in turns])
    assert min(starts) >= 736


def test_prompts_that_wait_for_one_end_read_it_once_and_start_together():
    engine = DriveEngine(num_blocks=900)
    prompt, answer = words(700), words(40, 2)
    engine.run(engine.request(prompt, answer))
    engine.forget_memory()
    requests = [
        engine.request(prompt + answer + words(9, 10 + i), words(5, 1)) for i in range(8)
    ]
    names = [request.request_id for request in requests]
    for request in requests:
        engine.manager.get_computed_blocks(request)
    assert all(map(engine.drive.waiting, names)) and engine.drive.loads == 1
    while engine.drive.asked or engine.drive.jobs:
        assert all(map(engine.drive.waiting, names))
        engine.schedule(deque())
        engine.execute()
    assert not any(map(engine.drive.waiting, names))
    assert min(engine.run(*requests)) >= 736 and engine.drive.loads == 1


@pytest.fixture
def a_group_with_ends_on_the_drive(monkeypatch):
    """Four conversations that memory has forgotten go on beside one that is new, which
    stands first. ``began`` gets the step in which each of them starts."""
    monkeypatch.setattr("spark_ds41.model.saved_ends.TOGETHER_S", 60.0)
    engine, began = DriveEngine(num_blocks=900, seed=3), {}
    chats = [words(700, 20 + i) for i in range(4)]
    engine.run(*[engine.request(chat, words(40, 2)) for chat in chats])
    engine.forget_memory()
    admit = engine.admit

    def watched(request, copies):
        planned = admit(request, copies)
        if planned is not None:
            began[request.request_id] = engine.step
        return planned

    engine.admit = watched
    turns = [chat + words(40, 2) + words(9, 30 + i) for i, chat in enumerate(chats)]
    requests = [engine.request(turn, words(5, 1)) for turn in [words(300, 40), *turns]]
    return engine, requests, began


def test_a_group_waits_whole_while_ends_of_some_are_read(a_group_with_ends_on_the_drive):
    engine, requests, began = a_group_with_ends_on_the_drive
    starts = engine.run(*requests)
    assert starts[0] == 0 and min(starts[1:]) >= 736
    assert engine.drive.loads == 4
    assert len(began) == 5 and len(set(began.values())) == 1


def test_a_group_does_not_wait_long_for_a_slow_drive(
    a_group_with_ends_on_the_drive, monkeypatch
):
    monkeypatch.setattr("spark_ds41.model.saved_ends.TOGETHER_S", 0.0)
    engine, requests, began = a_group_with_ends_on_the_drive
    engine.drive.late = 30
    engine.drive.random = SimpleNamespace(randint=lambda low, high: high)
    engine.run(*requests)
    new, *others = [began[request.request_id] for request in requests]
    assert new < min(others)


def test_a_prompt_that_joins_running_requests_holds_up_no_other():
    engine = DriveEngine(num_blocks=900)
    prompt, answer = words(700), words(40, 2)
    engine.run(engine.request(prompt, answer))
    engine.forget_memory()
    turns = [engine.request(prompt + answer + words(9, i), words(5, 1)) for i in (3, 4)]
    engine.ends.begin_step(())
    engine.manager.get_computed_blocks(turns[0])
    assert engine.drive.waiting(turns[0].request_id)
    assert not engine.drive.waiting(turns[1].request_id)
    engine.run(*turns)


def test_the_planner_names_waiting_prompts_only_while_nothing_runs(monkeypatch, tmp_path):
    utils, scheduler = _make_scheduler(
        monkeypatch, tmp_path, seg_cfg=_FakeSegConfig(min_tokens=512, max_tokens=4096),
        async_scheduling=True, ced_model=True, budget=8192 + SEQS, max_model_len=65536,
        num_blocks=8192,
    )
    named = []
    scheduler._saved_ends = SimpleNamespace(
        begin_step=lambda prompts: named.append([r.request_id for r in prompts]),
        after_schedule=lambda output, requests: None,
    )
    for i, name in enumerate(("a", "b")):
        scheduler.add_request(_make_req(utils, name, 600, token_offset=1000 * i))
    assert scheduler.schedule().num_scheduled_tokens and scheduler.running
    scheduler.add_request(_make_req(utils, "c", 600, token_offset=5000))
    scheduler.schedule()
    assert named == [["a", "b"], []]


def test_an_opening_that_every_prompt_shares_stays_in_memory():
    """2027-01-02, one Spark: after nine groups of eight the opening of every chat had to
    be read from the drive, and the step began without the requests that waited for it."""
    engine = DriveEngine(num_blocks=140)
    opening = words(28)
    engine.run(engine.request(opening + words(5, 2), words(4, 3)))
    for i in range(40):  # together they take every block several times
        [start] = engine.run(engine.request(opening + words(1100, 10 + i), words(4, 4)))
        assert start == len(opening), i
    assert engine.drive.loads == 0


def test_a_block_is_not_handed_out_before_its_save_has_read_it():
    engine = DriveEngine(num_blocks=140)
    engine.drive.late = 60
    engine.drive.random = SimpleNamespace(randint=lambda low, high: high)
    prompt, answer = words(600), words(40, 2)
    first = engine.request(prompt, answer)
    # The others take every block, also the first one's, whose save has not begun.
    others = [engine.request(words(2600, 5 + i), words(4, 6)) for i in range(8)]
    engine.run_on(first)
    assert engine.ends._read_by
    engine.run(*others)
    assert engine.drive.flushed
    [start] = engine.run(engine.request(prompt + answer + words(9, 7), words(5, 8)))
    assert start >= 636


def test_a_save_under_way_is_made_when_its_blocks_go():
    engine = DriveEngine(num_blocks=900)
    engine.drive.late = 50
    prompt, answer = words(600), words(40, 2)
    engine.running, request = [], engine.request(prompt, answer)
    waiting = deque([request])
    while not request.is_finished():
        engine.schedule(waiting)
        if len(engine.queue) > 1:
            engine.execute()
    while engine.queue:
        engine.execute()
    while engine.deferred:
        engine.pool.free_blocks(engine.deferred.pop(0)[1])
    assert engine.ends._read_by or engine.drive.asked
    engine.forget_memory()
    assert engine.drive.flushed and not engine.ends._read_by
    [start] = engine.run(engine.request(prompt + answer + words(9, 7), words(5, 8)))
    assert start >= 636


@pytest.mark.parametrize("fault", ["broken", "full"])
def test_without_the_drive_a_prompt_is_computed(fault):
    engine = DriveEngine(num_blocks=900)
    setattr(engine.drive, fault, True)
    prompt, answer = words(700), words(40, 2)
    engine.run(engine.request(prompt, answer))
    assert all(saved.keys is None for saved in engine.ends._ends.values())
    engine.forget_memory()
    assert not engine.ends._ends
    [start] = engine.run(engine.request(prompt + answer + words(9, 3), words(5, 4)))
    assert start == 0


def test_a_failed_read_forgets_the_end():
    engine = DriveEngine(num_blocks=900)
    prompt, answer = words(700), words(40, 2)
    engine.run(engine.request(prompt, answer))
    engine.forget_memory()
    engine.drive.broken = True
    [start] = engine.run(engine.request(prompt + answer + words(9, 3), words(5, 4)))
    assert start == 0 and engine.drive.loads == 1


def test_a_request_that_leaves_while_its_end_is_read():
    engine = DriveEngine(num_blocks=900)
    prompt, answer = words(700), words(40, 2)
    engine.run(engine.request(prompt, answer))
    engine.forget_memory()
    request = engine.request(prompt + answer + words(9, 3), words(5, 4))
    engine.manager.get_computed_blocks(request)
    assert engine.drive.waiting(request.request_id)
    request.status = RequestStatus.FINISHED_ABORTED
    engine.manager.free(request)
    engine.live.pop(request.request_id)
    [start] = engine.run(engine.request(prompt + answer + words(9, 5), words(5, 6)))
    assert start >= 736


def test_no_read_for_what_memory_almost_has():
    """The whole blocks are there, and the end would spare a few rows only."""
    engine = DriveEngine(num_blocks=900)
    prompt, answer = words(BLOCK * 4 + 3), words(6, 2)
    engine.run(engine.request(prompt, answer))
    for saved in list(engine.ends._ends.values()):
        engine.ends._on_reuse(next(iter(saved.tails.values()))[1][0])
    engine.run(engine.request(prompt + answer + words(9, 3), words(5, 4)))
    assert engine.drive.loads == 0


@pytest.mark.parametrize("make", [DriveEngine, SharedDriveEngine])
def test_random_conversations_read_only_their_own_history(make):
    loads = flushed = better = 0
    for seed in range(14):
        source = random.Random(seed)
        serial = make is SharedDriveEngine
        engine = make(num_blocks=source.choice((420, 700) if serial else (70, 110, 200)), seed=seed)
        engine.drive.late = source.choice((0, 2, 12))
        known = [words(source.randrange(3, 1300), seed * 100 + i) for i in range(3)]
        for turn in range(16):
            batch = []
            for _ in range(source.randrange(1, 4)):
                prompt = list(source.choice(known))
                prompt = prompt[: max(3, len(prompt) - source.choice((0, 0, 1, 2, 7)))]
                prompt += words(source.choice((1, 30, 127, 129, 500)), source.randrange(10**6))
                prompt = prompt[-2200:] if source.random() < 0.2 else prompt[:2200]
                answer = words(source.randrange(1, 90), source.randrange(10**6))
                known.append(prompt + answer)
                batch.append(engine.request(prompt, answer))
            run = engine.run if source.random() < 0.5 else engine.run_on
            better += sum(start % BLOCK != 0 for start in run(*batch))
            if source.random() < 0.3:
                engine.forget_memory()
        engine.run()
        loads += engine.drive.loads
        flushed += engine.drive.flushed
        assert all(b.ref_cnt == 0 for b in engine.pool.blocks if not b.is_null)
    assert loads > 15 and flushed > 3 and better > 40, (loads, flushed, better)


# The rows of a prompt chunk and the prefix cache's retention interval on each number of
# Sparks.
SHAPES = {
    "one": (32816, 1024),
    "two": (16448, 1024),
    "three": (15456, 512),
    "four": (18816, 8192),
}


@pytest.mark.parametrize("chunk, interval", SHAPES.values(), ids=SHAPES)
def test_a_full_context_fits_and_every_conversation_goes_on(monkeypatch, chunk, interval):
    """In a pool with no block more than one request at the full context needs."""
    kinds = ("dense", *["encoder"] * 7, *["decoder"] * 8, "ring")
    monkeypatch.setattr(shared_window, "KINDS", kinds)
    monkeypatch.setattr(shared_window, "ENCODERS", list(range(1, 8)))
    needed = shared_window.blocks_for_one_request(1 << 20, chunk, interval=interval)
    engine = SharedDriveEngine(
        num_blocks=needed + 1, chunk=chunk, interval=interval, contents=False
    )
    answer = words(60, 2)
    talks = [words(length, length) for length in (90, 3000, 6000, 40000)]
    for talk in talks:
        engine.run(engine.request(talk, answer))
    full = words(1_047_000, 3)
    assert engine.run(engine.request(full, answer)) == [0]
    assert engine.peak <= needed < 5040
    [start] = engine.run(engine.request(full + answer + words(30, 4), words(8, 5)))
    assert start >= len(full + answer) - 4
    assert engine.drive.loads == 0
    for talk in talks:
        [start] = engine.run(engine.request(talk + answer + words(30, 6), words(8, 7)))
        assert start >= len(talk + answer) - 4
    assert engine.drive.loads == len(talks)


# -- the drive itself --------------------------------------------------------------

BLOCKS, PAYLOAD = 24, 8192


class Connector:
    """The connector's parts around ``EndsOnDrive``: the first worker owns ``memory``."""

    def __init__(self, path, slots=16, workers=1):
        self.memories = [
            (torch.arange(BLOCKS, dtype=torch.uint8) + 1 + 50 * n)[:, None].repeat(1, PAYLOAD)
            for n in range(workers)
        ]
        self.memory = self.memories[0]
        self.manager = SparkNVMeOffloadingManager(
            num_slots=slots, slab_bytes=PAYLOAD + 4096, boot_epoch=7,
            min_offload_tokens=MIN_PROMPT, ring_dir=str(path),
        )
        self.workers = [
            SparkNVMeOffloadingWorker(
                CanonicalKVCaches(
                    tensors=[CanonicalKVCacheTensor(memory, PAYLOAD)],
                    group_data_refs=[[CanonicalKVCacheRef(0, PAYLOAD)]],
                ),
                str(path / f"ring{n}.bin"), slots, 7, use_native=False,
                expert_io_busy_fn=lambda: False,
            )
            for n, memory in enumerate(self.memories)
        ]
        self.worker = self.workers[0]
        self.results = []
        self.ends = EndsOnDrive(SimpleNamespace(
            manager=self.manager, _step_region=None,
            config=SimpleNamespace(num_workers=workers),
            _manager_results=SimpleNamespace(add=self.results.append),
            _current_batch_write_candidate_block_ids=set(),
        ))

    def step(self):
        ends = self.ends.take()
        if ends:
            for worker in self.workers:
                worker.begin_end_transfers(ends)
        while self.ends._jobs:
            self.answer(self.workers)

    def answer(self, workers):
        """One step's answers of ``workers``, as the executor adds them up."""
        answers = WorkerMetadata.of(None, {})
        for worker in workers:
            assert not worker.get_finished(), "an end's job reached the connector"
            done = worker.take_end_results()
            answers = answers.aggregate(
                WorkerMetadata.of(None, {job: (1, ok) for job, ok in done.items()})
            )
        self.ends.answers(answers.ends)
        return answers.ends

    def shutdown(self):
        for worker in self.workers:
            worker.shutdown()


@pytest.fixture
def connector(tmp_path):
    made = Connector(tmp_path)
    yield made
    made.shutdown()


def test_blocks_come_back_as_they_were(connector):
    keys = [end_key(1, group, index) for group in (0, 3, 9) for index in (4, 5)]
    seen = []
    job = connector.ends.store("a", keys, [2, 3, 5, 7, 11, 13], seen.append)
    assert job >= END_JOBS and not connector.ends.holds(keys)
    connector.step()
    assert seen == [True] and connector.ends.holds(keys) and not connector.ends.pending
    connector.ends.load("b", keys, [14, 15, 16, 17, 18, 19], seen.append)
    connector.step()
    assert seen == [True, True]
    assert connector.memory[14:20, 0].tolist() == [3, 4, 6, 8, 12, 14]
    assert (connector.memory[14:20] == connector.memory[14:20, :1]).all()
    # Nothing stays pinned.
    assert all(connector.manager.slot_table.dec_pin(slot) <= 0 for slot in range(6))


def test_a_flushed_save_has_read_its_blocks(connector):
    keys = [end_key(1, 0, 0)]
    job = connector.ends.store("a", keys, [2], lambda ok: None)
    connector.ends.flush(job)
    ends = connector.ends.take()
    assert ends.flush == {job}
    connector.worker.begin_end_transfers(ends)
    connector.memory[2] = 99
    connector.step()
    connector.ends.load("b", keys, [3], lambda ok: None)
    connector.step()
    assert connector.memory[3, 0] == 3


def test_too_few_slots_save_nothing(tmp_path):
    connector = Connector(tmp_path, slots=3)
    keys = [end_key(1, 0, index) for index in range(5)]
    assert connector.ends.store("a", keys, range(1, 6), None) is None
    assert not connector.ends.pending
    assert not any(
        connector.manager.lookup(key, None) is LookupResult.HIT for key in keys
    )
    assert connector.ends.store("a", keys[:3], [1, 2, 3], lambda ok: None) is not None
    connector.step()
    connector.shutdown()


def test_four_sparks_save_and_load_their_own_blocks(tmp_path):
    connector = Connector(tmp_path, workers=4)
    keys, seen = [end_key(1, 0, index) for index in range(3)], []
    connector.ends.store("a", keys, [2, 5, 9], seen.append)
    transfers = connector.ends.take()
    for worker in connector.workers[:3]:
        worker.begin_end_transfers(transfers)
    answered = 0
    while answered < 3:
        answered += sum(count for count, _ in connector.answer(connector.workers[:3]).values())
    # The last one's part is not there yet, so nothing may be read.
    assert not seen and not connector.ends.holds(keys)
    connector.workers[3].begin_end_transfers(transfers)
    while not seen:
        connector.answer(connector.workers[3:])
    assert seen == [True] and connector.ends.holds(keys)
    connector.ends.load("b", keys, [20, 21, 22], seen.append)
    connector.step()
    assert seen == [True, True]
    for n, memory in enumerate(connector.memories):
        assert memory[20:23, 0].tolist() == [3 + 50 * n, 6 + 50 * n, 10 + 50 * n]
    connector.shutdown()


def test_a_reset_gives_up_what_is_under_way(connector):
    seen = []
    keys = [end_key(1, 0, 0)]
    job = connector.ends.store("a", keys, [2], seen.append)
    connector.worker.begin_end_transfers(connector.ends.take())
    connector.manager.reset_cache()
    connector.ends.reset()
    assert seen == [False] and connector.ends.take().flush == {job}
    connector.ends.answers({job: (1, True)})
    assert not connector.ends.holds(keys) and not connector.ends.pending


def test_only_ends_have_an_ends_key():
    assert is_end_key(end_key(3, 2, 1)) and len(end_key(3, 2, 1)) == 36
    assert len({end_key(s, g, i) for s in range(3) for g in range(3) for i in range(3)}) == 27
    assert not is_end_key(make_offload_key(b"x" * 32, 2)) and not is_end_key(None)


def test_the_workers_answers_add_up():
    first = WorkerMetadata.of(None, {1: (1, True), 2: (1, True)})
    second = WorkerMetadata.of(OffloadingWorkerMetadata(completed_jobs={5: 1}), {1: (1, False)})
    both = first.aggregate(second)
    assert both.ends == {1: (2, False), 2: (1, True)} and both.completed_jobs == {5: 1}
