# SPDX-License-Identifier: Apache-2.0
"""Window blocks that a chunk's layers share, on the real KV cache manager.

``SerialEngine`` runs a step the way the GPU does: group after group, and in each one
every row of the step is written before any is read. Every row of a page records the
history it was written from, so a block that is shared too widely, handed out too early
or taken for a cached one shows up as a row of another layer, request or position.
"""

import random
from collections import defaultdict, deque

import pytest
import torch

from spark_ds41.model.ced_cache import (
    CEDWindowManager,
    install_prefix_restore,
    tell_decoder_rows,
)
from spark_ds41.model.shared_window import (
    END_SLACK,
    SharedWindowManager,
    install_shared_windows,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import (
    candidates,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MLAAttentionSpec,
)
from vllm.v1.request import RequestStatus

from . import test_saved_ends as ends
from .test_saved_ends import BLOCK, DRAFTS, HASHER, NS, REPLAY, RING, words

WINDOW = 128
INTERVAL = 1024
CHUNK = 8192
KINDS = ("dense", "encoder", "encoder", "encoder", "decoder", "decoder", "ring")
ENCODERS = [g for g, kind in enumerate(KINDS) if kind == "encoder"]
WINDOWS = [g for g, kind in enumerate(KINDS) if kind in ("encoder", "decoder")]


def layer_configs(size=WINDOW, interval=INTERVAL):
    def page(block_size):
        return MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, max_tp_shards=1, head_size=8,
            dtype=torch.uint8,
        )

    def ring():
        return AttentionSpec(
            block_size=RING, num_kv_heads=1, max_tp_shards=1, head_size=8,
            head_size_v=0, dtype=torch.float32, dcp_sharded=False,
        )

    sharing = dict(sliding_window=WINDOW, resume_interval=interval)
    made = {
        "dense": lambda: FullAttentionManager.layer_config(page(BLOCK)),
        "encoder": lambda: SharedWindowManager.layer_config(
            page(size), layer_share=1 / len(ENCODERS), **sharing
        ),
        "decoder": lambda: CEDWindowManager.layer_config(
            page(size), bounded_replay=True, replay_tokens=REPLAY,
            extra_retained_tokens=1, **sharing,
        ),
        "ring": lambda: CircularBufferManager.layer_config(ring()),
    }
    return [made[kind]() for kind in KINDS]


def make_manager(num_blocks, size=WINDOW, interval=INTERVAL):
    groups = [
        KVCacheGroup.from_layers({f"layer{i}": layer})
        for i, layer in enumerate(layer_configs(size, interval))
    ]
    return KVCacheManager(
        KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups,
            prefix_cache_retention_interval=interval,
        ),
        max_model_len=1 << 20,
        scheduler_block_size=BLOCK,
        hash_block_size=min(size, WINDOW),
        max_in_flight_tokens=2 * CHUNK,
        enable_caching=True,
    )


class SerialEngine(ends.Engine):
    """``Engine`` with several groups of window layers, run one after the other."""

    def __init__(
        self, num_blocks=2000, seed=0, share=True, size=WINDOW, chunk=CHUNK,
        interval=INTERVAL, contents=True,
    ):
        self.manager = make_manager(num_blocks, size, interval)
        # Without contents only the blocks count: a full context has too many rows.
        self.contents = contents
        self.scheduler = scheduler = NS(
            kv_cache_manager=self.manager, connector=None,
            vllm_config=NS(
                max_in_flight_tokens=2 * chunk,
                scheduler_config=NS(max_num_batched_tokens=chunk),
                model_config=NS(max_model_len=1 << 20),
                speculative_config=NS(method="dspark"),
            ),
        )
        if share:
            install_shared_windows(scheduler)
        install_prefix_restore(scheduler)
        self.ends = scheduler._saved_ends
        self.size, self.chunk = size, chunk
        self.slots, self.skipped = {}, []
        self.pool = self.manager.block_pool
        self.random = random.Random(seed)
        # What each row of each block holds: the layer group and the history.
        self.pages: dict[int, dict[int, tuple]] = {} if contents else defaultdict(dict)
        self.queue, self.deferred = deque(), []
        self.step = self.done = self.count = self.peak = 0
        self.running, self.starts, self.live = [], {}, {}
        self.cached_from: dict[str, int | None] = {}
        self.usable = self.pool.get_num_free_blocks()

    def request(self, *args, **kwargs):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ends, "HASHER", get_request_block_hasher(self.size, sha256))
            return super().request(*args, **kwargs)

    def next_chunk(self, left):
        return min(left, self.chunk)

    def admit(self, request, copies):
        blocks, hit, _ = self.manager.get_computed_blocks(request)
        rows = self.next_chunk(request.num_tokens - hit)
        if self.manager.allocate_slots(
            request, rows, num_new_computed_tokens=hit, new_computed_blocks=blocks,
            num_lookahead_tokens=DRAFTS,
        ) is None:
            return None
        request.status = RequestStatus.RUNNING
        request.num_computed_tokens = hit
        self.starts[request.request_id] = hit
        self.running.append(request)
        return rows, 0

    def schedule(self, waiting):
        self.manager.new_step_starts()
        work, new = [], []
        for request in list(self.running):
            left = request.num_prompt_tokens - request.num_computed_tokens
            rows, drafts = (self.next_chunk(left), 0) if left > 0 else (1 + DRAFTS, DRAFTS)
            assert self.manager.allocate_slots(
                request, rows, num_lookahead_tokens=DRAFTS
            ) is not None, "a running request found no blocks"
            work.append((request, rows, drafts))
        while waiting:
            planned = self.admit(waiting[0], None)
            if planned is None:
                break
            new.append(NS(req_id=waiting[0].request_id))
            work.append((waiting.popleft(), *planned))
        copies, retained = self.manager.take_kv_cache_block_copies()
        self.peak = max(self.peak, self.usable - self.pool.get_num_free_blocks())
        if not work:
            return False
        self.step += 1
        if retained:
            self.deferred.append((self.step, retained))
        rows = []
        for request, count, drafts in work:
            blocks = self.manager.get_blocks(request.request_id).blocks
            # The workers only ever see the numbers.
            tables = [[block.block_id for block in group] for group in blocks]
            rows.append((request, count, drafts, tables))
            self.check_hashed(request, blocks)
            request.num_computed_tokens += count
            request.num_in_flight_tokens += count
        output = NS(
            num_scheduled_tokens={r.request_id: count for r, count, _ in work},
            scheduled_new_reqs=new,
        )
        tell_decoder_rows(self.scheduler, output)
        self.cached_from.update((n.req_id, n.decoder_rows_from) for n in new)
        self.ends.after_schedule(output, {w[0].request_id: w[0] for w in work})
        self.queue.append((copies, rows, output))
        return True

    def check_hashed(self, request, blocks):
        shared = {
            block.block_id
            for held in self.shared._held.values()
            for block in held.blocks
        } if self.shared else set()
        for group in blocks:
            for block in group:
                if not block.is_null:
                    assert block.block_id not in shared
        assert not any(
            self.pool.blocks[block_id].block_hash is not None for block_id in shared
        )

    @property
    def shared(self):
        return getattr(self.pool, "_shared_window_blocks", None)

    def execute(self):
        copies, rows, output = self.queue.popleft()
        for copy in copies:
            self.pages[copy.dst_block_id] = dict(self.pages.get(copy.src_block_id, {}))
        restored = getattr(output, "restored_prompt_row", None)
        plans = []
        for request, count, drafts, tables in rows:
            state = self.live[request.request_id]
            prompt = request.num_prompt_tokens
            if state.computed is None:
                state.computed = start = self.starts[request.request_id]
                self.begin(request, state, start)
            start, end = state.computed, state.computed + count
            if start < prompt:
                right = count
            else:
                known = max(len(state.stream) - start, 1)
                right = min(1 + self.random.randint(0, drafts), known)
            plans.append((request, count, drafts, tables, state, start, end, right))
        # The decoder runs only the rows from its floor on, or a chunk's last one.
        for gid, kind in enumerate(KINDS):
            if kind == "ring" or restored is not None or not self.contents:
                continue
            size = BLOCK if kind == "dense" else self.size
            for request, _, _, tables, state, start, end, right in plans:
                floor = state.floor if kind == "decoder" else 0
                for position in range(max(start, min(floor, end - 1)), end):
                    good = position < start + right and position < len(state.history)
                    block = tables[gid][position // size]
                    assert block, (gid, position)
                    # A decoder row also says from where on it saw its window.
                    seen = (max(position - WINDOW + 1, floor),) if kind == "decoder" else ()
                    self.pages.setdefault(block, {})[position % size] = (
                        (gid, state.history[position], *seen) if good else object()
                    )
            for request, _, _, tables, state, start, end, right in plans:
                self.read_group(gid, kind, size, tables, state, start, start + right)
        for row in getattr(output, "kept_prompt_rows", ()):
            self.slots[row.slot] = self.live[row.request_id].history[row.position]
        self.done += 1
        for request, count, drafts, tables, state, start, end, right in plans:
            state.computed += right
            request.num_in_flight_tokens -= count
            if request.is_finished():
                continue
            if drafts:
                request.num_computed_tokens -= count - right
            if state.computed >= request.num_prompt_tokens:
                self.append(request, state.computed)
        while self.deferred and self.deferred[0][0] <= self.done:
            self.pool.free_blocks(self.deferred.pop(0)[1])

    def read_group(self, gid, kind, size, tables, state, start, end):
        """Every row this step's rows of one layer read, right after they are written."""
        end = min(end, len(state.history))
        lowest = max(0, start - WINDOW + 1)
        if kind == "dense":
            lowest = 0 if end - start < 64 else start
        elif kind == "decoder":
            if end <= state.floor:
                return
            lowest = max(lowest, state.floor)
        for position in range(lowest, end):
            block = tables[gid][position // size]
            assert block, (state.request.request_id, gid, position)
            row = self.pages.get(block, {}).get(position % size)
            seen = (max(position - WINDOW + 1, state.began),) if kind == "decoder" else ()
            assert row == (gid, state.history[position], *seen), (
                f"{state.request.request_id} group {gid} row {position} of {start}"
            )

    def run(self, *requests):
        waiting = deque(requests)
        while waiting or self.running or self.queue:
            scheduled = self.schedule(waiting)
            if len(self.queue) > 1 or not scheduled:
                assert self.queue, "nothing can be scheduled"
                self.execute()
        while self.deferred:
            self.pool.free_blocks(self.deferred.pop(0)[1])
        assert self.shared is None or self.shared.num_held == 0
        assert self.pool.get_num_free_blocks() == self.usable
        return [self.starts[r.request_id] for r in requests]


def tails(engine):
    return sum(block.block_hash is not None for block in engine.pool.blocks)


@pytest.mark.parametrize("size", [128, 64, 32])
@pytest.mark.parametrize("length", [100, 700, 5000, 8192, 8193, 20000, 24576, 24700])
def test_a_prompt_reads_its_own_rows(length, size):
    engine = SerialEngine(size=size)
    prompt = words(length)
    assert engine.run(engine.request(prompt, words(300, 2))) == [0]


@pytest.mark.parametrize("size", [128, 32])
def test_the_same_hits_as_without_sharing(size):
    source = random.Random(5)
    lengths = [300, 1000, 5000, 9000, 12345, 20000]
    prompts = [words(n, n) for n in lengths]
    plan = []
    for turn in range(40):
        prompt = source.choice(prompts)
        cut = source.choice([len(prompt), len(prompt) - 1, source.randrange(2, len(prompt))])
        added = source.choice([0, 1, 60, 129, 700, 9000])
        plan.append((prompt[:cut] + words(added, 100 + turn), words(source.choice([1, 9, 150]), 7)))
    starts, cached = [], []
    for share in (False, True):
        engine = SerialEngine(num_blocks=30000, share=share, size=size)
        starts.append([engine.run(engine.request(*step)) for step in plan])
        cached.append(tails(engine))
    assert starts[0] == starts[1]
    assert cached[0] == cached[1]
    assert any(start != [0] for start in starts[0])


def test_requests_side_by_side():
    source = random.Random(9)
    engine = SerialEngine(num_blocks=6000, seed=3, chunk=3000)
    for turn in range(12):
        engine.run(*(
            engine.request(words(source.randrange(3, 12000), source.randrange(5)), words(source.randrange(1, 200), 8))
            for _ in range(4)
        ))


def test_chunks_of_any_length():
    engine = SerialEngine(num_blocks=8000, seed=4)
    source = random.Random(11)
    engine.next_chunk = lambda left: min(left, source.randrange(1, 9000))
    for turn in range(12):
        engine.run(engine.request(words(source.randrange(3, 40000), 20 + turn), words(50, 8)))


def test_a_long_prompt_needs_few_blocks():
    peaks = {}
    for share in (False, True):
        engine = SerialEngine(num_blocks=8000, share=share)
        engine.run(engine.request(words(65536)))
        peaks[share] = engine.peak
    dense = 65536 // BLOCK
    assert peaks[False] - dense > 2 * len(WINDOWS) * CHUNK // WINDOW * 0.9
    # One set of shared blocks, the encoders' tail every interval and the chunks' ends.
    expected = CHUNK // WINDOW + len(ENCODERS) * 2 * CHUNK // INTERVAL
    assert peaks[True] - dense <= expected + 9 * len(WINDOWS)


def blocks_for_one_request(context, chunk, size=WINDOW, interval=INTERVAL):
    """What the engine asks of a pool at its start."""
    config = NS(
        max_in_flight_tokens=2 * chunk,
        scheduler_config=NS(max_num_batched_tokens=chunk),
        model_config=NS(max_model_len=context),
        parallel_config=NS(decode_context_parallel_size=1),
    )
    return sum(
        KVCacheGroup.from_layers({"layer": layer}).max_allocated_blocks_per_request(config)
        for layer in layer_configs(size, interval)
    )


@pytest.mark.parametrize("size", [128, 64, 32])
@pytest.mark.parametrize("chunk", [CHUNK, 5000])
def test_the_sizing_covers_the_peak(size, chunk):
    needed = blocks_for_one_request(60000, chunk, size)
    for length in (59000, 40960, 33333):
        engine = SerialEngine(num_blocks=needed + 1, size=size, chunk=chunk)
        engine.run(engine.request(words(length), words(30, 2)))
        assert engine.peak <= needed


def test_admission_asks_for_no_more_than_the_pool_was_sized_for():
    engine = SerialEngine(num_blocks=20)
    managers = engine.manager.coordinator.single_type_managers
    config = NS(
        max_in_flight_tokens=2 * CHUNK,
        scheduler_config=NS(max_num_batched_tokens=CHUNK),
        model_config=NS(max_model_len=1 << 20),
    )
    for m in managers[1:-1]:
        sized = m.max_allocated_blocks_per_request(m.manager_config, WINDOW, False, config)
        assert m.max_admission_blocks_per_request == sized


def test_what_allocation_takes_is_what_was_counted():
    engine = SerialEngine(num_blocks=9000)
    coordinator, counted = engine.manager.coordinator, []
    count, pool = coordinator.get_num_blocks_to_allocate, engine.pool

    def counting(*args, **kwargs):
        counted.append((count(*args, **kwargs), pool.get_num_free_blocks()))
        return counted[-1][0]

    coordinator.get_num_blocks_to_allocate = counting
    allocate = engine.manager.allocate_slots

    def allocating(request, *args, **kwargs):
        result = allocate(request, *args, **kwargs)
        needed, free = counted[-1]
        assert free - pool.get_num_free_blocks() <= needed
        return result

    engine.manager.allocate_slots = allocating
    prompt = words(30000)
    engine.run(engine.request(prompt))
    engine.run(engine.request(prompt[:20000] + words(9000, 3)))
    assert counted


def test_blocks_come_back_when_a_prompt_is_given_up():
    engine = SerialEngine()
    waiting = deque([engine.request(words(40000))])
    for _ in range(3):
        engine.schedule(waiting)
    (request,) = engine.running
    assert engine.shared.num_held
    engine.finish(request, RequestStatus.FINISHED_ABORTED)
    while engine.queue:
        engine.execute()
    assert engine.pool.get_num_free_blocks() == engine.usable
    assert engine.shared.num_held == 0


def test_a_preempted_answer_is_computed_again():
    engine = SerialEngine(num_blocks=4000)
    request = engine.request(words(3000), words(20000, 2))
    request.append_output_token_ids(engine.live[request.request_id].stream[3000:20000])
    request.num_preemptions = 1
    assert engine.run(request) == [0]


def test_without_an_interval_every_block_stays_that_a_hit_can_end_at():
    manager = make_manager(4000, interval=None)
    install_shared_windows(NS(kv_cache_manager=manager))
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    request = Request(
        "r", words(8192), SamplingParams(max_tokens=1), None, block_hasher=HASHER
    )
    blocks = manager.allocate_slots(request, 8192).blocks
    # A hit ends at a whole block of 256 tokens and reads the 128 rows before.
    assert not any(block.is_null for gid in ENCODERS for block in blocks[gid][1::2])
    assert any(block.is_null for block in blocks[4])


def test_the_drive_never_stores_a_shared_block():
    """The offload selects blocks by number, so it has to pass the shared ones by its
    own rule: with the real rule, no chunk it selects stands on a shared block."""
    for length in (1024, 5000, 8191, 8192, 20000, 24700):
        manager = make_manager(4000)
        install_shared_windows(NS(kv_cache_manager=manager))
        engine = SerialEngine()
        request = engine.request(words(length))
        request.num_computed_tokens = 0
        tables = [[] for _ in KINDS]
        while request.num_computed_tokens < length:
            rows = min(CHUNK, length - request.num_computed_tokens)
            new = manager.allocate_slots(request, rows, num_lookahead_tokens=DRAFTS)
            for table, blocks in zip(tables, new.blocks):
                table.extend((block.block_id, block.is_null) for block in blocks)
            request.num_computed_tokens += rows
        gid = ENCODERS[0]
        manager_config = manager.coordinator.single_type_managers[gid].manager_config
        config = NS(
            blocks_per_chunk=1, alignment_tokens=BLOCK, retention_interval=INTERVAL,
            dcp_world_size=1, num_hash_lookahead_tokens=0, prefix_replay_tokens=REPLAY,
        )
        group = NS(
            manager_config=manager_config, manager_cls=SharedWindowManager,
            block_size=WINDOW, tokens_per_block=WINDOW,
        )
        chunks = list(candidates.iter_store_chunks(
            config, group, NS(block_ids=[number for number, _ in tables[gid]]),
            0, length // BLOCK * BLOCK // WINDOW, final_segment_end_chunk_idx=None,
            reachable_boundaries=candidates.store_boundaries(config, request),
        ))
        assert len(chunks) >= length // INTERVAL
        assert not any(tables[gid][chunk][1] for chunk in chunks), length


def test_ends_keep_the_rows_below_them():
    for length in (9000, 9001):
        starts = []
        for share in (False, True):
            engine, prompt = SerialEngine(share=share), words(length)
            engine.run(engine.request(prompt))
            starts.append([
                engine.run(engine.request(prompt[:-cut] + words(400, 30 + cut)))
                for cut in (*range(1, END_SLACK + 1), 64, REPLAY)
            ])
        assert starts[0] == starts[1]
        assert min(starts[1][:3]) >= [length - 4]
        # Another question than the prompt's last one.
        assert starts[1][4:] == [[(length - cut) // 2 * 2] for cut in (64, REPLAY)]


@pytest.mark.parametrize("chunk", [512, CHUNK])
def test_another_question_of_the_same_length(chunk):
    """It computes the question and nothing of the text, from the decoder rows that a
    prompt computed from nothing would have.

    With the served model's groups, whose drafter windows are ``CEDWindowManager``'s. The
    ``DFlashSlidingWindowManager`` of ``test_saved_ends`` can lack a block that such a
    start needs: there a text of 300 tokens with questions of 120 starts further back."""
    for length in (100, 300, 700, 767, 768, 769, 895, 1000, 1023, 1025, 1279):
        for asks in (5, 30, 120, REPLAY):
            engine, text = SerialEngine(chunk=chunk), words(length)
            engine.run(engine.request(text + words(asks, 2)))
            for seed in (3, 4):
                request = engine.request(text + words(asks, seed))
                assert engine.run(request) == [length // 2 * 2], (length, asks)
                own = max(0, length + asks - REPLAY)
                began = engine.cached_from[request.request_id]
                assert began == (own if length // 2 * 2 > own else None)


@pytest.mark.parametrize("length", [2048, 2049, 2050, 8193])
def test_a_whole_block_cannot_extend_another_questions_replay(length):
    engine, text = SerialEngine(), words(length)
    engine.run(engine.request(text + words(20, 2)))
    questions = [engine.request(text + words(n, n)) for n in (60, 100)]
    starts = [(length + n - REPLAY) // 2 * 2 for n in (60, 100)]
    assert [engine.manager.get_num_cached_tokens(q) for q in questions] == starts
    assert engine.run(*questions) == starts
    assert all(engine.cached_from[q.request_id] is None for q in questions)
    # Another question of the same length can take its decoder rows.
    same = engine.request(text + words(100, 4))
    assert engine.run(same) == [length // 2 * 2]
    assert engine.cached_from[same.request_id] == length + 100 - REPLAY


def test_a_whole_block_alone_cannot_borrow_an_earlier_replay():
    engine, text = SerialEngine(), words(2125)
    engine.run(engine.request(text + words(42, 2)))
    for saved in list(engine.ends._ends.values()):
        engine.ends.forget(saved)
    other = engine.request(text + words(44, 3))
    counted = engine.manager.get_num_cached_tokens(other)
    assert counted <= other.num_prompt_tokens - REPLAY
    assert engine.run(other) == [counted]
    assert engine.cached_from[other.request_id] is None


@pytest.mark.parametrize("rest", [100, 4096, CHUNK - 1])
def test_a_longer_last_chunk_takes_no_more_than_was_counted(rest):
    """The pool is sized for usual chunks, so the scheduler asks first whether one fits."""
    from spark_ds41.scheduler.long_chunks import LongChunks

    engine = SerialEngine(num_blocks=4000)
    engine.next_chunk = lambda left: left if left < 2 * CHUNK else CHUNK
    allocate, free, taken = engine.manager.allocate_slots, engine.pool.get_num_free_blocks, []

    def allocating(request, rows, *args, **kwargs):
        before = free()
        result = allocate(request, rows, *args, **kwargs)
        if rows > CHUNK:
            taken.append((rows, before - free()))
        return result

    engine.manager.allocate_slots = allocating
    engine.run(engine.request(words(3 * CHUNK + rest)))
    ((rows, blocks),) = taken
    assert rows == CHUNK + rest
    assert 0 < blocks <= LongChunks.blocks_for(engine.manager, rows)


@pytest.mark.parametrize("tokens", [1, CHUNK, 40481, 60941, 61440])
def test_long_chunk_reserves_one_block_per_compressor_ring(tokens):
    from spark_ds41.scheduler.long_chunks import LongChunks

    manager = make_manager(4096)
    groups = manager.coordinator.single_type_managers
    ring = next(g for g in groups if isinstance(g, CircularBufferManager))
    rings = NS(
        coordinator=NS(single_type_managers=[ring]),
        max_model_len=manager.max_model_len,
    )
    needed = LongChunks.blocks_for(rings, tokens)
    assert needed == 1
    assert ring.get_num_blocks_to_allocate("long", tokens, [], 0, 0, tokens) == needed
    assert len(ring.allocate_new_blocks("long", tokens, tokens)) == needed
    assert ring.get_num_blocks_to_allocate("long", tokens + 1, [], 0, 0, tokens + 1) == 0
    assert ring.allocate_new_blocks("long", tokens + 1, tokens + 1) == []


def test_a_mixed_pool_fits_a_long_chunk_without_releasing_the_decode_reserve():
    from spark_ds41.cluster_features import ChunkSizes
    from spark_ds41.scheduler.long_chunks import LongChunks, _SPARE_BLOCKS

    manager = make_manager(4096)
    chunks = LongChunks(ChunkSizes(32768, 61440, 32826, 61498))
    groups = manager.coordinator.single_type_managers
    regular = [g for g in groups if not isinstance(g, CircularBufferManager)]
    without = NS(coordinator=NS(single_type_managers=regular), max_model_len=manager.max_model_len)
    blocks = chunks.blocks_for(without, 61440) + len(groups) - len(regular)
    assert chunks.blocks_for(manager, 61440) == blocks
    available = blocks + _SPARE_BLOCKS
    probe = NS(
        coordinator=manager.coordinator, max_model_len=manager.max_model_len,
        block_pool=NS(get_num_free_blocks=lambda: available),
    )
    scheduler = NS(kv_cache_manager=probe)
    assert chunks._room(scheduler, 61440) == 61440
    available -= 1
    assert chunks._room(scheduler, 61440) < 61440
