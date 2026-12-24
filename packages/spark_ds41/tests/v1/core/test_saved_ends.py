# SPDX-License-Identifier: Apache-2.0
"""Hits that continue from a cached sequence's end, on the real KV cache manager.

``Engine`` stands in for the scheduler and the worker: steps overlap by one, drafts
are accepted and rejected, finished requests' blocks wait for the step in flight.
Every page row records the token history it was written from, and every row a step
reads is compared with the reading request's own history. A block that was handed
out too early, copied too late or labelled with the wrong end shows up as a row with
another history.
"""

import random
from collections import deque

import torch

from spark_ds41.model.ced_cache import CEDWindowManager, install_prefix_restore
from spark_ds41.model.saved_ends import END_SLACK, MAX_ENDS, SavedEnds
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MLAAttentionSpec,
)
from vllm.v1.request import Request, RequestStatus

BLOCK, HALF, RING, REPLAY = 256, 128, 32, 128
DENSE, INDEX, ENCODER, DECODER, DRAFT, CARRY = range(6)
SIZES = (BLOCK, BLOCK, HALF, HALF, HALF, RING)
CHUNK = 512
DRAFTS = 5

init_none_hash(sha256)
HASHER = get_request_block_hasher(HALF, sha256)


def make_manager(num_blocks=400):
    def page(size):
        return MLAAttentionSpec(
            block_size=size, num_kv_heads=1, max_tp_shards=1, head_size=8,
            dtype=torch.uint8,
        )

    def window(**extra):
        return dict(sliding_window=HALF, bounded_replay=True, replay_tokens=REPLAY, **extra)

    ring = AttentionSpec(
        block_size=RING, num_kv_heads=1, max_tp_shards=1, head_size=8, head_size_v=0,
        dtype=torch.float32, dcp_sharded=False,
    )
    layers = [
        FullAttentionManager.layer_config(page(BLOCK)),
        FullAttentionManager.layer_config(page(BLOCK)),
        SlidingWindowManager.layer_config(page(HALF), sliding_window=HALF),
        CEDWindowManager.layer_config(page(HALF), **window()),
        CEDWindowManager.layer_config(page(HALF), **window(extra_retained_tokens=1)),
        CircularBufferManager.layer_config(ring),
    ]
    groups = [
        KVCacheGroup({f"layer{i}": layer.spec}, layer.manager_config, layer.spec.block_size)
        for i, layer in enumerate(layers)
    ]
    return KVCacheManager(
        KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=1 << 16,
        scheduler_block_size=BLOCK,
        hash_block_size=HALF,
        max_in_flight_tokens=2 * CHUNK,
        enable_caching=True,
    )


class NS:
    def __init__(self, **values):
        self.__dict__.update(values)


def ends_of(manager) -> SavedEnds:
    """The table behind an installed manager."""
    for cell in manager.allocate_slots.__closure__:
        if isinstance(cell.cell_contents, SavedEnds):
            return cell.cell_contents
    raise AssertionError("no saved ends are installed")


def history(tokens):
    """One value a position that stands for every token up to it."""
    out, state = [], 0
    for token in tokens:
        state = hash((state, token))
        out.append(state)
    return out


class Engine:
    def __init__(self, num_blocks=400, seed=0):
        self.manager = make_manager(num_blocks)
        install_prefix_restore(NS(kv_cache_manager=self.manager, connector=None))
        self.ends = ends_of(self.manager)
        self.pool = self.manager.block_pool
        self.random = random.Random(seed)
        self.pages: dict[int, dict[int, int]] = {}
        self.queue: deque = deque()
        self.deferred: list = []
        self.step = self.done = 0
        self.running: list = []
        self.starts: dict[str, int] = {}
        self.live: dict[str, NS] = {}
        self.count = 0

    def request(self, prompt, answer=(7, 8, 9), salt=None, status=RequestStatus.FINISHED_STOPPED):
        self.count += 1
        request = Request(
            f"r{self.count}", list(prompt),
            SamplingParams(max_tokens=max(1, len(answer)), temperature=0.0), None,
            cache_salt=salt, block_hasher=HASHER,
        )
        self.live[request.request_id] = NS(
            request=request, stream=list(prompt) + list(answer),
            history=history(list(prompt) + list(answer)), end=status,
            computed=None, floor=0,
        )
        return request

    # The scheduler's part.

    def admit(self, request, copies):
        manager = self.manager
        blocks, hit, _ = manager.get_computed_blocks(request)
        assert manager.get_num_cached_tokens(request) == hit
        chunk = min(request.num_tokens - hit, CHUNK - hit % CHUNK)
        if manager.allocate_slots(
            request, chunk, num_new_computed_tokens=hit, new_computed_blocks=blocks,
            num_lookahead_tokens=DRAFTS,
        ) is None:
            return None
        request.status = RequestStatus.RUNNING
        request.num_computed_tokens = hit
        self.starts[request.request_id] = hit
        self.running.append(request)
        return chunk, 0

    def schedule(self, waiting):
        work = []
        for request in list(self.running):
            left = request.num_prompt_tokens - request.num_computed_tokens
            if left > 0:
                rows, drafts = min(left, CHUNK - request.num_computed_tokens % CHUNK), 0
            else:
                rows, drafts = 1 + DRAFTS, DRAFTS
            if self.manager.allocate_slots(
                request, rows, num_lookahead_tokens=DRAFTS
            ) is None:
                self.finish(request, RequestStatus.FINISHED_ABORTED)
                continue
            work.append((request, rows, drafts))
        while waiting:
            planned = self.admit(waiting[0], None)
            if planned is None:
                break
            work.append((waiting.popleft(), *planned))
        copies, retained = self.manager.take_kv_cache_block_copies()
        written = {copy.dst_block_id for copy in copies}
        assert not written & {copy.src_block_id for copy in copies}, "chained copies"
        if not work:
            assert not copies
            return False
        self.step += 1
        if retained:
            self.deferred.append((self.step, retained))
        rows = []
        for request, count, drafts in work:
            tables = [list(group) for group in self.manager.get_blocks(request.request_id).blocks]
            rows.append((request, count, drafts, tables))
            request.num_computed_tokens += count
            request.num_in_flight_tokens += count
        self.queue.append((copies, rows))
        return True

    def finish(self, request, status):
        request.status = status
        self.running.remove(request)
        if self.queue:
            self.deferred.append((self.step, self.manager.pop_blocks_for_free(request)[::-1]))
        else:
            self.manager.free(request)

    # The worker's part, and the scheduler's when the step's tokens are back.

    def execute(self):
        copies, rows = self.queue.popleft()
        for copy in copies:
            self.pages[copy.dst_block_id] = dict(self.pages.get(copy.src_block_id, {}))
        results = []
        for request, count, drafts, tables in rows:
            state = self.live[request.request_id]
            prompt = request.num_prompt_tokens
            if state.computed is None:
                state.computed = start = self.starts[request.request_id]
                inside = start > prompt - REPLAY
                state.floor = max(start - HALF if inside else start, prompt - REPLAY, 0)
            start = state.computed
            self.read(state, start, tables)
            if start < prompt:
                right = count
            else:
                known = len(state.stream) - start
                right = min(1 + self.random.randint(0, drafts), max(known, 1))
            for position in range(start, start + count):
                good = position - start < right and position < len(state.history)
                value = state.history[position] if good else object()
                for gid, table in enumerate(tables):
                    if gid in (DECODER, DRAFT) and position < state.floor:
                        continue
                    self.write(gid, table, position, value)
            state.computed += right
            results.append((request, count, drafts, right, state.computed))
        self.done += 1
        for request, count, drafts, right, computed in results:
            request.num_in_flight_tokens -= count
            if request.is_finished():
                continue
            if drafts:
                request.num_computed_tokens -= count - right
            if computed < request.num_prompt_tokens:
                continue
            self.append(request, computed)
        while self.deferred and self.deferred[0][0] <= self.done:
            self.pool.free_blocks(self.deferred.pop(0)[1])

    def append(self, request, computed):
        state = self.live[request.request_id]
        for token in state.stream[request.num_tokens : computed + 1]:
            request.append_output_token_ids(token)
        if request.num_tokens == len(state.stream):
            extra = request.num_computed_tokens - request.num_in_flight_tokens
            request.num_computed_tokens -= max(0, extra - (request.num_tokens - 1))
            self.finish(request, state.end)

    def write(self, gid, table, position, value):
        block = table[0] if gid == CARRY else table[position // SIZES[gid]]
        assert not block.is_null, (gid, position)
        self.pages.setdefault(block.block_id, {})[position % SIZES[gid]] = value

    def read(self, state, start, tables):
        for gid, table in enumerate(tables):
            if gid == CARRY:
                if start % 2 and start != self.starts[state.request.request_id]:
                    page = self.pages[table[0].block_id]
                    assert page[(start - 1) % RING] == state.history[start - 1]
                continue
            lowest = 0 if gid in (DENSE, INDEX) else max(0, start - HALF + (gid != DRAFT))
            if gid in (DECODER, DRAFT):
                lowest = max(lowest, state.floor)
            for position in range(lowest, start):
                block = table[position // SIZES[gid]]
                assert not block.is_null, (state.request.request_id, gid, position)
                row = self.pages.get(block.block_id, {}).get(position % SIZES[gid])
                assert row == state.history[position], (
                    f"{state.request.request_id} group {gid} row {position} of {start}"
                )

    def run(self, *requests):
        waiting = deque(requests)
        while waiting or self.running or self.queue:
            scheduled = self.schedule(waiting)
            if len(self.queue) > 1 or not scheduled:
                if not self.queue:
                    raise AssertionError("nothing can be scheduled")
                self.execute()
        while self.deferred:
            self.pool.free_blocks(self.deferred.pop(0)[1])
        return [self.starts[r.request_id] for r in requests]


def words(count, seed=1, vocabulary=50000):
    source = random.Random(seed)
    return [source.randrange(10, vocabulary) for _ in range(count)]


def test_a_repeated_prompt_leaves_two_or_three_rows():
    for length in (3, 7, 130, 255, 256, 257, 300, 383, 384, 385, 512, 1000, 1003, 1025):
        engine, prompt = Engine(), words(length)
        assert engine.run(engine.request(prompt)) == [0]
        (start,) = engine.run(engine.request(prompt))
        # One past a block boundary, the whole blocks already reach further.
        assert start == max((length - 2) // 2 * 2, (length - 1) // BLOCK * BLOCK)
        # And again, from the same end.
        assert engine.run(engine.request(prompt)) == [start]


def test_a_repeat_beside_the_running_donor():
    engine, prompt = Engine(), words(1000)
    donor, waiting = engine.request(prompt, words(400, 2)), deque()
    waiting.append(donor)
    for _ in range(8):
        engine.schedule(waiting)
        if len(engine.queue) > 1:
            engine.execute()
    assert engine.run(engine.request(prompt, words(300, 3))) == [998]


def test_longer_prompts_compute_only_their_new_text():
    for length in (300, 384, 1000, 1023, 1024, 1025, 1281):
        for added in (1, 2, 5, 60, 127, 128, 129, 700):
            engine, prompt = Engine(), words(length)
            engine.run(engine.request(prompt))
            (start,) = engine.run(engine.request(prompt + words(added, 9)))
            whole = min(length, length + added - 1) // BLOCK * BLOCK
            tail = min(length, length + added - 2) // 2 * 2
            assert start == max(whole, tail), (length, added)


def test_the_next_turn_continues_from_the_answer():
    for count in (333, 334):
        engine, prompt, answer = Engine(), words(900), words(count, 2)
        engine.run(engine.request(prompt, answer))
        (start,) = engine.run(engine.request(prompt + answer + words(40, 3)))
        # The last answer token was sampled. Its row belongs to a step that was still
        # in flight when the request finished, so it does not count as computed.
        assert start == (len(prompt) + len(answer) - 1) // 2 * 2


def test_a_turn_that_reopens_the_answer_differently():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    for changed in (1, 2):
        follow = prompt[: 1000 - changed] + words(50, 20 + changed)
        assert engine.run(engine.request(follow)) == [(1000 - changed) // 2 * 2]
    follow = prompt[: 1000 - END_SLACK - 1] + words(50, 30)
    (start,) = engine.run(engine.request(follow))
    assert start % BLOCK == 0


def test_a_shorter_prompt_does_not_borrow_later_decoder_rows():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    # Its decoder rows would begin one row before the donor's do.
    (start,) = engine.run(engine.request(prompt[:999]))
    assert start <= 999 - REPLAY


def test_what_separates_whole_blocks_separates_ends():
    engine, prompt = Engine(), words(100)
    engine.run(engine.request(prompt, salt="one"))
    assert engine.run(engine.request(prompt, salt="two")) == [0]
    assert engine.run(engine.request(prompt)) == [0]
    assert engine.run(engine.request(prompt, salt="one")) == [98]


def test_an_evicted_tail_forgets_its_end():
    engine, prompt = Engine(num_blocks=60), words(700)
    engine.run(engine.request(prompt))
    held = {b.block_id for s in engine.ends._ends.values() for _, t in s.tails.values() for b in t}
    assert held and held <= set(engine.pool._reuse_watchers)
    for seed in range(5):
        engine.run(engine.request(words(1200, 40 + seed)))
    assert engine.run(engine.request(prompt)) == [0]


def test_a_tail_outlives_unhashed_scratch():
    """A freed tail waits with the hashed blocks, not at the front of the queue."""
    engine, prompt = Engine(num_blocks=120), words(700)
    engine.run(engine.request(prompt))
    engine.run(engine.request(words(1200, 5)))
    assert engine.run(engine.request(prompt)) == [698]


def test_resetting_the_cache_forgets_everything():
    engine, prompt = Engine(), words(700)
    engine.run(engine.request(prompt))
    assert engine.manager.reset_prefix_cache()
    ends = engine.ends
    assert not ends._ends and not ends._by_key and not ends._by_block
    assert not engine.pool._reuse_watchers
    assert engine.run(engine.request(prompt)) == [0]


def test_the_table_is_bounded():
    engine = Engine(num_blocks=4000)
    for seed in range(MAX_ENDS):
        engine.run(engine.request(words(20, 100 + seed)))
    assert len(engine.ends._ends) == MAX_ENDS
    watched = {b.block_id for s in engine.ends._ends.values() for _, t in s.tails.values() for b in t}
    assert watched == set(engine.pool._reuse_watchers) == set(engine.ends._by_block)


def test_a_failed_request_leaves_no_end():
    engine, prompt = Engine(), words(700)
    engine.run(engine.request(prompt, words(60, 2), status=RequestStatus.FINISHED_ERROR))
    assert not engine.ends._ends


def test_a_longer_hit_in_another_tier_drops_the_tail():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    request = engine.request(prompt + words(600, 4))
    blocks, hit, _ = engine.manager.get_computed_blocks(request)
    assert hit == 1000
    whole = engine.manager.truncate_computed_blocks(blocks, 768)
    assert [len(group) for group in whole.blocks] == [3, 3, 6, 0, 0, 0]
    near = engine.request(prompt + words(3, 4))
    blocks, hit, _ = engine.manager.get_computed_blocks(near)
    assert hit == 1000 and len(blocks.blocks[DECODER]) == 8
    assert engine.manager.truncate_computed_blocks(blocks, 768).blocks[DECODER] == []


def test_requests_that_must_not_share_do_not():
    engine, prompt = Engine(), words(700)
    engine.run(engine.request(prompt))
    request = engine.request(prompt)
    request.num_preemptions = 1
    assert engine.manager.get_computed_blocks(request)[1] % BLOCK == 0


def test_random_conversations_read_only_their_own_history():
    better = 0
    for seed in range(12):
        source = random.Random(seed)
        engine = Engine(num_blocks=source.choice((70, 110, 200, 600)), seed=seed)
        known = [words(source.randrange(3, 1300), seed * 100 + i) for i in range(3)]
        for turn in range(14):
            batch = []
            for _ in range(source.randrange(1, 4)):
                prompt = list(source.choice(known))
                kind = source.randrange(5)
                if kind == 1:
                    prompt = prompt[: max(3, len(prompt) - source.randrange(1, 7))]
                elif kind >= 2:
                    prompt = prompt[: len(prompt) - source.choice((0, 0, 1, 2, 3))]
                if kind in (1, 2, 3):
                    added = source.choice((1, 2, 30, 127, 128, 129, 500))
                    prompt += words(added, source.randrange(10**6))
                prompt = prompt[:2200]
                answer = words(source.randrange(1, 90), source.randrange(10**6))
                known.append(prompt + answer)
                batch.append(engine.request(prompt, answer))
            for request, start in zip(batch, engine.run(*batch)):
                better += start % BLOCK != 0
        assert engine.pool.get_num_free_blocks() == engine.pool.num_gpu_blocks - 1
        assert all(b.ref_cnt == 0 for b in engine.pool.blocks if not b.is_null)
    assert better > 80, better
