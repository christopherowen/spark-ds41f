# SPDX-License-Identifier: Apache-2.0
"""Hits that continue from a cached sequence's end, on the real KV cache manager.

``Engine`` stands in for the scheduler and the worker: steps overlap by one, drafts
are accepted and rejected, finished requests' blocks wait for the step in flight.
Every page row records the history it was written from, tokens and images, and every
row a step reads is compared with the reading request's own history. A block that was handed
out too early, copied too late or labelled with the wrong end shows up as a row with
another history. A decoder row also records from where on it saw its window, so one that a
next turn computes with a shorter window than decoding would shows up in the turn after it. A step that runs no model pass must find every row of its prompt in
its blocks, and the last one in the workers' slot.
"""

import random
from collections import deque

import torch

from spark_ds41.model.ced import replay_rows
from spark_ds41.model.ced_cache import (
    CEDWindowManager,
    install_prefix_restore,
    tell_decoder_rows,
)
from spark_ds41.model.saved_ends import END_SLACK, MAX_ENDS
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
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
# The token of every row of every image.
IMAGE = 129264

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

    draft = AttentionSpec(
        block_size=HALF, num_kv_heads=1, max_tp_shards=1, head_size=8, head_size_v=8,
        dtype=torch.uint8, dcp_sharded=False,
    )
    ring = AttentionSpec(
        block_size=RING, num_kv_heads=1, max_tp_shards=1, head_size=8, head_size_v=0,
        dtype=torch.float32, dcp_sharded=False,
    )
    layers = [
        FullAttentionManager.layer_config(page(BLOCK)),
        FullAttentionManager.layer_config(page(BLOCK)),
        SlidingWindowManager.layer_config(page(HALF), sliding_window=HALF),
        CEDWindowManager.layer_config(page(HALF), **window()),
        DFlashSlidingWindowManager.layer_config(
            draft,
            sliding_window=HALF,
            num_speculative_tokens=DRAFTS,
            max_in_flight_steps=2,
            num_lookahead_tokens=DRAFTS,
        ),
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


def place(tokens, *images):
    """``tokens`` with images over some of them, and what vLLM's processor says of
    those: ``images`` are a name, a position and a number of rows each."""
    tokens = list(tokens)
    for _, offset, rows in images:
        assert offset + rows <= len(tokens)
        tokens[offset : offset + rows] = [IMAGE] * rows
    return tokens, [
        NS(identifier=name, mm_position=NS(offset=offset, length=rows))
        for name, offset, rows in images
    ]


def history(tokens, images=()):
    """One value a position that stands for every token and image row up to it."""
    seen = {}
    for image in images or ():
        first = image.mm_position.offset
        for row in range(image.mm_position.length):
            seen[first + row] = (image.identifier, row)
    out, state = [], 0
    for position, token in enumerate(tokens):
        state = hash((state, token, seen.get(position)))
        out.append(state)
    return out


class Engine:
    # Whether a step still runs the row of an answer's last token, as it did before
    # drafts were cut at an end token: a draft accepted beside others has its row run.
    runs_the_last_row = True

    def __init__(self, num_blocks=400, seed=0):
        self.manager = make_manager(num_blocks)
        self.scheduler = scheduler = NS(
            kv_cache_manager=self.manager, connector=None,
            vllm_config=NS(model_config=NS(), speculative_config=NS(method="dspark")),
        )
        install_prefix_restore(scheduler)
        self.ends = scheduler._saved_ends
        self.slots: dict[int, tuple[int, int | None]] = {}
        self.skipped: list[str] = []
        self.pool = self.manager.block_pool
        self.random = random.Random(seed)
        self.pages: dict[int, dict[int, int]] = {}
        self.queue: deque = deque()
        self.deferred: list = []
        self.step = self.done = 0
        self.running: list = []
        self.starts: dict[str, int] = {}
        self.cached_from: dict[str, int | None] = {}
        self.live: dict[str, NS] = {}
        self.count = 0

    def request(
        self, prompt, answer=(7, 8, 9), salt=None, images=None,
        status=RequestStatus.FINISHED_STOPPED,
    ):
        self.count += 1
        request = Request(
            f"r{self.count}", list(prompt),
            SamplingParams(max_tokens=max(1, len(answer)), temperature=0.0), None,
            cache_salt=salt, mm_features=images, block_hasher=HASHER,
        )
        self.live[request.request_id] = NS(
            request=request, stream=list(prompt) + list(answer),
            history=history(list(prompt) + list(answer), images), end=status,
            computed=None, floor=0, began=0,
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
        self.manager.new_step_starts()
        work, new = [], []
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
            new.append(NS(req_id=waiting[0].request_id))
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
        output = NS(
            num_scheduled_tokens={r.request_id: count for r, count, _ in work},
            scheduled_new_reqs=new,
        )
        tell_decoder_rows(self.scheduler, output)
        self.cached_from.update((n.req_id, n.decoder_rows_from) for n in new)
        self.ends.after_schedule(
            output, {r.request_id: r for r in (*self.running, *(w[0] for w in work))}
        )
        self.queue.append((copies, rows, output))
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
        copies, rows, output = self.queue.popleft()
        restored = getattr(output, "restored_prompt_row", None)
        assert restored is None or len(rows) == 1
        for copy in copies:
            self.pages[copy.dst_block_id] = dict(self.pages.get(copy.src_block_id, {}))
        results = []
        for request, count, drafts, tables in rows:
            state = self.live[request.request_id]
            prompt = request.num_prompt_tokens
            if state.computed is None:
                state.computed = start = self.starts[request.request_id]
                self.begin(request, state, start)
            start = state.computed
            if restored is not None:
                self.restore(restored, state, prompt, tables)
                state.computed = prompt
                results.append((request, count, drafts, count, prompt))
                continue
            self.read(state, start, tables)
            if start < prompt:
                right = count
            else:
                known = len(state.stream) - start
                if not self.runs_the_last_row:
                    known -= 1
                right = min(1 + self.random.randint(0, drafts), max(known, 1))
            unrun = None if self.runs_the_last_row else len(state.stream) - 1
            for position in range(start, start + count):
                good = position - start < right and position < len(state.history)
                good = good and (position < prompt or position != unrun)
                value = state.history[position] if good else object()
                for gid, table in enumerate(tables):
                    if gid in (DECODER, DRAFT) and position < state.floor:
                        continue
                    if gid == DRAFT and table[position // SIZES[gid]].is_null:
                        continue
                    if gid == DECODER and good:
                        seen_from = max(position - HALF + 1, state.floor)
                        self.write(gid, table, position, (value, seen_from))
                        continue
                    self.write(gid, table, position, value)
            state.computed += right
            results.append((request, count, drafts, right, state.computed))
        for row in getattr(output, "kept_prompt_rows", ()):
            value = self.live[row.request_id].history[row.position]
            pair = None
            if row.ring_blocks:
                pair = self.pages[row.ring_blocks[0]][row.position % RING]
            self.slots[row.slot] = (value, pair)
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

    def begin(self, request, state, start):
        """A request's first step: from where on its decoder rows see each other
        (``floor``), and from where on the cached ones did (``began``)."""
        known, prompt = self.cached_from[request.request_id], request.num_prompt_tokens
        # It goes on from cached decoder rows only where they reach past its own
        # replay. Otherwise its last REPLAY rows are computed from nothing.
        assert (known is not None) == (start > max(prompt - REPLAY, 0))
        prefix = start if known is None else max(known, start - HALF)
        floors, _ = replay_rows(
            [1], [start], [prompt], [prefix], [False], continued=[known is not None]
        )
        state.floor = floors[0]
        state.began = floors[0] if known is None else known

    def restore(self, row, state, prompt, tables):
        """The step's workers run no layer: everything a model pass would have left
        behind must already be there."""
        self.skipped.append(row.request_id)
        value, pair = self.slots[row.slot]
        assert row.position == prompt - 1 and value == state.history[prompt - 1]
        assert bool(row.ring_blocks) == bool(prompt % 2)
        for block in row.ring_blocks:
            assert block == tables[CARRY][0].block_id
            self.pages.setdefault(block, {})[row.position % RING] = pair
        self.read(state, prompt, tables)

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
            if gid == DRAFT and start < state.request.num_prompt_tokens:
                continue
            lowest = 0 if gid in (DENSE, INDEX) else max(0, start - HALF + 1)
            if gid in (DECODER, DRAFT):
                lowest = max(lowest, state.floor)
            for position in range(lowest, start):
                block = table[position // SIZES[gid]]
                assert not block.is_null, (state.request.request_id, gid, position)
                row = self.pages.get(block.block_id, {}).get(position % SIZES[gid])
                expected = state.history[position]
                if gid == DECODER:
                    expected = (expected, max(position - HALF + 1, state.began))
                assert row == expected, (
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
        held = [s.slot for s in self.ends._ends.values() if s.slot is not None]
        assert sorted((*held, *self.ends._free_slots)) == list(range(MAX_ENDS))
        assert not self.ends._slots and not self.ends._whole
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


def test_a_repeated_prompt_runs_no_model_pass():
    for length in (7, 130, 131, 132, 255, 256, 257, 258, 259, 300, 385, 1000, 1003):
        engine, prompt = Engine(), words(length)
        engine.run(engine.request(prompt))
        repeats = [engine.request(prompt, words(40, seed)) for seed in (2, 3)]
        for repeat in repeats:
            engine.run(repeat)
        # Unless the rows it leaves to compute begin a block of their own, which the
        # request would have to share, not copy.
        begins_block = length > 3 and length % HALF in (1, 2, 3)
        assert engine.skipped == ([] if begins_block else [r.request_id for r in repeats])


def test_only_the_very_same_prompt_skips_the_model_pass():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    for other in (prompt[:-1] + [3], prompt[:-2] + [3, 4], prompt + [3], prompt[:-1]):
        engine.run(engine.request(other))
        assert not engine.skipped
        # What it computed is its own from here on.
        engine.run(engine.request(other))
        assert len(engine.skipped) == 1
        engine.skipped.clear()


def test_an_exact_short_prompt_wins_a_tie_on_the_last_pair():
    engine, opening = Engine(), words(98)
    engine.run(engine.request(opening + [2, 3]))
    prompt = opening + [2, 4]
    assert engine.run(engine.request(prompt)) == [98]
    assert not engine.skipped
    again = engine.request(prompt)
    assert engine.run(again) == [98]
    assert engine.skipped == [again.request_id]


def test_repeated_short_ends_keep_their_owner_and_separate_images_and_salts():
    engine, prompt = Engine(num_blocks=1000), words(231)
    ends = engine.ends
    owners = []
    for salt, name in (("x", "cat"), ("x", "dog"), ("y", "cat")):
        tokens, images = place(prompt, (name, 12, 4))
        first = engine.request(tokens, images=images, salt=salt)
        assert engine.run(first) == [0]
        owners.append(first.request_id)
        for _ in range(2):
            again = engine.request(tokens, images=images, salt=salt)
            assert engine.run(again) == [228]
            assert engine.skipped[-1] == again.request_id
            assert again.request_id not in ends._by_owner
        assert len(ends._ends) == 2 * len(owners)
        assert len(ends._by_owner[first.request_id]) == 2
    for saved in tuple(ends._by_owner[owners[0]]):
        ends.forget(saved)
        ends.forget(saved)
    assert set(ends._by_owner) == set(owners[1:])
    for salt, name, hit in (("x", "cat", 0), ("x", "dog", 228), ("y", "cat", 228)):
        tokens, images = place(prompt, (name, 12, 4))
        assert engine.run(engine.request(tokens, images=images, salt=salt)) == [hit]


def test_short_neighbours_bound_a_hit_without_breaking_an_insertion_order_tie():
    engine, opening = Engine(), words(200)
    suffix = words(30, 2)
    for token in (40, 10, 70):
        engine.run(engine.request(opening + [token] + suffix))
    for token in (7, 18, 60, 90):
        request = engine.request(opening + [token] + suffix)
        ends = engine.ends
        assert ends.find(request)[1] == 200
        # Only the first donor in insertion order wins, even for an end
        # lexicographically closer to the query.
        assert next(reversed(ends._ends.values())).tokens[200] == 40
        assert ends.find(request, 135)[1] == 134
        assert ends.find(request, 92) is None
    assert engine.manager.reset_prefix_cache()
    assert not engine.ends._short


def test_a_prompt_that_shares_its_step_runs_the_model():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    engine.run(engine.request(prompt), engine.request(prompt))
    assert not engine.skipped
    engine.run(engine.request(prompt))
    assert len(engine.skipped) == 1


def test_a_prompt_that_repeats_a_whole_conversation():
    """Its end was an answer's until now, so its last row is kept from here on."""
    engine, prompt, answer = Engine(), words(900), words(100, 2)
    engine.run(engine.request(prompt, answer))
    for skipped in (0, 1):
        engine.run(engine.request(prompt + answer))
        assert len(engine.skipped) == skipped


def test_a_hit_whose_end_is_gone_runs_the_model():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    for case in ("intact", "cut short", "forgotten"):
        repeat = engine.request(prompt)
        _, hit, _ = engine.manager.get_computed_blocks(repeat)
        assert repeat.request_id in engine.ends._whole
        if case == "forgotten":
            for saved in tuple(engine.ends._ends.values()):
                engine.ends.forget(saved)
        repeat.num_computed_tokens = 1000
        rows = 1000 - hit - (case == "cut short")
        output = NS(num_scheduled_tokens={repeat.request_id: rows})
        engine.ends.after_schedule(output, {repeat.request_id: repeat})
        assert hasattr(output, "restored_prompt_row") == (case == "intact")
        assert hasattr(output, "kept_prompt_rows") == (case != "intact")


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


def test_the_next_turn_needs_nothing_of_the_last_tokens_row():
    """The same hits whether or not the row of the answer's last token was ever run, at
    every place it can take in a block, and every row they read is the turn's own."""
    prompt = words(700)
    for count in (1, 2, *range(HALF - 6, HALF + 6), *range(2 * BLOCK - 4, 2 * BLOCK + 4)):
        answer, starts = words(count, 2), []
        for runs in (True, False):
            engine = Engine(seed=count)
            engine.runs_the_last_row = runs
            engine.run(engine.request(prompt, answer))
            follow = prompt + answer + words(40, 3)
            starts.append(engine.run(engine.request(follow, words(9, 4))))
            starts.append(engine.run(engine.request(follow + words(9, 4) + words(40, 5))))
        assert starts[:2] == starts[2:], count
        assert starts[0] == [(len(prompt) + count - 1) // 2 * 2]


def test_a_turn_after_a_turn_keeps_the_first_ones_decoder_rows():
    """Each turn goes on from the one before it. What the workers hear is where the first
    prompt's replay began, not where any later one would have."""
    engine, talk = Engine(), words(900)
    for turn in range(4):
        request = engine.request(talk, words(40, 50 + turn))
        (start,) = engine.run(request)
        assert engine.cached_from[request.request_id] == (900 - REPLAY if turn else None)
        assert turn == 0 or start > len(talk) - REPLAY
        talk = talk + words(40, 50 + turn) + words(30, 90 + turn)
    # More than a replay of new text: the turn rebuilds its own last rows.
    request = engine.request(talk + words(REPLAY, 7))
    (start,) = engine.run(request)
    assert start > 900 and engine.cached_from[request.request_id] is None


def test_a_turn_that_reopens_the_answer_differently():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    for changed in (1, 2):
        follow = prompt[: 1000 - changed] + words(50, 20 + changed)
        assert engine.run(engine.request(follow)) == [(1000 - changed) // 2 * 2]
    # Further back it is another question, and it rebuilds its own decoder rows.
    follow = engine.request(prompt[: 1000 - END_SLACK - 1] + words(50, 30))
    assert engine.run(follow) == [(1045 - REPLAY) // 2 * 2]
    assert engine.cached_from[follow.request_id] is None
    # The end keeps a replay and END_SLACK rows below it, and no more.
    follow = prompt[: 1000 - REPLAY - END_SLACK - 1] + words(300, 31)
    assert engine.run(engine.request(follow)) == [768]


def test_an_edit_before_the_answer_opening_rebuilds_its_own_decoder_rows():
    for length in (478, 511, 515, 516, 869, 959):
        engine, prompt = Engine(), words(length)
        engine.run(engine.request(prompt, words(24, 29)))
        # The last word before the two answer-opening tokens changed.
        # The new question adds eight tokens, so its replay begins later.
        edited = engine.request(prompt[:-3] + words(11, 42))
        end = (length - 3) // BLOCK * BLOCK
        assert not engine.ends.continues(edited, length - REPLAY, end)
        (start,) = engine.run(edited)
        assert start <= edited.num_prompt_tokens - REPLAY
        assert engine.cached_from[edited.request_id] is None


def test_another_question_of_another_length():
    """No answer may depend on which question came first, so it rebuilds its own decoder
    rows. The next question of its length goes on where the two part."""
    for asks, start in ((90, 1090 - REPLAY), (300, 1000), (57, 1057 - REPLAY - 1), (20, 768)):
        engine, text = Engine(), words(1000)
        engine.run(engine.request(text + words(60, 2)))
        first, second = (engine.request(text + words(asks, seed)) for seed in (3, 4))
        assert engine.run(first) == [start], asks
        assert engine.cached_from[first.request_id] is None
        assert engine.run(second) == [1000], asks


def test_the_end_that_reaches_furthest_is_taken():
    """An end is kept under the whole blocks below its lowest start, so of two ends the
    one under fewer blocks may reach further."""
    engine, text = Engine(), words(1150)
    engine.run(engine.request(text[:1060] + words(110, 2)))
    engine.run(engine.request(text))
    assert {saved.base for saved in engine.ends._ends.values()} >= {768, 1024}
    assert engine.run(engine.request(text + words(40, 3))) == [1150]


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
    assert not ends._by_owner
    assert not engine.pool._reuse_watchers
    assert engine.run(engine.request(prompt)) == [0]


def test_the_table_is_bounded():
    engine = Engine(num_blocks=16_000)
    for seed in range(MAX_ENDS):
        engine.run(engine.request(words(20, 100 + seed)))
    assert len(engine.ends._ends) == MAX_ENDS
    assert {s for group in engine.ends._by_owner.values() for s in group} == set(
        engine.ends._ends.values()
    )
    watched = {b.block_id for s in engine.ends._ends.values() for _, t in s.tails.values() for b in t}
    assert watched == set(engine.pool._reuse_watchers) == set(engine.ends._by_block)


def test_a_conversation_goes_on_after_two_hundred_others():
    engine, prompt, answer = Engine(num_blocks=16_000), words(900), words(60, 2)
    engine.run(engine.request(prompt, answer))
    for seed in range(200):
        engine.run(engine.request(words(20, 100 + seed)))
    (start,) = engine.run(engine.request(prompt + answer + words(40, 3)))
    assert start == (len(prompt) + len(answer) - 1) // 2 * 2


def test_chats_with_one_opening_each_go_on_from_their_own_end():
    engine, opening, answer = Engine(num_blocks=4000), words(100), words(20, 2)
    chats = [opening + words(60, 10 + seed) for seed in range(30)]
    # Differs from the first in one token, far below its end.
    chats.append(chats[0][:130] + [3] + chats[0][131:])
    for chat in chats:
        engine.run(engine.request(chat, answer))
    for chat in chats:
        (start,) = engine.run(engine.request(chat + answer + words(40, 3)))
        assert start == (len(chat) + len(answer) - 1) // 2 * 2
    # A new question can reuse the matching prefix up to the changed token.
    fork = engine.request(chats[1][:130] + [3] + chats[1][131:])
    assert engine.run(fork) == [130]
    assert engine.cached_from[fork.request_id] == len(chats[1]) - REPLAY
    # A change before the retained window rules out every saved end.
    early = engine.request(chats[1][:20] + [3] + chats[1][21:])
    assert engine.run(early) == [0]


def test_a_failed_request_leaves_no_end():
    engine, prompt = Engine(), words(700)
    engine.run(engine.request(prompt, words(60, 2), status=RequestStatus.FINISHED_ERROR))
    assert not engine.ends._ends
    assert not engine.ends._by_owner


def test_forgetting_a_faulted_requests_blocks_drops_donor_ends_and_keeps_others():
    for length, answer_len in ((120, 20), (120, 200), (700, 20)):
        engine = Engine()
        bad_prompt = words(length, 10)
        bad_answer = words(answer_len, 1)
        good_prompt = words(length, 99)
        good_answer = words(answer_len, 2)
        engine.run(engine.request(bad_prompt, bad_answer))
        engine.run(engine.request(good_prompt, good_answer))
        assert len(engine.ends._ends) == 4

        retry = engine.request(bad_prompt + words(12, 3), words(8, 4))
        evicted_ids: set[int] = set()
        for gid, mgr in enumerate(engine.manager.coordinator.single_type_managers):
            pool = getattr(mgr, "block_pool", None)
            if pool is None:
                continue
            for bhash in retry.block_hashes:
                key = bhash + gid.to_bytes(4, "big", signed=False)
                while (blk := pool.cached_block_hash_to_block.get_one_block(key)) is not None:
                    evicted_ids.add(blk.block_id)
                    pool._maybe_evict_cached_block(blk)
        engine.ends.forget_request_blocks(retry, evicted_ids)

        assert len(engine.ends._ends) == 2
        assert engine.manager.get_num_cached_tokens(engine.request(bad_prompt)) == 0
        assert (
            engine.manager.get_num_cached_tokens(
                engine.request(bad_prompt + bad_answer)
            )
            == 0
        )
        assert engine.manager.get_num_cached_tokens(engine.request(good_prompt)) > 0
        assert (
            engine.manager.get_num_cached_tokens(
                engine.request(good_prompt + good_answer)
            )
            > 0
        )


def test_a_longer_hit_in_another_tier_drops_the_tail():
    engine, prompt = Engine(), words(1000)
    engine.run(engine.request(prompt))
    request = engine.request(prompt + words(600, 4))
    blocks, hit, _ = engine.manager.get_computed_blocks(request)
    assert hit == 1000
    whole = engine.manager.truncate_computed_blocks(blocks, 768)
    assert [len(group) for group in whole.blocks] == [3, 3, 6, 0, 6, 0]
    near = engine.request(prompt + words(3, 4))
    blocks, hit, _ = engine.manager.get_computed_blocks(near)
    assert hit == 1000 and len(blocks.blocks[DECODER]) == 8
    assert engine.manager.truncate_computed_blocks(blocks, 768).blocks[DECODER] == []


def test_a_preempted_request_does_not_continue_from_an_end():
    engine, prompt = Engine(), words(700)
    engine.run(engine.request(prompt))
    request = engine.request(prompt)
    request.num_preemptions = 1
    assert engine.manager.get_computed_blocks(request)[1] % BLOCK == 0


def test_a_preempted_turn_rebuilds_its_own_replay():
    """It went on from cached rows and gave its blocks back in the middle of its answer.
    When it comes back it has none of those rows, and the workers must not hear of them."""
    engine, prompt = Engine(), words(700)
    engine.run(engine.request(prompt))
    request = engine.request(prompt + words(30, 5), words(9, 6))
    engine.manager.new_step_starts()
    blocks, hit, _ = engine.manager.get_computed_blocks(request)
    assert engine.manager.allocate_slots(
        request, request.num_tokens - hit, num_new_computed_tokens=hit,
        new_computed_blocks=blocks, num_lookahead_tokens=DRAFTS,
    ) is not None  # fmt: skip

    def told():
        new = [NS(req_id=request.request_id)]
        tell_decoder_rows(engine.scheduler, NS(scheduled_new_reqs=new))
        return new[0].decoder_rows_from

    assert told() == 700 - REPLAY
    request.num_computed_tokens = request.num_tokens
    request.append_output_token_ids(11)
    request.status = RequestStatus.PREEMPTED
    engine.manager.free(request)
    request.num_computed_tokens, request.num_preemptions = 0, 1
    assert engine.manager.get_computed_blocks(request)[1] <= len(prompt) + 30 - REPLAY
    assert told() is None


# Where an image lies in a prompt: its position, its rows, the prompt's length.
LAYOUTS = (
    (4, 60, 100),  # a prompt with no whole block
    (0, 100, 100),  # nothing but the image
    (600, 40, 700),  # in the tail
    (500, 40, 700),  # across the tail's first row
    (690, 10, 700),  # the prompt's last row is the image's
    (100, 40, 700),  # in a whole block
    (900, 40, 1025),
    (90, 1900, 2001),  # over several whole blocks
)


def test_two_images_never_share_an_answer():
    for offset, rows, length in LAYOUTS:
        engine, text = Engine(), words(length)
        cat = place(text, ("cat", offset, rows))
        dog = place(text, ("dog", offset, rows))
        assert cat[0] == dog[0]
        engine.run(engine.request(cat[0], images=cat[1]))
        # Same tokens. Nothing from the image on may come from the other prompt, and
        # the engine compares every row that is read.
        for other in (dog, (cat[0], None), place(text)):
            (start,) = engine.run(engine.request(other[0], images=other[1]))
            assert start <= offset, (offset, rows, length)
            assert not engine.skipped
        # Every prompt goes on from its own end, with its own last row.
        for own in (dog, cat, (cat[0], None), place(text)):
            repeat = engine.request(own[0], images=own[1])
            assert engine.run(repeat) == [max((length - 2) // 2 * 2, (length - 1) // BLOCK * BLOCK)]
            begins_block = length % HALF in (1, 2, 3)
            assert engine.skipped == ([] if begins_block else [repeat.request_id])
            engine.skipped.clear()


def test_an_image_counts_where_it_is():
    """The same images in another order or with another split, on the same tokens."""
    for length in (100, 700):
        text, first = words(length), length - 80
        for others in (
            (("dog", first, 30), ("cat", first + 30, 30)),
            (("cat", first, 30), ("cat", first + 30, 30)),
            (("cat", first, 20), ("dog", first + 20, 40)),
            (("cat", first, 30), ("dog", first + 30, 29)),
            (("cat", first, 30),),
        ):
            engine = Engine()
            tokens, images = place(text, ("cat", first, 30), ("dog", first + 30, 30))
            engine.run(engine.request(tokens, images=images))
            _, moved = place(text, *others)
            (start,) = engine.run(engine.request(tokens, images=moved))
            assert start <= first + 30 and not engine.skipped
            engine.run(engine.request(tokens, images=images))
            assert len(engine.skipped) == 1


def test_a_chat_goes_on_after_an_image():
    for offset, rows, length in LAYOUTS:
        engine, answer = Engine(), words(90, 2)
        prompt, images = place(words(length), ("cat", offset, rows))
        engine.run(engine.request(prompt, answer, images=images))
        end = (length + len(answer) - 1) // 2 * 2
        # The next turn, in words and with another image.
        turn = prompt + answer + words(80, 3)
        assert engine.run(engine.request(turn, images=images)) == [end]
        turn, more = place(turn, ("dog", length + len(answer) + 10, 40))
        assert engine.run(engine.request(turn, images=images + more)) == [end]
        # The same turn after another first image.
        _, other = place(prompt, ("bird", offset, rows))
        (start,) = engine.run(engine.request(turn, images=other + more))
        assert start <= offset


def test_whole_blocks_bring_an_image_prompts_decoder_rows():
    """The ends are gone, so what is left is the decoder's own whole blocks. Without
    those a request goes back to before its last ``REPLAY`` rows, to 768 here."""
    text = words(1100)
    cat, dog = (place(text, (name, 900, 40)) for name in ("cat", "dog"))
    engine = Engine()
    engine.run(engine.request(cat[0], images=cat[1]))
    for (tokens, images), expected in ((cat, 1024), (dog, 768)):
        for saved in tuple(engine.ends._ends.values()):
            engine.ends.forget(saved)
        assert engine.run(engine.request(tokens, images=images)) == [expected]


def test_random_conversations_read_only_their_own_history():
    """Texts, and chats with images that differ in nothing but which images they are."""
    better = skipped = swapped = 0
    for seed in range(16):
        source = random.Random(seed)
        pictured = seed % 2 == 1

        def fresh(count, number):
            tokens, images = words(count, number), []
            at = source.randrange(0, 40)
            while pictured and at + 90 < count and len(images) < 4:
                rows = source.choice((12, 40, 90))
                images.append((source.choice(("cat", "dog")), at, rows))
                at += rows + source.choice((0, 3, 200))
            return place(tokens, *images)

        def within(images, length):
            return [
                image for image in images
                if image.mm_position.offset + image.mm_position.length <= length
            ]

        engine = Engine(num_blocks=source.choice((70, 110, 200, 600)), seed=seed)
        known = [fresh(source.randrange(3, 1300), seed * 100 + i) for i in range(3)]
        asked: list[tuple] = []
        for turn in range(14):
            batch = []
            for _ in range(source.randrange(1, 4)):
                prompt, images = source.choice(known)
                prompt = list(prompt)
                kind = source.randrange(6)
                if kind == 1:
                    prompt = prompt[: max(3, len(prompt) - source.randrange(1, 7))]
                elif 2 <= kind <= 4:
                    prompt = prompt[: len(prompt) - source.choice((0, 0, 1, 2, 3))]
                elif kind == 5 and images:
                    # One of its images is another one.
                    images = list(images)
                    index = source.randrange(len(images))
                    images[index] = NS(
                        identifier=source.choice(("cat", "dog", "bird")),
                        mm_position=images[index].mm_position,
                    )
                    swapped += 1
                images = within(images, len(prompt))
                if kind in (1, 2, 3):
                    added = source.choice((1, 2, 30, 127, 128, 129, 500))
                    more, new = fresh(added, source.randrange(10**6))
                    for image in new:
                        image.mm_position.offset += len(prompt)
                    prompt, images = prompt + more, images + new
                prompt = prompt[:2200]
                images = within(images, len(prompt))
                answer = words(source.randrange(1, 90), source.randrange(10**6))
                known.append((prompt + answer, images))
                asked.append((prompt, images))
                batch.append(engine.request(prompt, answer, images=images))
            for start in engine.run(*batch):
                better += start % BLOCK != 0
            # One of them again, or an earlier one, with the engine to itself.
            prompt, images = source.choice(asked[-6:])
            engine.run(engine.request(prompt, words(9, turn), images=images))
        skipped += len(engine.skipped)
        assert engine.pool.get_num_free_blocks() == engine.pool.num_gpu_blocks - 1
        assert all(b.ref_cnt == 0 for b in engine.pool.blocks if not b.is_null)
    assert better > 100 and skipped > 60 and swapped > 15, (better, skipped, swapped)
