# SPDX-License-Identifier: Apache-2.0
"""KV blocks that are lent to the expert slots, on the real KV cache manager.

The engine takes the workers' side as badly as it may be: a step that the scheduler lets run
without the lent blocks finds them empty, and may not name one.
"""

import random
from collections import deque

import pytest

from spark_ds41.model.lent_blocks import install_lent_blocks

from .test_ends_on_drive import WithDrive
from .test_saved_ends import NS, words
from .test_shared_window import SerialEngine


class LentEngine(WithDrive, SerialEngine):
    def __init__(self, num_blocks=2000, kept=600, part=300, **kwargs):
        super().__init__(num_blocks=num_blocks, **kwargs)
        self.flags = deque()
        self.lent = install_lent_blocks(
            NS(
                kv_cache_manager=self.manager,
                connector=NS(lend_blocks=lambda lent: None),
            ),
            [1000 * blocks for blocks in (*range(kept, num_blocks, part), num_blocks)],
        )
        assert self.pool.num_gpu_blocks == kept
        self.taken = 0
        take, plain = self.lent.take, self.drive.take

        def counted():
            done = take()
            self.taken += done
            return done

        def tell():
            self.flags.append(self.lent.step())
            return plain()

        self.lent.take, self.drive.take = counted, tell

    @property
    def usable(self):
        return self.pool.num_gpu_blocks - 1

    @usable.setter
    def usable(self, value):
        pass

    def execute(self):
        end = self.lent.ends[self.flags.popleft()]
        for block in range(end, self.lent.ends[-1]):
            self.pages.pop(block, None)
        copies, rows, _ = self.queue[0]
        used = {c.src_block_id for c in copies} | {c.dst_block_id for c in copies}
        for *_, tables in rows:
            used.update(block for table in tables for block in table)
        assert max(used, default=0) < end
        super().execute()

    def rest(self):
        """A short request that runs until the blocks are lent again."""
        self.run(self.request(words(5, 77), words(600, 78)))
        assert self.lent.parts == 0


def test_short_requests_leave_them_alone():
    engine = LentEngine()
    for turn in range(30):
        engine.run(engine.request(words(1500, turn), words(40, 2)))
    assert engine.taken == 0


@pytest.mark.parametrize("length, parts", [(70_000, 0), (150_000, 1), (330_000, 3)])
def test_a_long_prompt_takes_what_it_needs_and_goes_on_from_the_drive(length, parts):
    engine = LentEngine()
    prompt, answer = words(length), words(40, 2)
    engine.run(engine.request(words(700, 5), answer))
    assert engine.run(engine.request(prompt, answer)) == [0]
    assert parts <= engine.taken <= parts + 1, engine.taken
    assert engine.run(engine.request(words(700, 5) + answer + words(9, 6), answer)) >= [736]
    engine.rest()
    [start] = engine.run(engine.request(prompt + answer + words(9, 3), words(5, 4)))
    assert start >= length + 36


def test_many_short_requests_at_once_take_them():
    engine = LentEngine(kept=200)
    requests = [engine.request(words(2500, turn), words(60, 2)) for turn in range(12)]
    assert engine.run(*requests) == [0] * 12
    assert engine.taken >= 1


def test_a_long_answer_takes_them():
    engine = LentEngine(kept=60)
    engine.run(engine.request(words(200), words(14_000, 2)))
    assert engine.taken == 1


def test_a_part_that_only_the_prompt_needed_goes_back_while_it_is_answered():
    engine = LentEngine(kept=400, part=100)
    seen, step = [], engine.lent.step
    engine.lent.step = lambda: seen.append(step()) or seen[-1]
    # The text takes 274 blocks, the chunks under way took the rest.
    engine.run(engine.request(words(70_000), words(600, 2)))
    assert max(seen) >= 1 and seen[-1] == 0


def test_the_cache_can_be_reset_with_and_without_them():
    engine = LentEngine()
    assert engine.pool.reset_prefix_cache()
    engine.run(engine.request(words(200_000), words(4, 2)))
    assert engine.lent.parts and engine.pool.reset_prefix_cache()
    engine.rest()
    assert engine.pool.reset_prefix_cache()


@pytest.mark.parametrize("seed", range(6))
def test_conversations_of_every_length(seed):
    source = random.Random(seed)
    engine = LentEngine(num_blocks=1800, kept=260, part=source.choice([90, 400]), seed=seed)
    talks = [words(source.choice([200, 900, 3000, 30_000, 60_000]), 50 + i) for i in range(5)]
    for turn in range(25):
        some = source.sample(range(5), source.choice([1, 1, 2]))
        requests = []
        for i in some:
            talks[i] = talks[i] + words(source.choice([5, 70, 700]), turn)
            answer = words(source.choice([20, 200, 2000]), turn + 1)
            requests.append(engine.request(talks[i], answer))
            talks[i] = talks[i] + answer
        engine.run(*requests)
    if max(map(len, talks)) > 60_000:
        assert engine.taken >= 1
