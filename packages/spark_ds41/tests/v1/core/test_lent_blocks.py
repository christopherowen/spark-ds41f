# SPDX-License-Identifier: Apache-2.0
"""KV blocks that are lent to the expert slots, on the real KV cache manager.

The engine takes the workers' side as badly as it may be: a step that the scheduler lets run
without the lent blocks finds them empty, and may not name one.
"""

import random
from collections import deque

import pytest

from spark_ds41.model.lent_blocks import QUIET_STEPS, install_lent_blocks

from .test_ends_on_drive import WithDrive
from .test_saved_ends import NS, words
from .test_shared_window import CHUNK, SerialEngine


class LentEngine(WithDrive, SerialEngine):
    def __init__(self, num_blocks=2000, kept=600, **kwargs):
        super().__init__(num_blocks=num_blocks, **kwargs)
        self.kept, self.flags = kept, deque()
        self.lent = install_lent_blocks(
            NS(
                kv_cache_manager=self.manager,
                connector=NS(lend_blocks=lambda lent: None),
                cache_config=NS(kv_cache_memory_bytes=num_blocks * 1000),
                scheduler_config=NS(max_num_batched_tokens=CHUNK),
            ),
            kept * 1000,
        )
        self.taken = 0
        take, plain = self.lent.take, self.drive.take

        def counted():
            self.taken += not self.lent.in_use
            take()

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
        if not self.flags.popleft():
            for block in range(self.kept, self.lent.total):
                self.pages.pop(block, None)
            copies, rows, _ = self.queue[0]
            used = {c.src_block_id for c in copies} | {c.dst_block_id for c in copies}
            for *_, tables in rows:
                used.update(block for table in tables for block in table)
            assert max(used, default=0) < self.kept
        super().execute()

    def rest(self):
        """A short request that runs until the blocks are lent again."""
        self.run(self.request(words(5, 77), words(3 * QUIET_STEPS * 6, 78)))
        assert not self.lent.in_use


def test_short_requests_leave_them_alone():
    engine = LentEngine()
    assert engine.pool.num_gpu_blocks == 600
    for turn in range(30):
        engine.run(engine.request(words(1500, turn), words(40, 2)))
    assert engine.taken == 0


@pytest.mark.parametrize("length", [70_000, 150_000])
def test_a_long_prompt_takes_them_and_a_later_one_goes_on_from_the_drive(length):
    engine = LentEngine()
    prompt, answer = words(length), words(40, 2)
    engine.run(engine.request(words(700, 5), answer))
    assert engine.run(engine.request(prompt, answer)) == [0]
    assert engine.taken == 1 and engine.lent.in_use
    # The short one's end did not have to go for it.
    assert engine.run(engine.request(words(700, 5) + answer + words(9, 6), answer)) >= [736]
    assert engine.drive.loads == 0
    engine.rest()
    [start] = engine.run(engine.request(prompt + answer + words(9, 3), words(5, 4)))
    assert start >= length + 36 and engine.taken == 2


def test_many_short_requests_at_once_take_them():
    engine = LentEngine(kept=200)
    requests = [engine.request(words(2500, turn), words(60, 2)) for turn in range(12)]
    assert engine.run(*requests) == [0] * 12
    assert engine.taken == 1


def test_a_long_answer_takes_them():
    engine = LentEngine(kept=60)
    engine.run(engine.request(words(200), words(14_000, 2)))
    assert engine.taken == 1


def test_short_requests_beside_a_long_one_leave_them_to_it():
    engine = LentEngine()
    long = engine.request(words(70_000), words(2_000, 2))
    engine.run(long, *[engine.request(words(900, 5 + i), words(400, 6)) for i in range(3)])
    assert engine.lent.in_use
    held = {b.block_id for b in engine.pool.blocks[engine.kept :] if b.block_hash}
    assert held
    for turn in range(12):  # they run while the long one's blocks are still cached
        engine.run(engine.request(words(900, 20 + turn), words(30, 6)))
    assert not engine.lent.in_use


def test_the_cache_can_be_reset_with_and_without_them():
    engine = LentEngine()
    assert engine.pool.reset_prefix_cache()
    engine.run(engine.request(words(70_000), words(4, 2)))
    assert engine.lent.in_use and engine.pool.reset_prefix_cache()
    engine.rest()
    assert engine.pool.reset_prefix_cache()


@pytest.mark.parametrize("seed", range(6))
def test_conversations_of_every_length(seed):
    source = random.Random(seed)
    engine = LentEngine(num_blocks=1800, kept=260, seed=seed)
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
    assert engine.taken >= 1
