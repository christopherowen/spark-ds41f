"""A simulation, not a measurement: how many earlier conversations each size of the KV pool can continue, with shared window blocks and nothing on the drive.

The real KV cache manager runs without a GPU, with the engine's 17 groups and one Spark's prompt chunk. Conversations of 300 to 6,000 tokens and an answer of 300 come one
after the other. Then every one gets its next turn, oldest first, after GAP others came in between; in the second table a prompt of 100,000 tokens comes just before it. A
turn goes on from memory, or it is computed again from the start or from a whole block.

    keep.py [BLOCKS ...]      in the image, with the package's tests as `tests` on the path"""
import random, sys, time
from collections import defaultdict, deque

from tests.v1.core import test_shared_window as tsw
from tests.v1.core.test_saved_ends import words

CHUNK, TODAY, BLOCK, SLOT = 32768, 12_076, 227_840, (12_076 - 5_040) * 227_840 / 88
tsw.KINDS = ("dense", *["encoder"] * 7, *["decoder"] * 8, "ring")
tsw.ENCODERS = list(range(1, 8))


class Quick(tsw.SerialEngine):
    """Without the rows' contents."""

    def __init__(self, blocks, share):
        super().__init__(blocks, chunk=CHUNK, share=share, contents=False)


def run(blocks, share, gap, long):
    source, engine, talks, kept = random.Random(1), Quick(blocks, share), deque(), 0
    for i in range(gap + 60):
        prompt, answer = words(source.randrange(300, 6000), 1000 + i), words(300, 5000 + i)
        engine.run(engine.request(prompt, answer))
        talks.append(prompt + answer)
        if len(talks) <= gap:
            continue
        if long:
            engine.run(engine.request(words(100_000, 9000 + i), words(8, 3)))
        talk = talks.popleft()
        [start] = engine.run(engine.request(talk + words(30, 20_000 + i), words(8, 4)))
        kept += start >= len(talk) - 6
    return kept


pools = [(TODAY, False)] + [(int(b), True) for b in sys.argv[1:] or (5_040, 6_000, 7_000, 8_000, 9_000, TODAY)]
print("of 60 next turns, how many go on from memory; others in between, and the same with a prompt of 100,000 tokens right before the turn")
print(f"{'':34s}{'10':>5}{'20':>5}{'40':>5}{'60':>5}{'80':>5}{'120':>5}  |{'5':>5}{'20':>5}")
for blocks, share in pools:
    began = time.time()
    row = [run(blocks, share, gap, False) for gap in (10, 20, 40, 60, 80, 120)], [run(blocks, share, gap, True) for gap in (5, 20)]
    name = f"{blocks:,} blocks, {'shared, +' + str(round((TODAY - blocks) * BLOCK / SLOT)) + ' slots' if share else 'before'}"
    print(f"{name:34s}{''.join(f'{k:5d}' for k in row[0])}  |{''.join(f'{k:5d}' for k in row[1])}   ({time.time() - began:.0f} s)", flush=True)
