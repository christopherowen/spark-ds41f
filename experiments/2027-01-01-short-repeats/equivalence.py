"""Replay identical histories on two independent caches. Pass the original saved_ends.py."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-31-more-saved-ends"))
import table


def view(hit):
    if hit is None:
        return None
    groups, start, floor, exact = hit
    blocks = [[b.block_id for b in group] for group in groups]
    return start, floor, blocks, exact and (exact.owner, exact.slot, exact.length)


def simulate(seed, old, new):
    rng = random.Random(seed)
    cap = rng.choice((8, 32, 96, 256, 2048))
    old.MAX_ENDS = new.MAX_ENDS = cap
    blocks = rng.choice((700, 4000))
    left, right = (table.Engine(code, blocks) for code in (old, new))
    for engine in (left, right):
        engine.ends._free_slots = list(range(cap))
    opening = table.words(rng, rng.choice((0, 100, 200, 200, 600)))
    stash = []
    hits = exact = 0
    for step in range(120):
        kind = rng.randrange(8)
        if not stash or kind == 0:
            tokens = opening + table.words(rng, rng.choice((3, 10, 31, 33, 99, 231, 256, 700)))
            images = ()
            if rng.randrange(4) == 0:
                at = rng.randrange(len(tokens) - 2)
                images = (table.NS(identifier=rng.choice(("a", "b")),
                                   mm_position=table.NS(offset=at, length=2)),)
            salt = rng.randrange(3)
        else:
            tokens, images, salt = rng.choice(stash[-24:])
            tokens = tokens.copy()
            if kind == 1:
                tokens += table.words(rng, rng.choice((1, 2, 30, 129, 300)))
            elif kind == 2:
                tokens[-rng.randint(1, min(len(tokens), 6))] = rng.randrange(10)
            elif kind == 3:
                tokens = tokens[:max(3, len(tokens) - rng.choice((1, 2, 4, 5, 151)))]
            elif kind == 4:
                salt = rng.randrange(3)
        images = tuple(i for i in images if i.mm_position.offset + 2 <= len(tokens))
        names = [salt, *((i.identifier, i.mm_position.offset) for i in images)]
        answer = table.words(rng, rng.choice((4, 4, 8, 30)))
        bound = rng.choice((None, None, 1, 4, 128, len(tokens) - 3))
        samples = []
        save_slot = rng.randrange(5) != 0
        for engine in (left, right):
            ends = engine.ends
            req = engine.request(table.Text(tokens, names), images)
            req.salt = salt
            short = view(ends.find(req, bound))
            full = view(ends.find(req))
            if save_slot and ends._free_slots:
                ends._slots[req.request_id] = ends._free_slots.pop()
            at = engine.serve(req, answer)
            order = [(s.owner, s.length, s.low, s.floor, s.prompt_end, s.slot)
                     for s in ends._ends.values()]
            samples.append((short, full, at, order, tuple(ends._free_slots)))
        assert samples[0] == samples[1], (seed, step, samples)
        records = right.ends
        live = set(records._ends.values())
        assert live == {s for bucket in records._by_key.values() for s in bucket.values()}
        assert live == {s for owned in records._by_owner.values() for s in owned}
        assert all(records._by_key[s.key][s.tokens, s.images] is s for s in live)
        for key, tails in records._short.items():
            assert tails == sorted(s.tokens for s in records._by_key[key].values())
        assert set(records._short) == {s.key for s in live if not s.base}
        hits += at > 0
        exact += full is not None and full[-1] is not None
        stash.extend(((tokens, images, salt), (tokens + answer, images, salt)))
    return hits, exact, left.pool.reused


if __name__ == "__main__":
    table.install_stand_ins()
    old, new = table.load(sys.argv[1]), table.load()
    for module in (old, new):
        module.generate_block_hash_extra_keys = lambda request, *_: (request.salt, 0)
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    samples = [simulate(seed, old, new) for seed in range(count)]
    print(count * 120, "requests. Matching hits, last rows and reused pages:",
          *map(sum, zip(*samples)))
