# SPDX-License-Identifier: Apache-2.0
"""How many next turns the table of saved ends still finds, and what a search costs.

The code under test is the real ``SavedEnds`` of ``packages/spark_ds41``. What it uses of
vLLM and torch is replaced by the small stand-ins below, so this needs neither, nor a
GPU. Requests run one after the other, there is no drive, and no time is modelled.

    python3 table.py turns                 next turns that find their end
    python3 table.py search --old OLD.py   time of one search, and of one finish
    python3 table.py same --old OLD.py     the same hit from both versions of ``find``

``OLD.py`` is ``model/saved_ends.py`` of the base commit.
"""

import argparse
import importlib
import itertools
import random
import statistics
import sys
import time
import tracemalloc
import types
from collections import OrderedDict
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "packages/spark_ds41/spark_ds41"
BLOCK, HALF, REPLAY, SLACK, CHUNK = 256, 128, 128, 4, 18816
ENCODERS, DECODERS = 7, 8
# The pool of ``tp4-ring``: 17,716,740,096 bytes.
POOL = 77_758


class NS:
    def __init__(self, **values):
        self.__dict__.update(values)


# -- what stands in for vLLM ---------------------------------------------------------


class Block:
    __slots__ = ("block_hash", "block_id", "is_null", "ref")

    def __init__(self, block_id, is_null=False):
        self.block_id, self.is_null = block_id, is_null
        self.block_hash, self.ref = None, 0


class Pool:
    """One queue of free blocks. Unhashed scratch goes to its front, hashed blocks and
    the tails of remembered ends to its back."""

    hash_block_size = HALF

    def __init__(self, count):
        self.free = OrderedDict((i, Block(i)) for i in range(1, count + 1))
        self.null_block = Block(0, True)
        self.cached, self._reuse_watchers = {}, {}
        self.reused = 0

    def get_cached_block(self, block_hash, groups):
        block = self.cached.get(block_hash)
        return [block] if block is not None else None

    def take(self, count):
        out = []
        for _ in range(count):
            _, block = self.free.popitem(last=False)
            if block.block_hash is not None:
                del self.cached[block.block_hash]
                block.block_hash = None
            watcher = self._reuse_watchers.get(block.block_id)
            if watcher is not None:
                self.reused += 1
                watcher(block)
            block.ref = 1
            out.append(block)
        return out

    def touch(self, blocks):
        for block in blocks:
            if block.ref == 0:
                del self.free[block.block_id]
            block.ref += 1

    def release(self, blocks, tails):
        for block in blocks:
            if block.is_null:
                continue
            block.ref -= 1
            if block.ref == 0:
                self.free[block.block_id] = block
                if block.block_hash is None and block.block_id not in tails:
                    self.free.move_to_end(block.block_id, last=False)


class Group:
    def __init__(self, pool, size):
        self.block_pool, self.block_size = pool, size
        self.scheduler_block_size, self.num_retained_tokens = BLOCK, HALF
        self.req_to_blocks, self.num_cached_block = {}, {}
        self._restored_floor = {}


class FullAttentionManager(Group):
    pass


class SlidingWindowManager(Group):
    pass


class CircularBufferManager(Group):
    pass


def install_stand_ins():
    def module(name, **values):
        made = sys.modules[name] = types.ModuleType(name)
        made.__dict__.update(values)
        return made

    for name in (
        "vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.kv_offload",
    ):  # fmt: skip
        module(name).__path__ = []
    log = NS(info=print, warning=print)
    module("torch")
    module("vllm.logger", init_logger=lambda name: log)
    module(
        "vllm.v1.core.kv_cache_utils",
        generate_block_hash_extra_keys=lambda *args: (None, 0),
        make_block_hash_with_group_id=lambda block_hash, group: block_hash,
        resolve_block_hashes=lambda hashes, small, size: hashes[size // small - 1 :: size // small],
    )
    module(
        "vllm.v1.core.single_type_kv_cache_manager",
        CircularBufferManager=CircularBufferManager,
        FullAttentionManager=FullAttentionManager,
        SlidingWindowManager=SlidingWindowManager,
    )
    module(
        "vllm.v1.kv_offload.base",
        OffloadKey=bytes,
        make_offload_key=lambda block_hash, group: block_hash,
    )
    module(
        "vllm.v1.request",
        RequestStatus=NS(FINISHED_ERROR=1, FINISHED_STOPPED=2, FINISHED_LENGTH_CAPPED=3),
    )
    # The package without its ``__init__`` files, which import the model.
    for name in ("", ".model", ".runner", ".kv_offload"):
        module("spark_ds41" + name).__path__ = [str(PACKAGE / name.strip("."))]
    module("spark_ds41.model.shared_window", END_SLACK=SLACK)


def load(path=None):
    if path is None:
        return importlib.import_module("spark_ds41.model.saved_ends")
    made = sys.modules["old_saved_ends"] = types.ModuleType("old_saved_ends")
    exec(compile(Path(path).read_text(), str(path), "exec"), made.__dict__)
    return made


# -- an engine that only keeps the books ---------------------------------------------


class Request:
    mm_features = None
    num_in_flight_tokens = 0

    def __init__(self, name, text, images=()):
        self.request_id, self.text = name, text
        self.all_token_ids, self.block_hashes = text.tokens[:], text.hashes[:]
        self.num_prompt_tokens = self.num_tokens = len(self.all_token_ids)
        self.num_computed_tokens = 0
        self.mm_features = list(images) or None
        self.status = None

    def get_max_cache_hit_length(self, bound=None):
        return self.num_tokens - 1 if bound is None else min(bound, self.num_tokens - 1)


class Text:
    """Tokens, and the hash of every whole half block with all before it."""

    def __init__(self, tokens=(), names=()):
        self.tokens, self.hashes, self.names = [], [], tuple(names)
        self.add(tokens)

    def add(self, tokens):
        self.tokens += tokens
        while (at := len(self.hashes) * HALF) + HALF <= len(self.tokens):
            before = self.hashes[-1] if self.hashes else self.names
            self.hashes.append(hash((before, tuple(self.tokens[at : at + HALF]))))
        return self


class Engine:
    def __init__(self, module, blocks=POOL):
        self.pool = pool = Pool(blocks)
        self.dense = FullAttentionManager(pool, BLOCK)
        self.windows = [SlidingWindowManager(pool, HALF) for _ in range(ENCODERS + DECODERS)]
        groups = [self.dense, *self.windows]
        manager = NS(coordinator=NS(single_type_managers=groups, prefix_replay_tokens=REPLAY))
        decoders = tuple(self.windows[ENCODERS:])
        assert module.SavedEnds.supports(manager, decoders)
        self.ends = module.SavedEnds(manager, decoders, lambda request: True)
        self.count, self.finishes = 0, []

    def request(self, text, images=()):
        self.count += 1
        return Request(f"r{self.count}", text, images)

    def hash_whole(self, request, blocks, length):
        for index in range(length // BLOCK):
            block_hash = request.block_hashes[2 * index + 1]
            if blocks[index].block_hash is None and block_hash not in self.pool.cached:
                blocks[index].block_hash = block_hash
                self.pool.cached[block_hash] = blocks[index]
        self.dense.num_cached_block[request.request_id] = length // BLOCK

    def slide(self, group, name, end):
        """The window's blocks below ``end``, and what is left behind given back."""
        blocks = group.req_to_blocks.setdefault(name, [])
        first = max(0, end - HALF - SLACK) // HALF
        self.pool.release(blocks[:first], self.ends._by_block)
        blocks[:first] = [self.pool.null_block] * first
        blocks += self.pool.take(-(-end // HALF) - len(blocks))

    def serve(self, request, answer, find=None):
        """Run ``request`` to its end. Returns the position it continued from."""
        ends, pool, name = self.ends, self.pool, request.request_id
        prompt, hit = request.num_prompt_tokens, (find or ends.find)(request)
        if hit is not None:
            blocks, start, floor, _ = hit
            shared = blocks[0][: start // BLOCK]
        else:
            start, floor, shared = 0, None, []
            for block_hash in request.block_hashes[1 : (prompt - 1) // BLOCK * 2 : 2]:
                if (block := pool.cached.get(block_hash)) is None:
                    break
                shared.append(block)
        ends._set_floor(name, floor)
        pool.touch(shared)
        blocks = self.dense.req_to_blocks[name] = list(shared)
        # The window blocks that the layers of a chunk take turns with.
        new = min(prompt - len(shared) * BLOCK, CHUNK)
        scratch = pool.take(new // HALF)
        blocks += pool.take(-(-prompt // BLOCK) - len(blocks))
        for group in self.windows:
            self.slide(group, name, prompt)
        pool.release(scratch, ends._by_block)
        self.hash_whole(request, blocks, prompt)
        request.num_computed_tokens = prompt
        began = time.perf_counter()
        ends.before_allocation(request)
        spent = time.perf_counter() - began

        request.text.add(answer)
        request.all_token_ids, request.block_hashes = request.text.tokens[:], request.text.hashes[:]
        end = request.num_tokens = len(request.all_token_ids)
        blocks += pool.take(-(-end // BLOCK) - len(blocks))
        for group in self.windows:
            self.slide(group, name, end - 1)
        # The row of the last token was never computed.
        self.hash_whole(request, blocks, end - 1)
        request.num_computed_tokens, request.status = end - 1, 2
        began = time.perf_counter()
        ends.before_free(request)
        self.finishes.append(spent + time.perf_counter() - began)
        for group in (self.dense, *self.windows):
            pool.release(group.req_to_blocks.pop(name)[::-1], ends._by_block)
            group._restored_floor.pop(name, None)
        self.dense.num_cached_block.pop(name)
        return start


def words(source, count, vocabulary=50_000):
    return [source.randrange(10, vocabulary) for _ in range(count)]


# -- the three questions -------------------------------------------------------------


def turns(module, people, others, limit, seed, blocks=POOL, rounds=8):
    """``people`` chats of ``rounds`` turns, and beside each turn ``others`` requests
    that never come back. Every round is in another order. Returns the share of next
    turns that go on from their exact end."""
    module.MAX_ENDS, source = limit, random.Random(seed)
    engine = Engine(module, blocks)
    chats = [Text(words(source, source.randrange(2000, 8000))) for _ in range(people)]
    found = asked = 0
    for turn in range(rounds):
        work = [*range(people), *[None] * (people * others)]
        source.shuffle(work)
        for who in work:
            answer = words(source, source.randrange(50, 400))
            if who is None:
                alone = Text(words(source, source.randrange(200, 1500)))
                engine.serve(engine.request(alone), answer)
                continue
            chat, end = chats[who], len(chats[who].tokens) - 1
            if turn:
                chat.add(words(source, source.randrange(20, 200)))
            start = engine.serve(engine.request(chat), answer)
            if turn:
                asked += 1
                found += start == end // 2 * 2
    return found / asked, engine.pool.reused, len(engine.ends._ends)


def show_turns(module):
    print(f"people others blocks    limit | next turns that find their end | ends in the table")
    cases = [(1, 0, POOL), (1, 100, POOL), (1, 200, POOL), (1, 600, POOL)]
    cases += [(people, others, POOL) for people in (16, 64, 128) for others in (0, 1, 2)]
    cases += [(256, 0, POOL), (256, 1, POOL), (128, 1, 20_000), (16, 1, 5040)]
    for people, others, blocks in cases:
        for limit in (256, 1024, 1 << 40):
            runs = [turns(module, people, others, limit, seed, blocks) for seed in range(3)]
            shares = [100 * run[0] for run in runs]
            name = "none" if limit > 1 << 30 else limit
            print(
                f"{people:6} {others:6} {blocks:6} {name:>8} | "
                f"{min(shares):5.1f} - {max(shares):5.1f} % | "
                f"{max(run[2] for run in runs):5} | blocks taken from ends {runs[0][1]}",
                flush=True,
            )


def filled(module, limit, kind, source):
    """A full table of short chats with one opening of 200 tokens. ``kind`` "ends alike":
    they also have one length and one last sentence, and differ in one token before it."""
    module.MAX_ENDS = limit
    engine, opening = Engine(module), words(source, 200)
    last, number = words(source, 30), itertools.count(50_000)

    def chat():
        if kind == "ends alike":
            return [*opening, next(number), *last]
        return opening + words(source, source.randrange(10, 50))

    for _ in range(limit // 2):
        engine.serve(engine.request(Text(chat())), words(source, 5))
    assert len(engine.ends._ends) == limit
    return engine, chat, opening


def show_search(module, old):
    print("ms a search, median of 200 (highest)")
    for kind in ("ends differ", "ends alike"):
        for limit in (256, 1024):
            source = random.Random(1)
            engine, chat, opening = filled(module, limit, kind, source)
            known = Text(chat())
            engine.serve(engine.request(known), words(source, 5))
            known.add(words(source, 10))
            prompts = {
                "a new short chat": Text(chat()),
                "its next turn": known,
                "a new prompt of 32K": Text(opening + words(source, 32_000)),
                "a short text of another kind": Text(words(source, 230)),
            }
            for name, text in prompts.items():
                request, line = engine.request(text), []
                for find in (old.SavedEnds.find, module.SavedEnds.find):
                    times = []
                    for _ in range(200):
                        began = time.perf_counter()
                        find(engine.ends, request)
                        times.append(1000 * (time.perf_counter() - began))
                    line.append(f"{statistics.median(times):7.3f} ({max(times):6.3f})")
                print(f"{kind}, {limit:4} ends, {name:29} | base {line[0]} | change {line[1]}")
    print("what the table adds to one request's prompt end and finish, ms, median")
    for limit in (256, 1024):
        module.MAX_ENDS, source = limit, random.Random(2)
        engine = Engine(module)
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        # Ends of 250 and 254 tokens, near the most that one keeps.
        for _ in range(limit // 2 + 300):
            engine.serve(engine.request(Text(words(source, 250))), words(source, 5))
        engine.finishes.clear()
        held = tracemalloc.get_traced_memory()[0] - before
        tracemalloc.stop()
        for _ in range(300):
            engine.serve(engine.request(Text(words(source, 250))), words(source, 5))
        print(f"{limit:4} ends | {1000 * statistics.median(engine.finishes):.3f} | "
              f"scheduler memory of the whole engine {held / 2**20:.1f} MiB")
        times = []
        for _ in range(300):
            began = time.perf_counter()
            # The walk of ``_save_to_drive``, which this engine has no drive for.
            [s for s in engine.ends._ends.values() if s.owner == "" and s.keys is None]
            times.append(1000 * (time.perf_counter() - began))
        print(f"{limit:4} ends | walk over all ends that a finish makes with a drive | "
              f"{statistics.median(times):.3f}")


def show_same(module, old, seeds=150):
    """Both versions search the same table for every request: texts with common openings
    and few different words, cut, changed and continued, some with pictures."""
    searches = hits = 0
    for seed in range(seeds):
        source = random.Random(seed)
        module.MAX_ENDS = source.choice((8, 60, 1024))
        engine = Engine(module, source.choice((400, 900, 5000)))
        vocabulary = source.choice((12, 14, 50_000))
        opening = words(source, source.choice((0, 100, 200, 600)), vocabulary)
        known = [(opening + words(source, source.randrange(3, 700), vocabulary), ())]
        for _ in range(120):
            tokens, images = source.choice(known[-20:])
            tokens = tokens[: max(3, len(tokens) - source.choice((0, 0, 1, 2, 3, 4, 5, 9, 140)))]
            kind = source.randrange(5)
            if kind == 0:
                tokens = opening + words(source, source.randrange(3, 300), vocabulary)
                images = ()
                if source.random() < 0.4:
                    at = source.randrange(len(tokens) - 2)
                    name = source.choice(("cat", "dog"))
                    images = (NS(identifier=name, mm_position=NS(offset=at, length=2)),)
            elif kind == 1:
                tokens = list(tokens)
                tokens[source.randrange(len(tokens))] = 3
            elif kind < 4:
                tokens = tokens + words(source, source.choice((1, 2, 30, 129, 300)), vocabulary)
            images = tuple(
                i for i in images if i.mm_position.offset + i.mm_position.length <= len(tokens)
            )
            names = [(i.identifier, i.mm_position.offset) for i in images]
            request = engine.request(Text(tokens, names), images)

            def both(request):
                found = [f(engine.ends, request) for f in (old.SavedEnds.find, module.SavedEnds.find)]
                shown = [
                    f and ([[b.block_id for b in g] for g in f[0]], f[1], f[2], f[3] and id(f[3]))
                    for f in found
                ]
                assert shown[0] == shown[1], (seed, shown)
                return found[1]

            start = engine.serve(request, words(source, source.randrange(2, 60), vocabulary), both)
            searches, hits = searches + 1, hits + (start > 0)
            known.append((request.text.tokens, images))
    print(f"the same hit in {searches} searches, {hits} of them found an end")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("turns", "search", "same"))
    parser.add_argument("--old", help="model/saved_ends.py of the base commit")
    args = parser.parse_args()
    install_stand_ins()
    module = load()
    if args.what == "turns":
        show_turns(module)
    elif not args.old:
        parser.error(f"{args.what} needs --old")
    else:
        {"search": show_search, "same": show_same}[args.what](module, load(args.old))


if __name__ == "__main__":
    main()
