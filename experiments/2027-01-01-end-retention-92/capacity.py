"""Count retained answers from the published submission orders without loading a model."""

import ast
import json
import random
from collections import OrderedDict
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "2026-12-31-more-saved-ends"
SIZES = (256, 512, 768, 1024, 1152, 1280, 1536, 1664, 2048, 2304, 4096)
CLIENT_SIZES = (
    256, 512, 640, 768, 896, 960, 1024, 1056, 1088, 1120, 1152, 1280,
    1536, 1792, 2048, 2304, 4096,
)


def synthetic_order(people, others, seed):
    """Match the random draws in table.py turns without constructing the tokens."""
    source = random.Random(seed)

    def skip_text(low, high):
        # words() draws from range(10, 50000), rejecting samples >= 49990.
        for _ in range(source.randrange(low, high)):
            while source.getrandbits(16) >= 49990:
                pass

    for _ in range(people):
        skip_text(2000, 8000)
    for turn in range(8):
        line = list(range(people)) + [None] * (people * others)
        source.shuffle(line)
        for who in line:
            skip_text(50, 400)
            if who is None:
                skip_text(200, 1500)
            elif turn:
                skip_text(20, 200)
        yield line


def client_order(args):
    """Match the submission order of chats.py. First-round completions may differ."""
    definitions = ast.parse((SOURCE / "chats.py").read_text()).body
    words = next(
        node.value.func.value.value
        for node in definitions
        if isinstance(node, ast.Assign) and node.targets[0].id == "WORDS"
    )
    vocabulary = range(len(words.split()))
    source = random.Random(args["seed"])
    people = args["people"]

    def skip_text(low, high):
        for _ in range(source.randrange(low, high)):
            source.choice(vocabulary)

    for _ in range(people):
        skip_text(*args["words"])
    for _ in range(args["turns"]):
        line = list(range(people))
        for _ in range(people * args["others"]):
            skip_text(150, 400)
            line.append(None)
        source.shuffle(line)
        yield line


def retained(orders, capacity):
    """Count previous answers still present. A hit makes the answer recent."""
    recent = OrderedDict()
    hits = 0
    for turn, line in enumerate(orders):
        for position, who in enumerate(line):
            if turn and who is not None:
                previous = (turn - 1, who, "answer")
                if previous in recent:
                    hits += 1
                    recent.move_to_end(previous)
            owner = who if who is not None else -1 - position
            for role in ("prompt", "answer"):
                recent[turn, owner, role] = None
                if len(recent) > capacity:
                    recent.popitem(last=False)
    return hits


def main():
    for people, others in ((64, 1), (128, 1), (128, 2), (256, 0), (256, 1)):
        schedules = [list(synthetic_order(people, others, seed)) for seed in range(3)]
        print(people, others, 7 * people, [
            (size, [retained(order, size) for order in schedules]) for size in SIZES
        ])

    summaries = json.loads((SOURCE / "results/chats.json").read_text())
    for name in ("128-1-alone change 2", "64-1-alone change 2", "1-0 change 2"):
        summary = summaries[name]
        order = list(client_order(summary["arguments"]))
        total = summary["later_turns"]
        print(name, total, [(size, retained(order, size)) for size in CLIENT_SIZES])
        upper = 2 * sum(map(len, order))
        print("First full coverage", next(
            size for size in range(1, upper + 1) if retained(order, size) == total
        ))


if __name__ == "__main__":
    main()
