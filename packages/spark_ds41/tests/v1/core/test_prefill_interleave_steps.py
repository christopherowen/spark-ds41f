# SPDX-License-Identifier: Apache-2.0
"""On eight nodes a paused prompt gives two steps a pause while few requests write.

It gives one beside many, on every other node count, and where the profile says so.
"""

from types import SimpleNamespace

import pytest

from tests.v1.core.test_prefill_pause_only_for_work import (
    MIN_TOKENS,
    PIECES,
    _chat,
    _layers,
    _prompt,
    _Scheduler,
)

pytestmark = pytest.mark.cpu_test

FEW = _Scheduler._PREFILL_FEW_WRITERS


def _scheduler(running, waiting=(), nodes=8, steps=None):
    """As the engine configures it; ``steps`` is the profile's ``max_interleave_steps``."""
    scheduler = _Scheduler(running, waiting)
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=nodes)
    )
    scheduler._prefill_segments_cfg = SimpleNamespace(
        min_tokens=MIN_TOKENS, max_interleave_steps=steps
    )
    return scheduler


def _gaps(ran):
    """Steps between two pieces of the prompt, pause by pause."""
    gaps = [0]
    for piece in ran[1:]:
        if piece == "gap":
            gaps[-1] += 1
        else:
            gaps.append(0)
    return gaps[:-1]


@pytest.mark.parametrize(
    "writers, steps", [(1, 2), (4, 2), (FEW, 2), (FEW + 1, 1), (32, 1)]
)
def test_the_number_of_writers_sets_the_steps_a_pause(writers, steps):
    long = _prompt("long", 54_400)
    chats = [_chat(f"chat{i}") for i in range(writers)]
    ran = _scheduler([long, *chats]).run_chunk(long)
    assert _gaps(ran) == [steps] * (len(PIECES) - 1)
    assert _layers(ran) == list(range(21))


def test_prompts_and_finished_requests_are_no_writers():
    long = _prompt("long", 54_400)
    chats = [_chat(f"chat{i}") for i in range(FEW)]
    others = [_prompt(f"book{i}", 54_400) for i in range(4)]
    done = [_chat(f"done{i}", steps=0) for i in range(4)]
    scheduler = _scheduler([long, *chats, *others, *done])
    assert scheduler._spark_interleave_steps() == 2


def test_the_steps_follow_the_writers_within_one_chunk():
    """One chat of nine ends in the first pause: from the second pause on, two steps."""
    long = _prompt("long", 54_400)
    chats = [_chat(f"chat{i}") for i in range(FEW)]
    ran = _scheduler([long, *chats, _chat("last", steps=1)]).run_chunk(long)
    assert _gaps(ran)[1:] == [2] * (len(PIECES) - 2)
    # Eight chats, and one more arrives in the first pause: one step from there on.
    long = _prompt("long", 54_400)
    chats = [_chat(f"chat{i}") for i in range(FEW)]
    scheduler = _scheduler([long, *chats])

    def arrive(piece):
        if piece == (0, 2):
            scheduler.running.append(_chat("ninth"))

    ran = scheduler.run_chunk(long, arrive)
    assert _gaps(ran) == [1] * (len(PIECES) - 1)
    assert _layers(ran) == list(range(21))


@pytest.mark.parametrize("steps", range(1, 14))
def test_every_layer_runs_once_in_order(steps):
    long = _prompt("long", 54_400)
    ran = _scheduler([long, _chat(steps=steps)]).run_chunk(long)
    assert _layers(ran) == list(range(21))
    assert ran.count("gap") == min(steps, 2 * (len(PIECES) - 1))


def test_the_number_in_the_profile_wins():
    long = _prompt("long", 54_400)
    ran = _scheduler([long, _chat()], steps=1).run_chunk(long)
    assert _gaps(ran) == [1] * (len(PIECES) - 1)


@pytest.mark.parametrize("nodes", [1, 2, 3, 4, 5, 6, 7])
def test_other_node_counts_keep_one_step(nodes):
    long = _prompt("long", 54_400)
    ran = _scheduler([long, _chat()], nodes=nodes).run_chunk(long)
    assert _gaps(ran) == [1] * (len(PIECES) - 1)
