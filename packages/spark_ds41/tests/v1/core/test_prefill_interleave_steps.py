# SPDX-License-Identifier: Apache-2.0
"""On eight nodes a long document gives two steps a pause while few requests write.

A prompt gives one with 32,768 new tokens or fewer, beside many writers, on every other
node count, and where the profile says so.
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
LIMIT = _Scheduler._PREFILL_TWO_STEP_TOKENS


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


def _new_part(name, new, cached=40_000, read=0):
    """A prompt the engine has admitted: ``cached`` tokens found, ``new`` to read."""
    prompt = _prompt(name, cached + new, computed=cached + read)
    prompt.prefill_stats = SimpleNamespace(
        num_prompt_tokens=cached + new, num_computed_tokens=new
    )
    return prompt


@pytest.mark.parametrize("new, steps", [(8_192, 1), (LIMIT, 1), (LIMIT + 1, 2)])
def test_only_a_long_new_part_gives_two_steps(new, steps):
    prompt = _new_part("part", new)
    ran = _scheduler([prompt, _chat()]).run_chunk(prompt)
    assert _gaps(ran) == [steps] * (len(PIECES) - 1)
    assert _layers(ran) == list(range(21))


def test_the_last_chunk_of_a_document_still_gives_two_steps():
    document = _new_part("document", 130_000, cached=0, read=98_304)
    ran = _scheduler([document, _chat()]).run_chunk(document)
    assert _gaps(ran) == [2] * (len(PIECES) - 1)


@pytest.mark.parametrize("hit, steps", [(0, 2), (54_400 - LIMIT, 1)])
def test_a_waiting_prompt_counts_what_the_cache_does_not_hold(hit, steps):
    prompt = _prompt("waiting", 54_400)
    scheduler = _scheduler([_chat()], [prompt])
    scheduler.kv_cache_manager.get_num_cached_tokens = lambda r: hit
    assert scheduler._spark_interleave_steps(prompt) == steps


def test_a_preempted_prompt_counts_what_it_still_has_to_read():
    prompt = _prompt("again", 130_000, computed=100_000)
    prompt.prefill_stats = None
    assert _scheduler([prompt, _chat()])._spark_interleave_steps(prompt) == 1
    prompt.num_computed_tokens = 90_000
    assert _scheduler([prompt, _chat()])._spark_interleave_steps(prompt) == 2


@pytest.mark.parametrize("others, deferred", [((), 2), ((12_000,), 1)])
def test_a_shorter_new_part_beside_a_document_starts_after_one_step(others, deferred):
    document = _new_part("document", 130_000, cached=0)
    parts = [_new_part(f"part{n}", n) for n in others]
    scheduler = _scheduler([document, *parts, _chat()])
    for steps in range(deferred + 1):
        scheduler._prefill_segment_defer_steps = steps
        starts = scheduler._spark_should_force_start_prefill_segment("normal")
        assert starts == (steps == deferred)
