# SPDX-License-Identifier: Apache-2.0
"""The last chunk of a prompt that is alone in the engine takes the rest along."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spark_ds41.cluster_features import (
    ChunkSizes,
    configure_cluster_features,
    get_chunk_sizes,
    make_room_for_long_chunks,
)
from spark_ds41.scheduler.long_chunks import LongChunks, install_in_flight_limit
from tests.v1.core.test_prefill_layer_segments import (
    SEQS,
    _complete_step,
    _FakeSegConfig,
    _make_req,
    _make_scheduler,
)

pytestmark = pytest.mark.cpu_test

USUAL, LONG = 8192, 12288
LAST = 12001  # more than a usual chunk
_SLOTS_GIVE_MEMORY = {"expert_offload": {"global_slots": 5848, "prefill_memory_slots": 563}}
WHOLE = [(0, 2), (2, 8), (8, 14), (14, 20), (20, 40)]


@pytest.fixture
def engine(monkeypatch, tmp_path):
    def build(*, budget: int = LONG + SEQS, **kwargs):
        utils, scheduler = _make_scheduler(
            monkeypatch,
            tmp_path,
            **{
                "seg_cfg": _FakeSegConfig(min_tokens=512, max_tokens=4096),
                "async_scheduling": True,
                "ced_model": True,
                "budget": budget,
                "threshold": USUAL,
                "max_model_len": 65536,
                "num_blocks": 8192,
            }
            | kwargs,
        )
        scheduler.vllm_config.additional_config = _SLOTS_GIVE_MEMORY
        scheduler._long_chunks = LongChunks.for_engine(scheduler.vllm_config)
        return utils, scheduler

    return build


def _add(utils, scheduler, name: str, tokens: int, *, offset: int, max_tokens: int = 8):
    req = _make_req(utils, name, tokens, token_offset=offset)
    req.max_tokens = req.sampling_params.max_tokens = max_tokens
    scheduler.add_request(req)
    return req


def _run_chunk(scheduler, name: str, tokens: int, segments):
    """One long chunk with nobody else there. Returns its last step, whose output is not back."""
    for i, layers in enumerate(segments):
        out = scheduler.schedule()
        assert dict(out.num_scheduled_tokens) == {name: tokens}
        assert out.prefill_layer_segment == layers
        assert out.prefill_segment_final is (i == len(segments) - 1)
    return out


def test_the_sizes_come_from_the_budget_and_the_threshold():
    def sizes(budget, threshold, decodes=48, aligned=True, features=_SLOTS_GIVE_MEMORY):
        return get_chunk_sizes(
            SimpleNamespace(
                max_decode_rows=decodes,
                additional_config=features,
                scheduler_config=SimpleNamespace(
                    max_num_batched_tokens=budget,
                    long_prefill_token_threshold=threshold,
                    align_prefill_chunks=aligned,
                ),
            )
        )

    assert sizes(61488, 32768) == ChunkSizes(32768, 61440, 32816, 61488)
    assert sizes(32816, 32768) == ChunkSizes(32768, 0, 32816, 32816)
    assert sizes(36863, 32768).long == 0
    assert sizes(61488, 32768, features={}) == ChunkSizes(32768, 0, 61488, 61488)
    assert sizes(61488, 0).long == sizes(61488, 32768, aligned=False).long == 0


@pytest.mark.parametrize(
    ("features", "sparks", "threshold", "most"),
    [
        (_SLOTS_GIVE_MEMORY, 1, 32768, 61488),
        (_SLOTS_GIVE_MEMORY, 2, 32768, 32816),  # the slots give memory to usual chunks only
        ({}, 3, 32768, 32816),
        (_SLOTS_GIVE_MEMORY, 1, 0, 32816),
    ],
)
def test_the_step_budget_gets_room_on_one_spark(features, sparks, threshold, most):
    scheduler = SimpleNamespace(
        max_num_batched_tokens=32816,
        max_num_scheduled_tokens=None,
        long_prefill_token_threshold=threshold,
        align_prefill_chunks=True,
    )
    config = SimpleNamespace(
        max_decode_rows=48,
        additional_config=features,
        parallel_config=SimpleNamespace(tensor_parallel_size=sparks),
        scheduler_config=scheduler,
    )
    for _ in range(2):  # a second pass changes nothing
        make_room_for_long_chunks(config)
        assert scheduler.max_num_batched_tokens == most
        assert scheduler.max_num_scheduled_tokens is None  # vLLM takes the budget later
    assert get_chunk_sizes(config).long == (61440 if most == 61488 else 0)


def test_a_buffer_has_the_rows_of_its_chunk():
    sizes = ChunkSizes(32768, 61440, 32816, 61488)
    assert sizes.row_marks() == tuple(32816 + 4096 * i for i in range(8))
    assert ChunkSizes(32768, 0, 32816, 32816).row_marks() == (32816,)


def _steps(scheduler, name: str) -> list[int]:
    """The chunks of a prompt whose steps are each back before the next."""
    chunks = []
    while name in scheduler.requests and scheduler.requests[name].num_output_tokens == 0:
        out = scheduler.schedule()
        if out.prefill_layer_segment is None or out.prefill_segment_final:
            chunks.append(out.num_scheduled_tokens[name])
        _complete_step(scheduler, out)
    return chunks


@pytest.mark.parametrize(
    ("tokens", "chunks"),
    [
        (USUAL, [USUAL]),
        (USUAL + 1, [USUAL + 1]),
        (LONG, [LONG]),
        (LONG + 1, [LONG, 1]),  # too much for one chunk
        (2 * USUAL, [LONG, 2 * USUAL - LONG]),
        (3 * USUAL + 1000, [LONG, LONG, 1000]),
    ],
)
def test_every_solo_chunk_may_use_the_long_budget(engine, tokens, chunks):
    utils, scheduler = engine()
    _add(utils, scheduler, "long", tokens, offset=10)
    assert _steps(scheduler, "long") == chunks


def test_nonfinal_chunks_finish_on_the_row_grid():
    chunks = LongChunks(ChunkSizes(32768, 61440, 32816, 61488))
    chunks.longest = 61440
    for computed, remaining, chunk in (
        (0, 61440, 61440), (0, 61441, 61440), (32768, 28673, 28673), (32768, 32769, 32769),
        (30000, 5000, 5000), (30000, 2768, 2768), (30000, 90000, 60112),
    ):
        assert chunks.chunk(computed, min(remaining, chunks.threshold), 32768) == chunk


def test_a_next_turn_that_passes_a_multiple_is_one_chunk(engine):
    """However few its tokens are, they would run in two passes."""
    utils, scheduler = engine()
    first = _add(utils, scheduler, "first", USUAL - 192, offset=10, max_tokens=1)
    while not first.is_finished():
        _complete_step(scheduler, scheduler.schedule())
    _add(utils, scheduler, "again", USUAL + 1000, offset=10)
    out = scheduler.schedule()
    assert 1000 < out.num_scheduled_tokens["again"] < 2000
    assert out.prefill_layer_segment is None  # few tokens: a step as any other
    _complete_step(scheduler, out)
    assert scheduler.requests["again"].num_output_tokens == 1


def test_long_encoder_chunks_wait_for_their_blocks(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", 2 * LONG + 5000, offset=10)
    for start in (0, LONG):
        out = _run_chunk(scheduler, "long", LONG, [*WHOLE[:3], (14, 21)])
        assert req.num_computed_tokens == start + LONG
        waiting = scheduler.schedule()
        assert waiting.total_num_scheduled_tokens == 0
        _complete_step(scheduler, waiting)
        _complete_step(scheduler, out)
    assert _steps(scheduler, "long") == [5000]
    assert req.num_output_tokens == 1


@pytest.mark.parametrize(
    ("blocks", "room", "tail"),
    [(1400, 4096, [4096, 3616]), (1600, 8192, [7712])],
)
def test_a_long_chunk_waits_for_the_blocks_of_the_one_before(engine, blocks, room, tail):
    # This fixture has no sliding window. Its first 12,288 rows still use
    # 768 pages after completion. With 256 spare, the smaller pool cannot
    # take the 7,712-row remainder in a single pass across the 16K cut.
    utils, scheduler = engine(num_blocks=blocks)
    req = _add(utils, scheduler, "long", 20000, offset=10)
    before = _run_chunk(scheduler, "long", LONG, [*WHOLE[:3], (14, 21)])
    waiting = scheduler.schedule()
    assert waiting.total_num_scheduled_tokens == 0
    _complete_step(scheduler, waiting)
    _complete_step(scheduler, before)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    measured = scheduler._long_chunks._room(scheduler, LONG)
    steps = _steps(scheduler, "long")
    assert (measured, steps) == (room, tail), (blocks, free, measured, steps)
    assert sum(steps) + LONG == 20000
    assert req.num_output_tokens == 1


def test_the_first_token_follows_the_long_chunk(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", LAST, offset=10)
    out = _run_chunk(scheduler, "long", LAST, WHOLE)
    assert not req.is_prefill_chunk
    _complete_step(scheduler, out)
    assert req.num_output_tokens == 1
    while not req.is_finished():
        out = scheduler.schedule()
        assert out.num_scheduled_tokens["long"] == 1
        _complete_step(scheduler, out)


def test_a_finished_prompt_is_reused(engine):
    utils, scheduler = engine()
    first = _add(utils, scheduler, "first", 40000, offset=10, max_tokens=1)
    while not first.is_finished():
        _complete_step(scheduler, scheduler.schedule())
    again = _add(utils, scheduler, "again", 40000, offset=10)
    out = scheduler.schedule()
    assert again.num_computed_tokens >= 40000 - 256
    assert out.num_scheduled_tokens["again"] <= 256


@pytest.mark.parametrize("others", [1, 3])
def test_beside_others_every_chunk_is_a_usual_one(engine, others):
    utils, scheduler = engine()
    for i in range(others):
        _add(utils, scheduler, f"short{i}", 100, offset=50 + i, max_tokens=1000)
    _complete_step(scheduler, scheduler.schedule())
    req = _add(utils, scheduler, "long", 40000, offset=10)
    while req.is_prefill_chunk or not req.num_computed_tokens:
        out = scheduler.schedule()
        assert out.num_scheduled_tokens.get("long", 0) <= USUAL
        assert out.total_num_scheduled_tokens <= USUAL + SEQS
        _complete_step(scheduler, out)


def test_a_short_request_runs_in_the_pauses(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", LAST, offset=10)
    out = scheduler.schedule()
    assert out.prefill_layer_segment == (0, 2)
    short = _add(utils, scheduler, "short", 100, offset=50, max_tokens=1000)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"short": 100}
    _complete_step(scheduler, out)
    assert short.num_output_tokens == 1
    # The chunk goes on with one layer at a time and two decode steps (_FakeSegConfig) in each
    # pause, of which the first had one for the prompt. It is not cut.
    layers, steps = [], 0
    while req.num_computed_tokens == 0:
        out = scheduler.schedule()
        if "long" in out.num_scheduled_tokens:
            assert out.num_scheduled_tokens["long"] == LAST
            layers.append(out.prefill_layer_segment)
        else:
            steps += 1
        _complete_step(scheduler, out)
    assert layers == [(i, i + 1) for i in range(2, 20)] + [(20, 40)]
    assert steps == 2 * (len(layers) - 1) + 1


def test_the_pauses_get_rare_again_when_the_others_are_done(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", LAST, offset=10)
    scheduler.schedule()
    short = _add(utils, scheduler, "short", 100, offset=50, max_tokens=3)
    layers = []
    while req.num_computed_tokens == 0:
        out = scheduler.schedule()
        if "long" in out.num_scheduled_tokens:
            layers.append(out.prefill_layer_segment)
        _complete_step(scheduler, out)
    assert short.is_finished()
    assert layers[0] == (2, 3)
    ends = [end for _, end in layers]
    assert [start for start, _ in layers] == [2, *ends[:-1]]  # every layer once, in order
    assert ends[-4:] == [8, 14, 20, 40]
    assert len(layers) < 10


def test_a_prompt_of_one_usual_chunk_passes_in_a_pause(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", LAST, offset=10)
    assert scheduler.schedule().prefill_layer_segment == (0, 2)
    _add(utils, scheduler, "middle", 5000, offset=50, max_tokens=1)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"middle": 5000}
    assert out.prefill_layer_segment is None
    _complete_step(scheduler, out)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"long": LAST}
    assert out.prefill_layer_segment in ((2, 3), (2, 8))  # by whether the other is finished
    assert req.num_computed_tokens == 0


def test_another_long_prompt_waits_for_the_chunk(engine):
    utils, scheduler = engine()
    _add(utils, scheduler, "long", LAST, offset=10)
    scheduler.schedule()
    _add(utils, scheduler, "other", 40000, offset=50)
    for layers in WHOLE[1:]:
        out = scheduler.schedule()
        assert dict(out.num_scheduled_tokens) == {"long": LAST}
        assert out.prefill_layer_segment == layers
    _complete_step(scheduler, out)
    out = scheduler.schedule()  # two requests: the chunks are usual ones
    assert 0 < out.total_num_scheduled_tokens <= USUAL + SEQS


def test_an_abort_ends_the_chunk(engine):
    from vllm.v1.request import RequestStatus

    utils, scheduler = engine()
    _add(utils, scheduler, "long", LAST, offset=10)
    scheduler.schedule()
    scheduler.finish_requests(["long"], RequestStatus.FINISHED_ABORTED)
    _add(utils, scheduler, "next", LAST, offset=50)
    out = _run_chunk(scheduler, "next", LAST, WHOLE)
    _complete_step(scheduler, out)
    probe = _make_req(utils, "probe", LAST, token_offset=10)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0


def test_a_preempted_chunk_starts_again(engine):
    from vllm.v1.request import RequestStatus

    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", LAST, offset=10)
    scheduler.schedule()
    scheduler.running.remove(req)
    scheduler._preempt_request(req, 0.0)
    assert req.status == RequestStatus.PREEMPTED
    assert scheduler._paused_prefill is None
    _run_chunk(scheduler, "long", LAST, WHOLE)


def test_without_enough_free_blocks_the_chunks_are_usual_ones(engine):
    # The prompt needs 751 blocks. A long chunk leaves 256 spare ones.
    utils, scheduler = engine(num_blocks=900)
    _add(utils, scheduler, "long", LAST, offset=10)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"long": USUAL}
    assert out.prefill_layer_segment is None


def test_a_shape_without_room_keeps_its_scheduler(engine):
    utils, scheduler = engine(budget=USUAL + SEQS)
    assert scheduler._long_chunks is None
    _add(utils, scheduler, "long", 40000, offset=10)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"long": USUAL}
    assert out.prefill_layer_segment is None
    assert scheduler.schedule().num_scheduled_tokens == {"long": USUAL}


@pytest.mark.parametrize(("free", "tokens"), [(12000, 61440), (4400, 32768), (256, 0)])
def test_room_counts_every_group_of_the_cache(free, tokens):
    manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: free),
        coordinator=SimpleNamespace(single_type_managers=[SimpleNamespace(block_size=128)] * 16),
    )
    chunks = LongChunks(ChunkSizes(32768, 61440, 32816, 61488))
    assert chunks._room(SimpleNamespace(kv_cache_manager=manager), 61440) == tokens


@pytest.mark.parametrize("already_expanded", [False, True])
def test_direct_loader_counts_only_one_long_chunk(monkeypatch, already_expanded):
    """No plugin callback in the profile. A child receives the expanded budget."""
    from vllm.config import VllmConfig

    from spark_ds41 import cluster_features

    original = property(
        lambda cfg: cfg.max_concurrent_batches * cfg.scheduler_config.max_num_batched_tokens
    )
    monkeypatch.setattr(VllmConfig, "max_in_flight_tokens", original)
    monkeypatch.setattr(cluster_features, "_CONFIGURED_CHUNK_SIZES", None)
    monkeypatch.setattr(cluster_features, "_ACTIVE_ADDITIONAL_CONFIG", {})
    scheduler = SimpleNamespace(
        max_num_batched_tokens=61498 if already_expanded else 32816,
        max_num_scheduled_tokens=None,
        long_prefill_token_threshold=32768,
        align_prefill_chunks=True,
    )
    config = SimpleNamespace(
        max_decode_rows=58,
        max_concurrent_batches=2,
        additional_config=_SLOTS_GIVE_MEMORY,
        scheduler_config=scheduler,
    )
    if already_expanded:
        assert original.fget(config) == 122996
        configure_cluster_features(config)
    else:
        make_room_for_long_chunks(config)
    assert scheduler.max_num_batched_tokens == 61498
    assert VllmConfig.max_in_flight_tokens.fget(config) == 65652
    config.additional_config = {}
    assert VllmConfig.max_in_flight_tokens.fget(config) == original.fget(config)


def test_one_long_chunk_is_in_flight(engine):
    install_in_flight_limit()
    install_in_flight_limit()  # the config and worker may both install the bound
    _, scheduler = engine()
    config = scheduler.vllm_config
    batches = config.max_concurrent_batches
    assert config.max_in_flight_tokens == max(batches * (USUAL + SEQS), LONG + SEQS)
    _, scheduler = engine(budget=USUAL + SEQS)
    assert scheduler.vllm_config.max_in_flight_tokens == batches * (USUAL + SEQS)
