# SPDX-License-Identifier: Apache-2.0
"""A prompt that is alone in the engine runs in chunks of twice the usual length."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spark_ds41.cluster_features import ChunkSizes, get_chunk_sizes
from spark_ds41.scheduler.long_chunks import LongChunks, install_in_flight_limit
from tests.v1.core.test_prefill_layer_segments import (
    SEQS,
    _complete_step,
    _FakeSegConfig,
    _make_req,
    _make_scheduler,
)

pytestmark = pytest.mark.cpu_test

USUAL, LONG = 8192, 16384
CUTS = [(0, 2), (2, 8), (8, 14)]
ENCODER = [*CUTS, (14, 21)]
WHOLE = [*CUTS, (14, 20), (20, 40)]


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
    def sizes(budget, threshold, decodes=48, aligned=True):
        return get_chunk_sizes(
            SimpleNamespace(
                max_decode_rows=decodes,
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
    assert sizes(61488, 0).long == sizes(61488, 32768, aligned=False).long == 0


def test_a_lone_prompt_runs_long_chunks_one_at_a_time(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", 40000, offset=10)
    for start in (0, LONG):
        out = _run_chunk(scheduler, "long", LONG, ENCODER)
        assert req.num_computed_tokens == start + LONG
        # Its KV blocks are free again only when its output is back.
        waiting = scheduler.schedule()
        assert waiting.total_num_scheduled_tokens == 0
        _complete_step(scheduler, waiting)
        _complete_step(scheduler, out)
    # The rest is no longer than a usual chunk, and nobody could use its pauses.
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"long": 40000 - 2 * LONG}
    assert out.prefill_layer_segment is None
    _complete_step(scheduler, out)
    assert req.num_output_tokens == 1
    while not req.is_finished():
        out = scheduler.schedule()
        assert out.num_scheduled_tokens["long"] == 1
        _complete_step(scheduler, out)


def test_a_prompt_that_ends_in_a_long_chunk_gives_its_first_token(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", 12001, offset=10)
    out = _run_chunk(scheduler, "long", 12001, WHOLE)
    assert not req.is_prefill_chunk
    _complete_step(scheduler, out)
    assert req.num_output_tokens == 1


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
    req = _add(utils, scheduler, "long", 40000, offset=10)
    out = scheduler.schedule()
    assert out.prefill_layer_segment == (0, 2)
    short = _add(utils, scheduler, "short", 100, offset=50, max_tokens=1000)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"short": 100}
    _complete_step(scheduler, out)
    assert short.num_output_tokens == 1
    # The chunk goes on after some decode steps, and is not cut.
    layers, steps = [], 0
    while req.num_computed_tokens == 0:
        out = scheduler.schedule()
        if "long" in out.num_scheduled_tokens:
            assert out.num_scheduled_tokens["long"] == LONG
            layers.append(out.prefill_layer_segment)
        else:
            steps += 1
        _complete_step(scheduler, out)
    assert layers == ENCODER[1:]
    assert steps >= 8
    while req.is_prefill_chunk:  # the chunks after it are the ones beside decodes
        out = scheduler.schedule()
        assert out.num_scheduled_tokens.get("long", 0) <= 4096
        _complete_step(scheduler, out)


def test_a_prompt_of_one_usual_chunk_passes_in_a_pause(engine):
    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", 40000, offset=10)
    assert scheduler.schedule().prefill_layer_segment == (0, 2)
    _add(utils, scheduler, "middle", 5000, offset=50, max_tokens=1)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"middle": 5000}
    assert out.prefill_layer_segment is None
    _complete_step(scheduler, out)
    out = scheduler.schedule()
    assert dict(out.num_scheduled_tokens) == {"long": LONG}
    assert out.prefill_layer_segment == (2, 8)
    assert req.num_computed_tokens == 0


def test_another_long_prompt_waits_for_the_chunk(engine):
    utils, scheduler = engine()
    _add(utils, scheduler, "long", 40000, offset=10)
    scheduler.schedule()
    _add(utils, scheduler, "other", 40000, offset=50)
    for layers in ENCODER[1:]:
        out = scheduler.schedule()
        assert dict(out.num_scheduled_tokens) == {"long": LONG}
        assert out.prefill_layer_segment == layers
    _complete_step(scheduler, out)
    out = scheduler.schedule()  # two prompts: the chunks are usual ones again
    assert 0 < out.total_num_scheduled_tokens <= USUAL + SEQS


def test_an_abort_ends_the_chunk(engine):
    from vllm.v1.request import RequestStatus

    utils, scheduler = engine()
    _add(utils, scheduler, "long", 40000, offset=10)
    scheduler.schedule()
    scheduler.finish_requests(["long"], RequestStatus.FINISHED_ABORTED)
    _add(utils, scheduler, "next", 40000, offset=50)
    out = _run_chunk(scheduler, "next", LONG, ENCODER)
    _complete_step(scheduler, out)
    probe = _make_req(utils, "probe", 40000, token_offset=10)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0


def test_a_preempted_chunk_starts_again(engine):
    from vllm.v1.request import RequestStatus

    utils, scheduler = engine()
    req = _add(utils, scheduler, "long", 40000, offset=10)
    scheduler.schedule()
    scheduler.running.remove(req)
    scheduler._preempt_request(req, 0.0)
    assert req.status == RequestStatus.PREEMPTED
    assert scheduler._paused_prefill is None
    _run_chunk(scheduler, "long", LONG, ENCODER)


def test_without_enough_free_blocks_the_chunks_are_usual_ones(engine):
    # 40,000 tokens need 2,500 blocks. A long chunk needs 1,024 and the spare ones.
    utils, scheduler = engine(num_blocks=1200)
    _add(utils, scheduler, "long", 18000, offset=10)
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


def test_room_counts_every_group_of_the_cache():
    manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 12075),
        coordinator=SimpleNamespace(single_type_managers=[SimpleNamespace(block_size=128)] * 16),
    )
    room = LongChunks._room(SimpleNamespace(kv_cache_manager=manager))
    assert room == (12075 - 256) * 8


def test_one_long_chunk_is_in_flight(engine):
    install_in_flight_limit()
    install_in_flight_limit()  # every process registers the plugin, some twice
    _, scheduler = engine()
    config = scheduler.vllm_config
    batches = config.max_concurrent_batches
    assert config.max_in_flight_tokens == max(batches * (USUAL + SEQS), LONG + SEQS)
    _, scheduler = engine(budget=USUAL + SEQS)
    assert scheduler.vllm_config.max_in_flight_tokens == batches * (USUAL + SEQS)
