# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A stream keeps getting steps beside a 600K-token-deep prompt, on vLLM's scheduler."""

from __future__ import annotations

from collections import Counter
import functools
import json
from types import SimpleNamespace

import pytest

from .test_prefill_segment_starvation import _OPT_CONFIG, _complete_step

pytestmark = pytest.mark.cpu_test

DEPTH = 600_000
CHUNK = 18432


def _scheduler(monkeypatch, tmp_path, chunk):
    utils = pytest.importorskip("tests.v1.core.utils")
    monkeypatch.setattr(
        utils,
        "SchedulerConfig",
        functools.partial(
            utils.SchedulerConfig,
            align_prefill_chunks=True,
            prefill_yield="short",
            async_scheduling=False,
        ),
    )
    (tmp_path / "config.json").write_text(
        json.dumps(dict(_OPT_CONFIG, max_position_embeddings=1_048_576))
    )
    scheduler = utils.create_scheduler(
        model=str(tmp_path),
        max_num_seqs=16,
        max_num_batched_tokens=chunk + 192,
        long_prefill_token_threshold=chunk,
        max_model_len=1_048_576,
        num_blocks=60_000,
        async_scheduling=False,
        skip_tokenizer_init=True,
    )
    scheduler.sink_rejection = False
    scheduler._prefill_segments_cfg = SimpleNamespace(
        enabled=True,
        min_tokens=4096,
        boundaries=(2, 5, 8, 11, 14, 17, 20),
        max_interleave_steps=1,
    )
    return utils, scheduler


# 2,048 is below min_tokens, so those chunks run whole: only the end of the long
# prompt's turn keeps the stream going.
@pytest.mark.parametrize("chunk", [CHUNK, 2048])
def test_a_stream_runs_at_least_every_other_step(monkeypatch, tmp_path, chunk):
    utils, scheduler = _scheduler(monkeypatch, tmp_path, chunk)
    (stream,) = utils.create_requests(num_requests=1, num_tokens=32, req_ids=["stream"])
    stream.max_tokens = 1000
    scheduler.add_request(stream)
    _complete_step(scheduler, scheduler.schedule())

    (deep,) = utils.create_requests(
        num_requests=1, num_tokens=DEPTH + 80_000, req_ids=["deep"]
    )
    scheduler.add_request(deep)
    for _ in range(40):
        _complete_step(scheduler, scheduler.schedule())
        if deep in scheduler.running and scheduler._paused_prefill is None:
            break
    assert deep.num_computed_tokens > 0
    scheduler.kv_cache_manager.allocate_slots(deep, DEPTH - deep.num_computed_tokens)
    deep.num_computed_tokens = DEPTH

    waited, chunks = 0, Counter()
    for _ in range(400):
        if deep.num_computed_tokens >= DEPTH + 60_000:
            break
        before = scheduler._paused_prefill
        out = scheduler.schedule()
        waited = 0 if "stream" in out.num_scheduled_tokens else waited + 1
        assert waited <= 1
        if "deep" in out.num_scheduled_tokens and before is None:
            chunks[out.num_scheduled_tokens["deep"]] += 1
        _complete_step(scheduler, out)
    assert deep.num_computed_tokens >= DEPTH + 60_000
    assert chunks.most_common(1)[0][0] == chunk
