# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler seams for DSpark/DFlash budgeting, adaptive verification, KV xfer cleanup, and grammar padding."""

from types import SimpleNamespace

import pytest

from tests.v1.core.utils import (
    create_requests,
    create_scheduler as _raw_create_scheduler,
)
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus


def create_scheduler(*args, **kwargs):
    default_model = "model" not in kwargs
    if default_model and "long_prefill_token_threshold" not in kwargs:
        budget = kwargs.get("max_num_batched_tokens", 8192)
        kwargs["long_prefill_token_threshold"] = max(64, (budget // 2) & ~63)
    scheduler = _raw_create_scheduler(*args, **kwargs)
    if default_model:
        scheduler.sink_rejection = False
    return scheduler


class _RecordingGrammar:
    """Records what reaches ``validate_tokens`` and raises on a negative id.

    llguidance raises ``OverflowError`` on a negative token id, so this mirrors
    the real failure: the tests below fail on the unpatched scheduler (the -1
    padding reaches ``validate_tokens``) and pass once it is stripped first.
    """

    def __init__(self) -> None:
        self.seen: list[list[int]] = []

    def is_terminated(self) -> bool:
        return False

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        if any(t < 0 for t in tokens):
            raise OverflowError("llguidance rejects negative token ids")
        self.seen.append(list(tokens))
        return tokens


def _decode_ready_request(scheduler):
    """Add one request and advance it out of prefill into decode."""
    request = create_requests(num_requests=1, num_tokens=1)[0]
    scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return request


def _run_spec_verify_steps(scheduler, rounds, num_invalid_per_round=None):
    """Drive prefill + one draft/verify step per round for a single request.

    ``rounds`` is a list of ``(spec_token_ids, output_token_ids)`` -- one verify
    step each. ``num_invalid_per_round`` optionally injects the grammar-invalid
    draft count structured-output decoding would set on the verify output.
    Returns the request.
    """
    [req] = create_requests(num_requests=1, num_tokens=1)
    scheduler.add_request(req)
    rid = req.request_id

    def _mk_output(sampled):
        return ModelRunnerOutput(
            req_ids=[rid],
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    # Prefill: sample one token.
    scheduler.update_from_output(scheduler.schedule(), _mk_output([[0]]))
    for i, (spec, out) in enumerate(rounds):
        scheduler.update_draft_token_ids(DraftTokenIds([rid], [spec]))
        output = scheduler.schedule()
        if num_invalid_per_round is not None and num_invalid_per_round[i]:
            output.num_invalid_spec_tokens = {rid: num_invalid_per_round[i]}
        scheduler.update_from_output(output, _mk_output([out]))
    return req


def test_throttle_prefills_admits_work_when_decode_is_temporarily_ineligible():
    """Prefill runs instead of an empty step while async decode waits for its
    pipeline-parallel scheduling slot.
    """
    scheduler = create_scheduler(max_num_seqs=16, max_num_batched_tokens=8192)

    (decode_req,) = create_requests(num_requests=1, num_tokens=8, req_ids=["decode"])
    scheduler.add_request(decode_req)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["decode"],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    decode_req.next_decode_eligible_step = scheduler.current_step + 2

    (prefill_req,) = create_requests(num_requests=1, num_tokens=8, req_ids=["prefill"])
    scheduler.add_request(prefill_req)
    output = scheduler.schedule(throttle_prefills=True)

    assert "decode" not in output.num_scheduled_tokens
    assert "prefill" in output.num_scheduled_tokens


def test_draft_slots_budgeted_per_scheduled_request(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    base = create_scheduler(
        model=str(tmp_path),
        max_num_seqs=16,
        max_num_batched_tokens=20,
        num_speculative_tokens=4,
        skip_tokenizer_init=True,
    )
    vllm_config = base.vllm_config
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    object.__setattr__(speculative_config, "method", "draft_model")
    vllm_config._set_max_num_scheduled_tokens()
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=base.kv_cache_config,
        structured_output_manager=base.structured_output_manager,
        block_size=base.block_size,
    )
    assert scheduler.max_num_scheduled_tokens == 20
    assert speculative_config.max_num_new_slots_for_drafting == 1

    for request in create_requests(num_requests=2, num_tokens=10):
        scheduler.add_request(request)

    assert scheduler.schedule().num_scheduled_tokens == {"0": 10, "1": 8}


@pytest.mark.parametrize(
    ("num_requests", "num_tokens", "expected"),
    [
        (2, 8, {"0": 8, "1": 8}),
        (5, 1, {"0": 1, "1": 1, "2": 1, "3": 1}),
    ],
)
def test_dspark_uses_separate_draft_input_budget(
    tmp_path, num_requests, num_tokens, expected
):
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    base = create_scheduler(
        model=str(tmp_path),
        max_num_seqs=16,
        max_num_batched_tokens=16,
        num_speculative_tokens=4,
        skip_tokenizer_init=True,
    )
    vllm_config = base.vllm_config
    assert vllm_config.speculative_config is not None
    object.__setattr__(vllm_config.speculative_config, "method", "dspark")
    object.__setattr__(
        vllm_config.speculative_config,
        "draft_model_config",
        SimpleNamespace(hf_config=SimpleNamespace(), architectures=[]),
    )
    vllm_config._set_max_num_scheduled_tokens()
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=base.kv_cache_config,
        structured_output_manager=base.structured_output_manager,
        block_size=base.block_size,
    )

    for request in create_requests(num_requests=num_requests, num_tokens=num_tokens):
        scheduler.add_request(request)

    assert scheduler.schedule().num_scheduled_tokens == expected


@pytest.mark.parametrize(
    ("num_requests", "num_tokens", "expected"),
    [
        (2, 10, {"0": 10, "1": 10}),
        (3, 1, {"0": 1, "1": 1}),
    ],
)
def test_dflash_uses_separate_query_input_budget(
    tmp_path, num_requests, num_tokens, expected
):
    """DFlash target and query forwards share their input buffer sequentially."""
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    base = create_scheduler(
        model=str(tmp_path),
        max_num_seqs=16,
        max_num_batched_tokens=20,
        num_speculative_tokens=7,
        skip_tokenizer_init=True,
    )
    vllm_config = base.vllm_config
    assert vllm_config.speculative_config is not None
    object.__setattr__(vllm_config.speculative_config, "method", "dflash")
    object.__setattr__(
        vllm_config.speculative_config,
        "draft_model_config",
        SimpleNamespace(hf_config=SimpleNamespace(), architectures=[]),
    )
    vllm_config._set_max_num_scheduled_tokens()
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=base.kv_cache_config,
        structured_output_manager=base.structured_output_manager,
        block_size=base.block_size,
    )

    for request in create_requests(num_requests=num_requests, num_tokens=num_tokens):
        scheduler.add_request(request)

    assert scheduler.schedule().num_scheduled_tokens == expected


def test_adaptive_verified_depth_drives_spec_decode_metrics():
    scheduler = create_scheduler(
        num_speculative_tokens=3,
        per_request_spec_decode_metrics="detailed",
    )
    [req] = create_requests(num_requests=1, num_tokens=1)
    scheduler.add_request(req)
    req_id = req.request_id

    def _model_output(sampled, verified=None):
        return ModelRunnerOutput(
            req_ids=[req_id],
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            num_verified_tokens_per_req=verified,
        )

    scheduler.update_from_output(scheduler.schedule(), _model_output([[0]]))
    scheduler.update_draft_token_ids(DraftTokenIds([req_id], [[1, 2, 3]]))
    output = scheduler.schedule()
    engine_core_outputs = scheduler.update_from_output(
        output,
        _model_output([[1, 4]], verified=[2]),
    )

    stats = engine_core_outputs[0].scheduler_stats.spec_decoding_stats
    assert stats is not None
    assert stats.num_drafts == 1
    assert stats.num_draft_tokens == 2
    assert stats.num_accepted_tokens == 1
    assert stats.num_accepted_tokens_per_pos == [1, 0, 0]
    assert stats.num_draft_tokens_per_pos == [1, 1, 0]

    payload = scheduler.requests[req_id].spec_decode_metrics.to_dict()
    assert payload["num_spec_steps"] == 1
    assert payload["num_draft_tokens"] == 2
    assert payload["draft_acceptance_rate"] == 0.5
    assert payload["per_step_drafted"] == [2]
    assert req.num_computed_tokens == 3


def test_per_request_spec_decode_subtracts_invalid_drafts():
    # Grammar-invalidated drafts (num_invalid_spec_tokens, set by structured
    # output) are excluded from the verified count, mirroring the aggregate.
    scheduler = create_scheduler(
        num_speculative_tokens=3,
        per_request_spec_decode_metrics="summary",
    )
    # One verify step: 3 drafted, 1 grammar-invalid, output accepts 2.
    req = _run_spec_verify_steps(
        scheduler,
        [([1, 2, 3], [1, 2, 5])],
        num_invalid_per_round=[1],
    )
    payload = scheduler.requests[req.request_id].spec_decode_metrics.to_dict()
    assert payload["num_draft_tokens"] == 2  # 3 drafted - 1 invalid
    assert payload["num_accepted_draft_tokens"] == 2  # len([1,2,5]) - 1
    assert payload["acceptance_histogram"] == [0, 0, 1, 0]


def test_ignore_late_finished_recving_after_abort_cleanup():
    """A late receive completion must not revive or crash a cleaned request."""
    scheduler = create_scheduler(use_kv_connector=True)

    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    # abort after recv completed but before the scheduler promotes the request
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.finished_recving_kv_req_ids.add(request.request_id)
    scheduler.finish_requests((request.request_id,), RequestStatus.FINISHED_ABORTED)

    assert request.request_id not in scheduler.requests

    # a late worker callback should be ignored rather than crashing
    scheduler_output = scheduler.schedule()
    model_runner_output = ModelRunnerOutput(
        req_ids=[],
        kv_connector_output=KVConnectorOutput(finished_recving={request.request_id}),
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)

    assert request.request_id not in scheduler.requests
    assert not scheduler.finished_recving_kv_req_ids


def test_ignore_late_finished_sending_after_request_cleanup():
    """A late send completion must not crash after request cleanup."""
    scheduler = create_scheduler(use_kv_connector=True)

    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)
    scheduler.finish_requests((request.request_id,), RequestStatus.FINISHED_ABORTED)

    assert request.request_id not in scheduler.requests

    # a stale async send completion should also be ignored
    scheduler_output = scheduler.schedule()
    model_runner_output = ModelRunnerOutput(
        req_ids=[],
        kv_connector_output=KVConnectorOutput(finished_sending={request.request_id}),
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)

    assert request.request_id not in scheduler.requests


def test_same_step_recv_and_send_completion_after_abort():
    """Dual completion frees an aborted request once without crashing."""
    scheduler = create_scheduler(use_kv_connector=True)
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.finish_requests((request.request_id,), RequestStatus.FINISHED_ABORTED)

    assert request.request_id in scheduler.requests

    scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(
            finished_recving={request.request_id},
            finished_sending={request.request_id},
        )
    )

    assert request.request_id not in scheduler.requests
    assert not scheduler.finished_recving_kv_req_ids


@pytest.mark.parametrize("direction", ["finished_recving", "finished_sending"])
def test_unexpected_kv_completion_does_not_free_active_request(direction):
    """An out-of-order completion must not delete an active request."""
    scheduler = create_scheduler(use_kv_connector=True)
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(**{direction: {request.request_id}})
    )

    assert scheduler.requests[request.request_id] is request
    assert not scheduler.finished_recving_kv_req_ids


def test_priority_running_encoder_eviction_before_allocation(monkeypatch):
    scheduler = create_scheduler()
    scheduler.policy = type(scheduler.policy).PRIORITY
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=8192)
    request = create_requests(
        num_requests=1, num_tokens=250,
        mm_positions=[[PlaceholderRange(offset=50, length=100)]],
    )[0]
    request.status = RequestStatus.RUNNING
    scheduler.requests[request.request_id] = request
    scheduler.running.append(request)
    planned = []

    def plan(req, computed, tokens, budget, **kwargs):
        planned.append(req.request_id)
        # A zero-token step reaches the eviction bookkeeping before any
        # successful allocation can initialize a local request_id.
        return [], 0, budget, [], [], [("evicted-image", 1)]

    monkeypatch.setattr(scheduler, "_plan_encoder_inputs", plan)
    output = scheduler.schedule()
    assert planned and set(planned) == {request.request_id}
    assert request.request_id not in output.num_scheduled_tokens


def test_free_encoder_inputs_defers_for_eagle_lookahead():
    """With EAGLE speculative decoding, the encoder input is retained one extra
    position so the drafter's +1 look-ahead mm-embedding gather (which reads one
    position past the target's computed range) still finds it cached."""
    scheduler = create_scheduler()
    if (
        scheduler.encoder_cache_manager is None
        or scheduler.encoder_cache_manager.num_free_slots < 8192
    ):
        scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=8192)
    scheduler.use_eagle = True
    scheduler.num_prefill_lookahead = 1
    mm_positions = [[PlaceholderRange(offset=50, length=100)]]
    request = create_requests(
        num_requests=1,
        num_tokens=250,
        mm_positions=mm_positions,
    )[0]
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    mm_end = 150  # offset + length

    request.num_computed_tokens = mm_end
    scheduler._free_encoder_inputs(request)
    assert manager.get_cached_input_ids(request) == {0}

    request.num_computed_tokens = mm_end + 1
    scheduler._free_encoder_inputs(request)
    assert manager.get_cached_input_ids(request) == set()


def test_update_draft_token_ids_strips_ngram_padding():
    """ngram_gpu pads unfilled draft slots with -1; manager validation must
    strip them before grammar.validate_tokens (which otherwise raises)."""
    scheduler = create_scheduler(num_speculative_tokens=4)
    request = _decode_ready_request(scheduler)

    grammar = _RecordingGrammar()
    request.structured_output_request = SimpleNamespace(
        grammar=grammar, reasoning_ended=True
    )

    scheduler.update_draft_token_ids(
        DraftTokenIds([request.request_id], [[10, 11, -1, -1]])
    )

    assert grammar.seen == [[10, 11]]
    assert request.spec_token_ids == [10, 11]


def test_update_draft_token_ids_in_output_strips_padding():
    """Same guard on the output path; the -1 pad-back for the rejected count
    is preserved (only the input to manager validation is stripped)."""
    scheduler = create_scheduler(num_speculative_tokens=4)
    request = _decode_ready_request(scheduler)

    grammar = _RecordingGrammar()
    request.structured_output_request = SimpleNamespace(
        grammar=grammar, reasoning_ended=True
    )

    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens={request.request_id: [0, 0, 0, 0]}
    )
    scheduler.update_draft_token_ids_in_output(
        DraftTokenIds([request.request_id], [[10, 11, -1, -1]]),
        scheduler_output,
    )

    # The grammar only saw the stripped prefix, never a -1.
    assert grammar.seen == [[10, 11]]
    # Two drafts were rejected (4 scheduled - 2 valid), padded back with -1.
    assert scheduler_output.scheduled_spec_decode_tokens[request.request_id] == [
        10,
        11,
        -1,
        -1,
    ]
    assert scheduler_output.num_invalid_spec_tokens == {request.request_id: 2}


def test_pp_async_balances_decode_microbatches(monkeypatch):
    """Under PP>1 + async scheduling, cap per-step running decodes at
    ceil(decode_running / pp_size) so concurrent requests split evenly
    across pipeline stages instead of piling into one microbatch."""
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "device_count", lambda: 2)
    scheduler = create_scheduler(
        async_scheduling=True,
        pipeline_parallel_size=2,
        max_num_seqs=8,
    )
    reqs = create_requests(num_requests=2, num_tokens=4)
    for req in reqs:
        req.num_computed_tokens = 4
        req.append_output_token_ids(1)
        req.status = RequestStatus.RUNNING
        scheduler.running.append(req)
        scheduler.requests[req.request_id] = req
        blocks = scheduler.kv_cache_manager.allocate_slots(req, 4)
        assert blocks is not None

    out0 = scheduler.schedule()
    out1 = scheduler.schedule()
    assert len(out0.scheduled_cached_reqs.req_ids) == 1
    assert len(out1.scheduled_cached_reqs.req_ids) == 1
    assert out0.scheduled_cached_reqs.req_ids[0] != out1.scheduled_cached_reqs.req_ids[0]
