# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repetition detection sampling-parameter coercion and protocol inheritance seams."""

from vllm.sampling_params import RepetitionDetectionParams, SamplingParams


def test_configured_limits_survive_model_and_protocol_defaults():
    from types import SimpleNamespace

    from vllm.config.model import ModelConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    config = SimpleNamespace(
        generation_config="vllm",
        override_generation_config={
            "repetition_detection": dict(min_count=3, min_pattern_size=5, max_pattern_size=64),
            "thinking_token_budget": 50,
        },
    )
    defaults = ModelConfig.get_diff_sampling_param(config)
    messages = [{"role": "user", "content": "hi"}]
    inherited = ChatCompletionRequest(messages=messages).to_sampling_params(128, defaults)
    assert inherited.repetition_detection.min_count == 3
    assert inherited.thinking_token_budget == 50
    explicit = ChatCompletionRequest(
        messages=messages, thinking_token_budget=0,
        repetition_detection=dict(min_count=4, min_pattern_size=5, max_pattern_size=64),
    ).to_sampling_params(128, defaults)
    assert explicit.thinking_token_budget == 0
    assert explicit.repetition_detection.min_count == 4


def test_messages_repetition_stop_preserves_reason():
    from vllm.entrypoints.anthropic.serving import _to_anthropic_stop_reason as convert

    for reason in (None, "repetition_detected", "repeated_phrase"):
        assert convert("repetition", reason, False, False) == (
            "stop_sequence", reason or "repetition_detected"
        )
    assert convert("length", None, False, False) == ("max_tokens", None)
    assert convert("stop", None, False, False) == ("end_turn", None)


def test_sampling_params_dict_coercion():
    """Test that dict repetition_detection is coerced to RepetitionDetectionParams."""
    params = SamplingParams(
        max_tokens=100,
        repetition_detection={
            "max_pattern_size": 30,
            "min_pattern_size": 5,
            "min_count": 3,
        },
    )
    assert isinstance(params.repetition_detection, RepetitionDetectionParams)
    assert params.repetition_detection.max_pattern_size == 30
    assert params.repetition_detection.min_pattern_size == 5
    assert params.repetition_detection.min_count == 3


def test_protocol_to_sampling_params_inherits_default_repetition_detection():
    """Test that ChatCompletionRequest and ResponsesRequest inherit
    server-default repetition_detection by default."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

    default_sampling_params = {
        "repetition_detection": {
            "max_pattern_size": 64,
            "min_pattern_size": 5,
            "min_count": 3,
        }
    }
    msgs = [{"role": "user", "content": "hi"}]

    for kwargs in (
        {},
        {"thinking": {"type": "disabled"}},
        {"chat_template_kwargs": {"thinking": False}},
        {"reasoning_effort": "none"},
    ):
        req = ChatCompletionRequest(messages=msgs, **kwargs)
        sp = req.to_sampling_params(128, default_sampling_params)
        assert sp.repetition_detection is not None

    for r_kwargs in (
        {},
        {"reasoning": {"effort": "none"}},
        {"chat_template_kwargs": {"thinking": False}},
    ):
        resp = ResponsesRequest(input="hi", **r_kwargs)
        assert (
            resp.to_sampling_params(128, default_sampling_params).repetition_detection
            is not None
        )
