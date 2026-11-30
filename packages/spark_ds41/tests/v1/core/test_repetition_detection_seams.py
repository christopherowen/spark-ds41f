# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repetition detection sampling-parameter coercion and protocol inheritance seams."""

from vllm.sampling_params import RepetitionDetectionParams, SamplingParams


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
