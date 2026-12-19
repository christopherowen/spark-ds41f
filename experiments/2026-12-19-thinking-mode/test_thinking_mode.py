# SPDX-License-Identifier: Apache-2.0
"""Run with the 1214 tokenizer files and the selected vLLM on PYTHONPATH."""

import os
from pathlib import Path

import pytest
from transformers import TokenizersBackend

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.deepseek_v41 import DeepSeekV41Parser
from vllm.renderers.deepseek_v41 import DeepseekV41Renderer
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer

MESSAGES = [{"role": "user", "content": "Hola"}]


@pytest.fixture(scope="module")
def tokenizers():
    path = Path(os.environ["MODEL_DIR"])
    reference = TokenizersBackend(tokenizer_file=str(path / "tokenizer.json"))
    reference.chat_template = (path / "chat_template.jinja").read_text()
    return reference, get_deepseek_v41_tokenizer(reference)


@pytest.mark.parametrize(
    "kwargs,effort,thinking",
    [
        ({}, None, True),
        ({"thinking": False}, None, False),
        ({"enable_thinking": False}, None, False),
        ({}, "none", False),
        ({"thinking_mode": "chat"}, None, False),
        ({"thinking_mode": "thinking"}, None, True),
        ({"thinking_mode": "chat"}, "high", False),
        ({"thinking_mode": "thinking"}, "none", True),
        ({"thinking_mode": "chat", "thinking": True}, None, False),
        ({"thinking_mode": "thinking", "enable_thinking": False}, None, True),
    ],
)
def test_prompt_and_parser_agree(tokenizers, kwargs, effort, thinking):
    reference, tokenizer = tokenizers
    request = ChatCompletionRequest(
        model="m",
        messages=MESSAGES,
        chat_template_kwargs=kwargs,
        reasoning_effort=effort,
    )
    renderer = DeepseekV41Renderer.__new__(DeepseekV41Renderer)
    renderer.chat_template_config = None
    params = renderer.resolve_chat_params(request.build_chat_params())
    options = params.get_apply_chat_template_kwargs()
    expected = reference.apply_chat_template(
        MESSAGES,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
        **kwargs,
    )
    assert expected.endswith("<think>" if thinking else "</think>")
    assert tokenizer.apply_chat_template(MESSAGES, tokenize=False, **options) == expected
    assert tokenizer.apply_chat_template(MESSAGES, tokenize=True, **options) == (
        reference.encode(expected, add_special_tokens=False)
    )
    parser = DeepSeekV41Parser(
        tokenizer, chat_template_kwargs=params.chat_template_kwargs
    )
    reply = "work</think>Hola" if thinking else "Hola"
    reasoning, content, _ = parser.parse(reply, request)
    assert content == "Hola"
    assert reasoning == ("work" if thinking else None)


def test_chat_mode_streams_plain_content(tokenizers):
    _, tokenizer = tokenizers
    kwargs = {"thinking_mode": "chat"}
    request = ChatCompletionRequest(
        model="m", messages=MESSAGES, chat_template_kwargs=kwargs, stream=True
    )
    parser = DeepSeekV41Parser(tokenizer, chat_template_kwargs=kwargs)
    ids = tokenizer.encode("Hola", add_special_tokens=False)
    content = ""
    for i, token in enumerate(ids):
        delta = parser.parse_delta(
            tokenizer.decode([token]), [token], request, finished=i == len(ids) - 1
        )
        if delta is not None:
            assert not delta.reasoning
            content += delta.content or ""
    assert content == "Hola"
    assert kwargs == {"thinking_mode": "chat"}


@pytest.mark.parametrize("mode", ["auto", "CHAT", "", None, False, [], {}])
def test_invalid_mode(tokenizers, mode):
    _, tokenizer = tokenizers
    kwargs = {"thinking_mode": mode, "thinking": False}
    with pytest.raises(ValueError, match="thinking_mode"):
        tokenizer.apply_chat_template(MESSAGES, **kwargs)
    with pytest.raises(ValueError, match="thinking_mode"):
        DeepSeekV41Parser(tokenizer, chat_template_kwargs=kwargs)
