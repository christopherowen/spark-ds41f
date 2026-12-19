# SPDX-License-Identifier: Apache-2.0
"""Run with the 1214 tokenizer files and the selected vLLM on PYTHONPATH."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from transformers import TokenizersBackend

from vllm.entrypoints.openai.chat_completion.api_router import attach_router
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.parser.deepseek_v41 import DeepSeekV41Parser, DeepSeekV41ServingParser
from vllm.parser.engine.registered_adapters import (
    DeepSeekV41ParserReasoningAdapter,
    DeepSeekV41ParserToolAdapter,
)
from vllm.renderers.deepseek_v41 import DeepseekV41Renderer
from vllm.renderers.types import ChatTemplateConfig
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


class ServingParser(DeepSeekV41ServingParser):
    reasoning_parser_cls = DeepSeekV41ParserReasoningAdapter
    tool_parser_cls = DeepSeekV41ParserToolAdapter


@pytest.mark.parametrize("defaults", [None, {"drop_thinking": True}])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["bogus", "auto", None, False, []])
def test_http_rejection(tokenizers, defaults, stream, mode):
    """Use the real router and reject bad modes before any engine access."""
    _, tokenizer = tokenizers
    renderer = DeepseekV41Renderer.__new__(DeepseekV41Renderer)
    renderer.chat_template_config = ChatTemplateConfig(
        default_chat_template_kwargs=defaults
    )
    renderer.tokenizer = tokenizer
    handler = OpenAIServingChat.__new__(OpenAIServingChat)
    handler.renderer = renderer
    handler.has_kv_connector = False
    handler.parser_cls = ServingParser
    handler.model_config = None
    handler.engine_client = SimpleNamespace()
    handler.render_chat_request = AsyncMock(
        side_effect=AssertionError("invalid mode reached prompt rendering")
    )
    app = FastAPI()
    init_exception_handler(app)
    attach_router(app)
    app.state.args = SimpleNamespace(log_error_stack=False)
    app.state.openai_serving_chat = handler
    request = {
        "model": "m",
        "messages": MESSAGES,
        "stream": stream,
        "chat_template_kwargs": {"thinking_mode": mode},
    }
    response = TestClient(app).post("/v1/chat/completions", json=request)
    assert response.status_code == 400, response.text
    assert "thinking_mode" in response.json()["error"]["message"]
    handler.render_chat_request.assert_not_called()


@pytest.mark.parametrize("mode", ["chat", "thinking"])
def test_serving_parser_with_defaults(tokenizers, mode):
    _, tokenizer = tokenizers
    kwargs = {"thinking_mode": mode}
    request = ChatCompletionRequest(
        model="m", messages=MESSAGES, chat_template_kwargs=kwargs
    )
    renderer = DeepseekV41Renderer.__new__(DeepseekV41Renderer)
    renderer.chat_template_config = ChatTemplateConfig(
        default_chat_template_kwargs={
            "thinking_mode": "thinking" if mode == "chat" else "chat"
        }
    )
    params = renderer.resolve_chat_params(request.build_chat_params())
    parser = ServingParser(tokenizer, chat_template_kwargs=params.chat_template_kwargs)
    reply = "work</think>Hola" if mode == "thinking" else "Hola"
    reasoning, content, _ = parser.parse(reply, request)
    assert content == "Hola"
    assert reasoning == ("work" if mode == "thinking" else None)
    assert params.chat_template_kwargs["thinking_mode"] == mode
    assert request.chat_template_kwargs == {"thinking_mode": mode}
