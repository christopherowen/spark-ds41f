# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Entrypoint, CLI, config, detokenizer, and quantization discovery seam tests."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from unittest.mock import MagicMock, patch

import pytest
from transformers import PretrainedConfig

from vllm.config.model import ModelConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

# ---------------------------------------------------------------------------
# 1. Anthropic inline system mode detection, conversion, and tool_reference
# ---------------------------------------------------------------------------

Q35_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if message.role == 'system' %}"
    "{%- if not loop.first %}"
    "{{- raise_exception('System message must be at the beginning.') }}"
    "{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}"
)

LLAMA2_ALTERNATING_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if (message.role == 'user') != (loop.index0 % 2 == 0) %}"
    "{{- raise_exception('Conversation roles must alternate') }}"
    "{%- endif %}"
    "{%- endfor %}"
)


def _make_anthropic_request(messages: list[dict], **kwargs) -> AnthropicMessagesRequest:
    return AnthropicMessagesRequest(
        model="test-model",
        max_tokens=128,
        messages=messages,
        **kwargs,
    )


class _ProbeTokenizer:
    """Tokenizer that encodes messages in code, like deepseek_v41."""

    def __init__(self, *, system_anywhere: bool) -> None:
        self.system_anywhere = system_anywhere

    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        for index, message in enumerate(messages):
            if message["role"] == "system" and index and not self.system_anywhere:
                raise ValueError("System message must be at the beginning.")
        return "".join(message["content"] for message in messages)


class TestDetectInlineSystemMode:
    """How the served template takes mid-conversation system messages."""

    def test_system_first_template_keeps_the_text_in_place_as_user(self):
        """Qwen-style templates reject a later system message but accept
        consecutive user messages."""
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert (
            AnthropicServingMessages.detect_inline_system_mode(Q35_TEMPLATE)
            is InlineSystemMode.AS_USER
        )

    def test_unrestricted_template_keeps_system_in_place(self):
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert (
            AnthropicServingMessages.detect_inline_system_mode(
                "{%- for message in messages %}"
                "{{- message.role }}: {{ message.content }}\n"
                "{%- endfor %}"
            )
            is InlineSystemMode.KEEP
        )

    def test_alternating_template_merges(self):
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert (
            AnthropicServingMessages.detect_inline_system_mode(
                LLAMA2_ALTERNATING_TEMPLATE
            )
            is InlineSystemMode.MERGE
        )

    def test_tokenizer_template_is_probed_without_chat_template(self):
        """Without --chat-template the served tokenizer decides; before, every
        such model (deepseek_v41 among them) had its inline system messages
        merged into the leading block, which invalidated the cached prefix."""
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert (
            AnthropicServingMessages.detect_inline_system_mode(
                None, _ProbeTokenizer(system_anywhere=True)
            )
            is InlineSystemMode.KEEP
        )
        assert (
            AnthropicServingMessages.detect_inline_system_mode(
                None, _ProbeTokenizer(system_anywhere=False)
            )
            is InlineSystemMode.AS_USER
        )

    def test_declared_format_without_inline_system_keeps_the_text_as_user(self):
        """DeepSeek V4 renders a later system message as unmarked text, so
        its tokenizer declares that its format has none."""
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        tokenizer = _ProbeTokenizer(system_anywhere=True)
        tokenizer.supports_inline_system_messages = False  # type: ignore[attr-defined]
        assert (
            AnthropicServingMessages.detect_inline_system_mode(None, tokenizer)
            is InlineSystemMode.AS_USER
        )

    def test_nothing_to_render_merges(self):
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert (
            AnthropicServingMessages.detect_inline_system_mode(None)
            is InlineSystemMode.MERGE
        )


class TestInlineSystemConversion:
    """Each mode places a mid-conversation system message differently."""

    @staticmethod
    def _roles_and_contents(mode) -> list[tuple[str, str]]:
        request = _make_anthropic_request(
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "answer"},
                {"role": "system", "content": "reminder"},
                {"role": "user", "content": "second"},
            ],
            system="base",
        )
        chat = AnthropicServingMessages.to_chat_completion_request(
            request, inline_system=mode
        )
        return [(m["role"], m["content"]) for m in chat.messages]

    def test_keep_leaves_the_system_message_in_place(self):
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert self._roles_and_contents(InlineSystemMode.KEEP) == [
            ("system", "base"),
            ("user", "first"),
            ("assistant", "answer"),
            ("system", "reminder"),
            ("user", "second"),
        ]

    def test_as_user_leaves_the_text_in_place(self):
        """The earlier turns stay byte-identical, so their cached prefix
        remains valid when a new reminder arrives."""
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert self._roles_and_contents(InlineSystemMode.AS_USER) == [
            ("system", "base"),
            ("user", "first"),
            ("assistant", "answer"),
            ("user", "reminder"),
            ("user", "second"),
        ]

    def test_merge_moves_the_text_into_the_leading_system_message(self):
        from vllm.entrypoints.anthropic.serving import InlineSystemMode

        assert self._roles_and_contents(InlineSystemMode.MERGE) == [
            ("system", "basereminder"),
            ("user", "first"),
            ("assistant", "answer"),
            ("user", "second"),
        ]


class TestDeferredToolReference:
    def test_tool_result_with_tool_reference_keeps_single_tool_message(self):
        tools = [
            {
                "name": "tool_search",
                "description": "Search deferred tools",
                "input_schema": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            },
            {
                "name": "db_query",
                "description": "Execute SQL",
                "input_schema": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                },
                "defer_loading": True,
            },
        ]
        request = _make_anthropic_request(
            [
                {"role": "user", "content": "Query users table."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_s1",
                            "name": "tool_search",
                            "input": {"q": "sql"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_s1",
                            "content": [
                                {"type": "text", "text": "Matched:"},
                                {"type": "tool_reference", "tool_name": "db_query"},
                            ],
                        }
                    ],
                },
            ],
            tools=tools,
        )
        converted = AnthropicServingMessages.to_chat_completion_request(request)
        tool_msgs = [m for m in converted.messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_s1"
        assert tool_msgs[0]["content"] == [
            {"type": "tool_reference", "name": "db_query"},
            {"type": "text", "text": "Matched:"},
        ]
        assert converted.tools is not None
        assert converted.tools[1].function.defer_loading is True

        # Rendering through DeepSeek V4.1 keeps deferred tools out of system
        # preamble and injects their schema inline inside <tool_result>.
        from tests.tokenizers_.test_deepseek_v4 import FakeHfTokenizer
        from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer

        prompt = get_deepseek_v41_tokenizer(FakeHfTokenizer()).apply_chat_template(
            converted.messages,
            tools=[t.model_dump(exclude_none=True) for t in converted.tools],
            tokenize=False,
            thinking=False,
        )
        sys_section, _, rest = prompt.partition("<｜User｜>")
        assert "tool_search" in sys_section
        assert "db_query" not in sys_section
        assert "<tool_schema>" in rest
        assert '"name": "db_query"' in rest
        assert "Matched:" in rest


# ---------------------------------------------------------------------------
# 2. ChatCompletionThinkingParam (DeepSeek API top-level thinking switch)
# ---------------------------------------------------------------------------


def _build_chat_request(**kwargs) -> ChatCompletionRequest:
    defaults = dict(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
    )
    defaults.update(kwargs)
    return ChatCompletionRequest(**defaults)


class TestChatCompletionThinkingParam:
    """Chat Completions: the DeepSeek API's top-level thinking switch."""

    @pytest.mark.parametrize("kind, enabled", [("enabled", True), ("disabled", False)])
    def test_type_sets_both_template_switches(self, kind, enabled):
        request = _build_chat_request(thinking={"type": kind})
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["thinking"] is enabled
        assert params.chat_template_kwargs["enable_thinking"] is enabled

    def test_disabled_wins_over_reasoning_effort(self):
        request = _build_chat_request(
            thinking={"type": "disabled"}, reasoning_effort="high"
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs["thinking"] is False
        assert params.chat_template_kwargs["enable_thinking"] is False

    @pytest.mark.parametrize("key", ["thinking", "enable_thinking"])
    def test_explicit_template_kwargs_win(self, key):
        request = _build_chat_request(
            thinking={"type": "disabled"}, chat_template_kwargs={key: True}
        )
        params = request.build_chat_params(None, "auto")
        assert params.chat_template_kwargs[key] is True
        other = "enable_thinking" if key == "thinking" else "thinking"
        assert other not in params.chat_template_kwargs

    def test_absent_injects_nothing(self):
        params = _build_chat_request().build_chat_params(None, "auto")
        assert "thinking" not in params.chat_template_kwargs

    def test_unknown_type_is_rejected(self):
        with pytest.raises(ValueError):
            _build_chat_request(thinking={"type": "maybe"})


# ---------------------------------------------------------------------------
# 3. Headless single-rank follower inline worker execution
# ---------------------------------------------------------------------------


def _make_follower_vllm_config():
    parallel_config = MagicMock()
    parallel_config.world_size = 3
    parallel_config.nnodes_within_dp = 3
    parallel_config.local_world_size = 1
    parallel_config.node_rank = 1
    parallel_config.node_rank_within_dp = 1
    parallel_config.tensor_parallel_size = 3
    parallel_config.pipeline_parallel_size = 1
    parallel_config.prefill_context_parallel_size = 1
    parallel_config.data_parallel_size_local = 1
    parallel_config.numa_bind = False
    parallel_config.assigned_physical_gpu_ids = None
    parallel_config.enable_expert_parallel = False
    vllm_config = MagicMock()
    vllm_config.parallel_config = parallel_config
    vllm_config.kv_transfer_config = None
    vllm_config.ec_transfer_config = None
    return vllm_config


def test_headless_single_rank_follower_runs_worker_inline():
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    vllm_config = _make_follower_vllm_config()

    with (
        patch(
            "vllm.v1.executor.multiproc_executor.set_multiprocessing_worker_envs"
        ) as set_worker_envs,
        patch(
            "vllm.v1.executor.multiproc_executor.set_torch_threads_for_runtime"
        ) as set_runtime_threads,
        patch(
            "vllm.v1.executor.multiproc_executor.WorkerProc.make_worker_process"
        ) as make_worker_process,
        patch(
            "vllm.v1.executor.multiproc_executor.WorkerProc.worker_main"
        ) as worker_main,
        patch(
            "vllm.v1.executor.multiproc_executor.current_platform.is_cpu",
            return_value=False,
        ),
    ):
        executor = MultiprocExecutor(vllm_config, monitor_workers=False)
        try:
            set_worker_envs.assert_called_once_with(1)
            set_runtime_threads.assert_not_called()
            make_worker_process.assert_not_called()
            assert executor.workers == []
            assert executor._inline_worker_kwargs is not None
            assert executor._inline_worker_kwargs["rank"] == 1
            assert executor._inline_worker_kwargs["local_rank"] == 0
            assert executor._inline_worker_kwargs["ready_pipe"] is None
            assert executor._inline_worker_kwargs["death_pipe"] is None

            executor.start_worker_monitor(inline=True)
            worker_main.assert_called_once()
            assert executor._inline_worker_kwargs is None
        finally:
            executor.shutdown()


def test_headless_leader_or_multi_rank_uses_subprocess():
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    vllm_config = _make_follower_vllm_config()
    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.monitor_workers = False
    executor.vllm_config = vllm_config
    executor.parallel_config = vllm_config.parallel_config
    executor.local_world_size = 1

    with patch(
        "vllm.v1.executor.multiproc_executor.current_platform.is_cpu",
        return_value=False,
    ):
        assert executor._use_inline_headless_worker() is True
        executor.local_world_size = 2
        assert executor._use_inline_headless_worker() is False
        executor.local_world_size = 1
        executor.parallel_config.node_rank_within_dp = 0
        assert executor._use_inline_headless_worker() is False


def test_inline_worker_main_runs_without_pipes_and_propagates_failure():
    from vllm.v1.executor.multiproc_executor import WorkerProc

    vllm_config = _make_follower_vllm_config()
    fake_worker = MagicMock()
    fake_worker.rank = 1
    fake_worker.rpc_broadcast_mq = MagicMock()
    fake_worker.worker_response_mq = MagicMock()

    with (
        patch(
            "vllm.v1.executor.multiproc_executor.WorkerProc",
            return_value=fake_worker,
        ),
        patch("vllm.v1.executor.multiproc_executor.set_worker_net_device"),
        patch("vllm.v1.executor.multiproc_executor.maybe_init_worker_tracer"),
        patch("vllm.v1.executor.multiproc_executor._trim_host_heap") as trim_heap,
    ):
        WorkerProc.worker_main(
            vllm_config=vllm_config,
            local_rank=0,
            rank=1,
            distributed_init_method="tcp://127.0.0.1:29500",
            input_shm_handle=None,
            ready_pipe=None,
            death_pipe=None,
            shared_worker_lock=MagicMock(),
            is_driver_worker=False,
            inherited_fds=[],
        )
        trim_heap.assert_called_once()
        fake_worker.rpc_broadcast_mq.wait_until_ready.assert_called_once()
        fake_worker.worker_response_mq.wait_until_ready.assert_called_once()
        fake_worker.worker_busy_loop.assert_called_once()
        fake_worker.shutdown.assert_called_once()

        fake_worker.reset_mock()
        fake_worker.worker_busy_loop.side_effect = RuntimeError("rpc loop failed")
        with pytest.raises(RuntimeError, match="rpc loop failed"):
            WorkerProc.worker_main(
                vllm_config=vllm_config,
                local_rank=0,
                rank=1,
                distributed_init_method="tcp://127.0.0.1:29500",
                input_shm_handle=None,
                ready_pipe=None,
                death_pipe=None,
                shared_worker_lock=MagicMock(),
                is_driver_worker=False,
                inherited_fds=[],
            )
        fake_worker.shutdown.assert_called_once()


# ---------------------------------------------------------------------------
# 4. MultiModalConfig / ModelConfig mm_prefix_lm registry laziness
# ---------------------------------------------------------------------------


def _make_mm_prefix_model_config(*, language_model_only: bool = False) -> ModelConfig:
    model_config = MagicMock(spec=ModelConfig)
    model_config.is_multimodal_model = True
    model_config.runner_type = "generate"
    model_config._supports_multimodal_inputs_cache = None
    model_config.multimodal_config = MultiModalConfig(
        language_model_only=language_model_only
    )
    model_config.get_multimodal_config = lambda: model_config.multimodal_config
    model_config._supports_multimodal_inputs = (
        ModelConfig._supports_multimodal_inputs.__get__(model_config, ModelConfig)
    )
    model_config._cached_supports_multimodal_inputs = (
        ModelConfig._cached_supports_multimodal_inputs.__get__(
            model_config, ModelConfig
        )
    )
    model_config._supports_multimodal_for_mm_prefix = (
        ModelConfig._supports_multimodal_for_mm_prefix.__get__(
            model_config, ModelConfig
        )
    )
    return model_config


@pytest.mark.parametrize("supports_mm", [True, False])
def test_supports_multimodal_for_mm_prefix_uses_registry(supports_mm: bool):
    model_config = _make_mm_prefix_model_config()
    fake_info = MagicMock()
    fake_info.supported_mm_limits = {"image": 1} if supports_mm else {}

    def _get_info(cfg):
        assert cfg is model_config
        if not supports_mm:
            raise ValueError("no registered multimodal processor")
        return fake_info

    with patch(
        "vllm.multimodal.MULTIMODAL_REGISTRY.get_processing_info",
        side_effect=_get_info,
    ) as mocked:
        assert model_config._supports_multimodal_for_mm_prefix() is supports_mm
        mocked.assert_called_once_with(model_config)

    # Sticky cache — registry must not be consulted again.
    with patch(
        "vllm.multimodal.MULTIMODAL_REGISTRY.get_processing_info",
        side_effect=AssertionError("should use cache"),
    ):
        assert model_config._supports_multimodal_for_mm_prefix() is supports_mm


def test_get_model_arch_config_skips_registry_when_not_mm_prefix_lm():
    """Models with is_mm_prefix_lm=False must not eagerly query the MM registry."""
    model_config = _make_mm_prefix_model_config()
    model_config.is_multimodal_model = False
    hf_config = PretrainedConfig(
        model_type="deepseek_v4",
        architectures=["DeepseekV41ForCausalLM"],
        hidden_size=5120,
        num_hidden_layers=42,
        num_attention_heads=64,
        num_key_value_heads=64,
        vocab_size=129280,
        head_dim=128,
        kv_lora_rank=512,
    )
    model_config.hf_config = hf_config
    model_config.hf_text_config = hf_config
    model_config.revision = None
    model_config.get_model_arch_config = ModelConfig.get_model_arch_config.__get__(
        model_config, ModelConfig
    )
    with patch(
        "vllm.multimodal.MULTIMODAL_REGISTRY.get_processing_info",
        side_effect=AssertionError("must not query registry when not mm_prefix_lm"),
    ):
        arch_config = model_config.get_model_arch_config()
    assert arch_config.is_mm_prefix_lm is False


# ---------------------------------------------------------------------------
# 5. Detokenizer bounded prompt suffix priming & UTF-8 boundary alignment
# ---------------------------------------------------------------------------


class _FakeByteTokenizer:
    def __init__(self, mapping: dict[int, bytes], special_ids: set[int] | None = None):
        self.mapping = mapping
        self.special_ids = special_ids or set()

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        kept = [
            self.mapping[i]
            for i in ids
            if not (skip_special_tokens and i in self.special_ids)
        ]
        if len(ids) == 1 and kept and (kept[0][0] & 0xC0) == 0x80:
            # Like HF ByteFallback/ByteLevel: a bare continuation byte produces no text.
            return ""
        return b"".join(kept).decode("utf-8", errors="replace")


def test_prompt_suffix_to_prime_bounds_and_utf8_alignment():
    from vllm.tokenizers.detokenizer_utils import (
        INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET,
    )
    from vllm.v1.engine.detokenizer import (
        _MAX_SEED_WINDOW,
        get_decode_stream_seed,
    )

    # Token 10 is ASCII "x"; tokens 20, 21, 22 form 3-byte UTF-8 "€" (e2 82 ac);
    # token 99 is a special token.
    tok = _FakeByteTokenizer(
        {10: b"x", 20: b"\xe2", 21: b"\x82", 22: b"\xac", 99: b""},
        special_ids={99},
    )

    short_prompt = [10] * INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET
    assert get_decode_stream_seed(tok, short_prompt, True) == short_prompt

    long_ascii = [10] * 100
    primed = get_decode_stream_seed(tok, long_ascii, True)
    assert primed is not None and len(primed) == INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET

    # Place a 3-token UTF-8 character across the boundary so walking back skips
    # continuation bytes 22, 21 and includes lead byte 20 cleanly.
    split_boundary = (
        [10] * 50
        + [20, 21, 22]
        + [10] * (INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET - 1)
    )
    primed_aligned = get_decode_stream_seed(tok, split_boundary, True)
    assert primed_aligned == split_boundary[
        -(INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET + 2) :
    ]
    assert "\ufffd" not in tok.decode(primed_aligned, True)

    # Trailing skipped special tokens within _MAX_SEED_WINDOW still find text tokens.
    special_tail = [10] * 50 + [99] * 24
    primed_special = get_decode_stream_seed(tok, special_tail, True)
    assert primed_special is not None
    assert len(primed_special) == INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET + 24

    # Beyond _MAX_SEED_WINDOW skipped tokens, fall back to full prompt_token_ids.
    huge_special_tail = [10] * 10 + [99] * (_MAX_SEED_WINDOW + 5)
    assert get_decode_stream_seed(tok, huge_special_tail, True) == huge_special_tail

    # If the prompt itself ends mid-codepoint, fall back to full prompt_token_ids.
    incomplete_end = [10] * 50 + [20, 21]
    assert get_decode_stream_seed(tok, incomplete_end, True) == incomplete_end


# ---------------------------------------------------------------------------
# 6. Quantization config discovery without importing optional model kernels
# ---------------------------------------------------------------------------


def test_quantization_discovery_does_not_require_optional_model_kernels():
    """Config discovery must not import model-specific native implementations."""
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys
        from unittest.mock import Mock

        class RejectOptionalKernels(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith((
                    "spark_ds41.tilelang",
                    "vllm.models.deepseek_v4_1.tilelang",
                    "vllm.models.deepseek_v41.nvidia.tilelang",
                )):
                    raise ModuleNotFoundError("optional model kernels unavailable")
                return None

        sys.meta_path.insert(0, RejectOptionalKernels())
        import spark_ds41.plugin
        spark_ds41.plugin.register()
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.quantization import get_quantization_config
        import torch

        for method, expected_class in {
            "fp8": "Fp8Config",
            "modelopt_fp4": "ModelOptNvFp4Config",
            "modelopt_mixed": "ModelOptMixedPrecisionConfig",
            "modelopt_mxfp8": "ModelOptMxFp8Config",
            "deepseek_v4_fp8": "DeepseekV4FP8Config",
            "deepseek_v41_fp8": "DeepseekV41FP8Config",
        }.items():
            config = get_quantization_config(method)
            assert config.__name__ == expected_class

        config = get_quantization_config("deepseek_v41_fp8")()
        assert config.get_quant_method(torch.nn.Identity(), "experts") is None
        try:
            config.get_quant_method(Mock(spec=LinearBase), "projection")
        except ModuleNotFoundError as error:
            assert "optional model kernels unavailable" in str(error)
        else:
            raise AssertionError("Native dispatch must not hide a missing backend")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
