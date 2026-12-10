# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import (
    DeviceConfig,
    SchedulerConfig,
    StructuredOutputsConfig,
    VllmConfig,
)
from vllm.config.model import ModelConfig
from vllm.config.speculative import CopyDraftsConfig, SpeculativeConfig
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager


def _manager_with_request(
    num_speculative_tokens: int | None, copy_max_drafts: int | None
) -> tuple[VllmConfig, StructuredOutputManager, Request]:
    spec_config = (
        None
        if num_speculative_tokens is None
        else SpeculativeConfig(
            model="[ngram]",
            num_speculative_tokens=num_speculative_tokens,
        )
    )
    vllm_config = VllmConfig(
        model_config=ModelConfig(tokenizer="gpt2"),
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_model_len=1024,
            is_encoder_decoder=False,
        ),
        structured_outputs_config=StructuredOutputsConfig(backend="xgrammar"),
        speculative_config=spec_config,
    )
    if (
        vllm_config.speculative_config is not None
        and copy_max_drafts is not None
    ):
        # Assign after VllmConfig.__post_init__ so CPU-only test config keeps CopyDraftsConfig.
        vllm_config.speculative_config.copy_drafts = CopyDraftsConfig(
            max_drafts=copy_max_drafts
        )

    manager = StructuredOutputManager(vllm_config)
    backend = MagicMock()
    backend.allocate_token_bitmask.side_effect = lambda n: torch.zeros(
        (n, 4), dtype=torch.int32
    )
    backend.vocab_size = 128
    manager.backend = backend

    grammar = MagicMock()
    grammar.is_terminated.return_value = False
    structured_req = MagicMock()
    structured_req._check_grammar_completion.return_value = True
    structured_req.grammar = grammar
    structured_req.reasoning_ended = True

    request = Request(
        request_id="req-copy-draft",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(
            structured_outputs=StructuredOutputsParams(json='{"type": "object"}')
        ),
        pooling_params=None,
    )
    request.structured_output_request = structured_req
    return vllm_config, manager, request


@pytest.mark.parametrize(
    ("num_speculative_tokens", "copy_max_drafts", "expected_rows"),
    [
        (5, 16, 16 * (1 + 16)),
        (5, None, 16 * (1 + 5)),
        (8, 4, 16 * (1 + 8)),
        (None, None, 16),
    ],
)
def test_grammar_bitmask_sizes_for_verification_tokens(
    num_speculative_tokens: int | None,
    copy_max_drafts: int | None,
    expected_rows: int,
) -> None:
    """Copy-drafting can verify more tokens than num_speculative_tokens."""
    _, manager, request = _manager_with_request(num_speculative_tokens, copy_max_drafts)

    import vllm.v1.structured_output as so_mod

    alloc_calls: list[int] = []
    orig_alloc = so_mod.allocate_token_bitmask

    def tracked_alloc(rows: int, vocab: int):
        alloc_calls.append(rows)
        return orig_alloc(rows, vocab)

    so_mod.allocate_token_bitmask = tracked_alloc
    try:
        bitmask = manager.grammar_bitmask(
            requests={request.request_id: request},
            structured_output_request_ids=[request.request_id],
            scheduled_spec_decode_tokens={request.request_id: []},
        )
    finally:
        so_mod.allocate_token_bitmask = orig_alloc
    assert bitmask is not None
    assert alloc_calls == [expected_rows]


@pytest.mark.parametrize(
    ("num_speculative_tokens", "copy_max_drafts", "stride"),
    [
        (5, 31, 32),
        (5, 16, 17),
        (5, None, 6),
        (None, None, 1),
    ],
)
def test_scheduler_grammar_block_is_the_shared_stride(
    num_speculative_tokens: int | None,
    copy_max_drafts: int | None,
    stride: int,
) -> None:
    """A request finishing its prefill gets one block of
    VllmConfig.grammar_bitmask_stride rows: every position a step can verify,
    copy drafts included, and the bonus token.

    The V2 GPU worker maps logits onto these blocks. When it took its stride
    from decode_query_len (num_spec_tokens_for_verification + 1 = 6) while
    copy drafts verified up to 31 positions, it mapped one row against the
    scheduler's 32, and apply_grammar_bitmask's num_masks == len(mapping)
    assertion stopped every rank (candidate-82-r9 under RealMark RIPAL,
    2026-12-10)."""
    vllm_config, manager, request = _manager_with_request(
        num_speculative_tokens, copy_max_drafts
    )
    assert vllm_config.grammar_bitmask_stride == stride

    bitmask = manager.grammar_bitmask(
        requests={request.request_id: request},
        structured_output_request_ids=[request.request_id],
        scheduled_spec_decode_tokens={request.request_id: []},
    )
    assert bitmask is not None and bitmask.shape[0] == stride


def test_scheduler_and_gpu_worker_read_one_grammar_stride() -> None:
    """The scheduler's bitmask and the GPU worker's mapping take the same
    stride (read from source: importing the runner needs a GPU)."""

    def source(module: str) -> str:
        return Path(importlib.util.find_spec(module).origin).read_text()

    assert "mask_stride = self.vllm_config.grammar_bitmask_stride" in source(
        "vllm.v1.structured_output"
    )
    assert "mask_stride=self.vllm_config.grammar_bitmask_stride" in source(
        "vllm.v1.worker.gpu.model_runner"
    )


@pytest.mark.parametrize(
    ("num_speculative_tokens", "copy_max_drafts", "positions"),
    [
        (5, 31, 31),
        (5, 16, 16),
        (5, None, 5),
        (None, None, 0),
    ],
)
def test_runner_decode_width_covers_copy_drafts(
    num_speculative_tokens: int | None,
    copy_max_drafts: int | None,
    positions: int,
) -> None:
    """The V2 runner's decode width is the verified draft positions plus the
    bonus token. vLLM 0.35 built it from num_spec_tokens_for_verification (5),
    so copy-draft steps of up to 32 rows met a sampler, batch sharder, logits
    index expansion and decode graphs sized for 6."""
    vllm_config, _, _ = _manager_with_request(num_speculative_tokens, copy_max_drafts)
    assert vllm_config.num_verified_draft_positions == positions
    assert "self.vllm_config.num_verified_draft_positions\n" in Path(
        importlib.util.find_spec("vllm.v1.worker.gpu.model_runner").origin
    ).read_text()
