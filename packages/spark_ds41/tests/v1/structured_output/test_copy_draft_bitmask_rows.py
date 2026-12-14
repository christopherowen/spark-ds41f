# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from pathlib import Path
import pickle
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import spark_ds41
from vllm.config import (
    DeviceConfig,
    SchedulerConfig,
    StructuredOutputsConfig,
    VllmConfig,
)
from vllm.config.model import ModelConfig
from vllm.config.speculative import CopyDraftsConfig, SpeculativeConfig
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import GrammarOutput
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


def _pickle_roundtrip(obj: GrammarOutput) -> tuple[GrammarOutput, bytes, list[pickle.PickleBuffer], int]:
    buffers: list[pickle.PickleBuffer] = []
    blob = pickle.dumps(
        obj,
        protocol=pickle.HIGHEST_PROTOCOL,
        buffer_callback=buffers.append,
    )
    total_bytes = len(blob) + sum(len(b.raw()) for b in buffers)
    restored = pickle.loads(blob, buffers=[b.raw() for b in buffers])
    return restored, blob, buffers, total_bytes


def test_grammar_output_sparse_wire_serialization() -> None:
    """Unconstrained (-1) rows are omitted on the wire while preserving exact
    bitmask contents and any extra GrammarOutput fields."""
    assert spark_ds41.install_sparse_grammar_output_wire()
    # Idempotent re-installation keeps the reducer active.
    assert spark_ds41.install_sparse_grammar_output_wire()

    req_ids = ["req-0"]
    rows_total, cols = 32, 4040  # 32 copy-draft stride rows x 129,280-vocab words

    # 1. Dense all-constraining baseline (32/32 rows constrain).
    rng = np.random.default_rng(1387)
    dense_mask = rng.integers(-1000, 1000, size=(rows_total, cols), dtype=np.int32)
    dense_mask[:, 0] = 0x55555555  # ensure every row != -1
    dense_out = GrammarOutput(req_ids, dense_mask)
    dense_fn, _ = dense_out.__reduce__()
    assert dense_fn is GrammarOutput
    dense_restored, _, _, dense_bytes = _pickle_roundtrip(dense_out)
    assert dense_restored.structured_output_request_ids == req_ids
    assert np.array_equal(dense_restored.grammar_bitmask, dense_mask)
    assert getattr(dense_restored, "num_invalid_spec_tokens", None) is None

    # 2. Zero constraining rows (0/32 rows constrain: all -1).
    zero_mask = np.full((rows_total, cols), -1, dtype=np.int32)
    zero_out = GrammarOutput(req_ids, zero_mask)
    zero_fn, _ = zero_out.__reduce__()
    assert zero_fn is spark_ds41._grammar_output_from_wire
    zero_restored, _, _, zero_bytes = _pickle_roundtrip(zero_out)
    assert zero_restored.structured_output_request_ids == req_ids
    assert np.array_equal(zero_restored.grammar_bitmask, zero_mask)
    assert zero_restored.grammar_bitmask.flags.writeable
    assert zero_bytes < dense_bytes * 0.05

    # 3. Partial constraining rows (2/32 rows constrain) -> < 25% of dense wire size.
    partial_mask = np.full((rows_total, cols), -1, dtype=np.int32)
    partial_mask[3] = dense_mask[3]
    partial_mask[27] = dense_mask[27]
    partial_out = GrammarOutput(req_ids, partial_mask)
    partial_fn, partial_args = partial_out.__reduce__()
    assert partial_fn is spark_ds41._grammar_output_from_wire
    assert partial_fn.__module__ == "spark_ds41"
    assert partial_fn.__qualname__ == "_grammar_output_from_wire"
    assert np.array_equal(partial_args[3], np.array([3, 27]))
    partial_restored, _, partial_buffers, partial_bytes = _pickle_roundtrip(partial_out)
    assert len(partial_buffers) >= 1
    assert partial_bytes < dense_bytes * 0.25
    assert partial_restored.structured_output_request_ids == req_ids
    assert np.array_equal(partial_restored.grammar_bitmask, partial_mask)
    assert partial_restored.grammar_bitmask.dtype == np.int32
    assert partial_restored.grammar_bitmask.flags.writeable

    # 4. Extra dataclass fields (e.g. num_invalid_spec_tokens) survive sparse and
    # dense round-trips on slots=True dataclasses.
    global _ExtendedGrammarOutput
    from dataclasses import dataclass

    @dataclass(slots=True)
    class _ExtendedGrammarOutput:
        structured_output_request_ids: list[str]
        grammar_bitmask: np.ndarray
        num_invalid_spec_tokens: dict[str, int] | None = None

    _ExtendedGrammarOutput.__module__ = __name__
    globals()["_ExtendedGrammarOutput"] = _ExtendedGrammarOutput

    try:
        assert spark_ds41.install_sparse_grammar_output_wire(_ExtendedGrammarOutput)
        invalid = {"req-0": 4, "req-1": 1}
        for mask in (zero_mask, partial_mask, dense_mask):
            with_extra = _ExtendedGrammarOutput(["req-0", "req-1"], mask, invalid)
            restored, _, _, _ = _pickle_roundtrip(with_extra)
            assert restored.structured_output_request_ids == ["req-0", "req-1"]
            assert np.array_equal(restored.grammar_bitmask, mask)
            assert restored.num_invalid_spec_tokens == invalid

        # 5. Non-2D bitmask falls back cleanly without losing fields.
        flat_mask = np.array([1, -1, 7, -1], dtype=np.int32)
        flat_out = _ExtendedGrammarOutput(req_ids, flat_mask, {"req-0": 2})
        flat_restored, _, _, _ = _pickle_roundtrip(flat_out)
        assert np.array_equal(flat_restored.grammar_bitmask, flat_mask)
        assert flat_restored.num_invalid_spec_tokens == {"req-0": 2}
    finally:
        assert spark_ds41.install_sparse_grammar_output_wire()
