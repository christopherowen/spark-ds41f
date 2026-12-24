# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import spark_ds41.spec_decode.dflash as dflash_speculator
from vllm.config.compilation import CUDAGraphMode


@pytest.mark.parametrize("restored_by", [None, "argument", "step"])
@pytest.mark.parametrize("use_full_graph", [False, True])
def test_dflash_uses_draft_group_dcp_slot_parameters(
    monkeypatch, restored_by, use_full_graph
):
    """A sharded DSpark-style draft group must retain the real DCP mapping."""
    context_kv_is_restored = restored_by is not None
    cp_args = []

    def capture_prepare_args(*args):
        cp_args.append(args[18:21])

    monkeypatch.setattr(
        dflash_speculator, "prepare_dflash_inputs", capture_prepare_args
    )
    monkeypatch.setattr(
        dflash_speculator,
        "dispatch_cg_and_sync_dp",
        lambda *_args, **_kwargs: (
            SimpleNamespace(
                num_reqs=1,
                num_tokens=1,
                cg_mode=(CUDAGraphMode.FULL if use_full_graph else CUDAGraphMode.NONE),
            ),
            None,
        ),
    )
    monkeypatch.setattr(
        dflash_speculator,
        "build_slot_mappings_by_layer",
        lambda *_args, **_kwargs: {},
    )
    # The padding rows are a TileLang launch, a CUDA kernel. This stub's buffers are
    # host tensors, where a host fill stands in for it; on CUDA the kernel runs.
    from spark_ds41.sampling import tilelang_inputs

    padding_rows = tilelang_inputs.padding_rows
    monkeypatch.setattr(
        tilelang_inputs,
        "padding_rows",
        lambda is_padding, live, rows: (
            padding_rows(is_padding, live, rows)
            if is_padding.is_cuda
            else is_padding[:rows].copy_(torch.arange(rows) >= live)
        ),
    )

    block_tables = SimpleNamespace(
        slot_mappings=torch.zeros((1, 1), dtype=torch.int64),
        input_block_tables=[torch.zeros((1, 1), dtype=torch.int32)],
        block_sizes=[16],
        cp_rank=2,
        cp_size=4,
        cp_interleave=8,
        dcp_sharded=torch.tensor([True]),
    )
    context_writes = []
    query_runs = []
    model = SimpleNamespace(
        precompute_and_store_context_kv=lambda *args: context_writes.append(args)
    )
    speculator = SimpleNamespace(
        num_query_per_req=1,
        num_speculative_steps=1,
        max_model_len=128,
        max_num_reqs=1,
        max_num_tokens=1,
        _is_padding=torch.ones(1, dtype=torch.bool),
        _row_index=torch.arange(1),
        hidden_states=torch.full((1, 1), -99.0),
        context_positions=torch.zeros(1, dtype=torch.int64),
        sample_indices=torch.zeros(1, dtype=torch.int64),
        sample_pos=torch.zeros(1, dtype=torch.int64),
        sample_idx_mapping=torch.zeros(1, dtype=torch.int32),
        temperature=torch.zeros(1),
        seeds=torch.zeros(1, dtype=torch.int64),
        input_buffers=SimpleNamespace(),
        block_tables=block_tables,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        _context_slot_mappings=torch.zeros((1, 1), dtype=torch.int64),
        _layer_group_idx=None,
        parallel_drafting_token_id=0,
        sample_from_anchor=False,
        model=model,
        query_cudagraph_manager=SimpleNamespace(
            run_fullgraph=lambda *_args: query_runs.append("graph")
        ),
        dp_size=1,
        dp_rank=0,
        pcp_manager=None,
        _group_causal=False,
        kv_cache_config=SimpleNamespace(),
        draft_tokens=torch.zeros((1, 1), dtype=torch.int64),
        _build_uniform_attn_metadata=lambda **_kwargs: {},
        _prepare_eplb_forward=lambda *_args: None,
        _resolve_propose_spec_steps=lambda *_args, **_kwargs: 1,
        _has_native_query_depth=lambda *_args, **_kwargs: False,
        _record_proposed_draft_depth=lambda *_args, **_kwargs: None,
        _generate_draft=lambda *_args, **_kwargs: query_runs.append("eager"),
    )
    if restored_by == "step":
        speculator.context_rows_restored = True
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=1,
        seq_lens_cpu_upper_bound=torch.tensor([1], dtype=torch.int32),
    )
    one_i32 = torch.zeros(1, dtype=torch.int32)
    one_i64 = torch.zeros(1, dtype=torch.int64)
    one_f32 = torch.zeros(1)

    dflash_speculator.DFlashSpeculator.propose(
        speculator,
        input_batch=input_batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.full((1, 1), 5.0),
        aux_hidden_states=None,
        num_sampled=one_i32,
        num_rejected=one_i32,
        last_sampled=one_i64,
        next_prefill_tokens=one_i64,
        temperature=one_f32,
        seeds=one_i64,
        context_kv_is_restored=restored_by == "argument",
    )

    assert cp_args == [(2, 4, 8)]
    assert len(context_writes) == (0 if context_kv_is_restored else 1)
    assert speculator.hidden_states.item() == (-99.0 if context_kv_is_restored else 5.0)
    assert query_runs == ["graph" if use_full_graph else "eager"]


def test_replicated_draft_metadata_uses_full_sequence_lengths(monkeypatch):
    seq_lens = torch.tensor([128, 64], dtype=torch.int32)
    captured = []

    def capture_metadata(_self, *_args, **kwargs):
        captured.append(kwargs["dcp_local_seq_lens"])
        return {}

    monkeypatch.setattr(
        dflash_speculator.DraftModelSpeculator,
        "_build_attn_metadata",
        capture_metadata,
    )
    speculator = object.__new__(dflash_speculator.DFlashSpeculator)
    object.__setattr__(speculator, "draft_attn_layer_names", ["draft"])
    object.__setattr__(speculator, "draft_cp_size", 1)
    object.__setattr__(speculator, "block_tables", SimpleNamespace(cp_size=4))
    object.__setattr__(
        speculator,
        "input_buffers",
        SimpleNamespace(
            seq_lens=seq_lens,
            dcp_local_seq_lens=torch.empty_like(seq_lens),
        ),
    )
    object.__setattr__(speculator, "num_query_per_req", 4)

    result = speculator._build_attn_metadata(
        num_reqs=2,
        batch_desc=SimpleNamespace(num_reqs=2, num_tokens=8),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
        seq_lens_cpu_upper_bound=seq_lens,
        step=0,
    )

    assert result == {}
    assert len(captured) == 1
    assert captured[0] is seq_lens
