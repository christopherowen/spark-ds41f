# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy verification without gathering the target's logits.

When every request in a step is greedy and nothing reads or changes its logits
(no logprobs, penalties, logit bias, bad words, thinking budget, grammar, top-k,
top-p or min-p), verification needs only the target's argmax at each verified
position. Each tensor-parallel rank reduces its vocabulary shard to one
``(max, global index)`` pair per row; the pairs are all-gathered (16-byte rows per
rank instead of the shard's logits) and, in the verification's own launch, reduced
to the first maximum, which is ``torch.argmax`` of the full row, ties and NaNs
included. The acceptance rule is ``rejection_sample``'s greedy branch: a draft is
accepted while it equals the target's argmax; the first mismatch commits the
argmax, and a fully accepted block commits the argmax at the bonus position.
"""

from math import prod

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.utils.math_utils import round_up
from spark_ds41.sampling.greedy_markov import (
    greedy_shard_pair,
    register_greedy_shard_pair_warmup,
    scratch_shape,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

# Columns of a rank's pair row: 16 bytes, which the one-shot all-gather writes in
# place (the pair in the first two).
PAIR_WIDTH = 4


def _greedy_pair_buffers(
    rows: int, vocab: int, tp_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = scratch_shape(rows, vocab)
    pair_shape = (rows, PAIR_WIDTH)
    specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        (shape, torch.float32),
        (shape, torch.int32),
    ]
    if tp_size > 1:
        specs.append((pair_shape, torch.float32))
    if is_workspace_manager_initialized():
        manager = current_workspace_manager()
        required_bytes = sum(round_up(prod(s) * d.itemsize, 256) for s, d in specs)
        if (
            manager._device.type == device.type
            and manager._device.index in (None, device.index)
            and (not manager.is_locked() or manager.available_bytes() >= required_bytes)
        ):
            buffers = manager.get_simultaneous(*specs)
            if tp_size > 1:
                return buffers[0], buffers[1], buffers[2]
            pairs = torch.empty(pair_shape, dtype=torch.float32, device=device)
            return buffers[0], buffers[1], pairs
    values = torch.empty(shape, dtype=torch.float32, device=device)
    indices = torch.empty(shape, dtype=torch.int32, device=device)
    pairs = torch.empty(pair_shape, dtype=torch.float32, device=device)
    return values, indices, pairs


def vocab_parallel_pairs(
    local_logits: torch.Tensor, vocab: int, vocab_start: int, tp_size: int
) -> torch.Tensor:
    """Every rank's ``(max, global index)`` pair of each row, all-gathered
    ([rows, PAIR_WIDTH * tp_size] FP32, in rank order), from this rank's shard of
    the logits (``vocab`` real columns starting at ``vocab_start``):
    ``greedy_rejection_sample`` selects each row's first maximum from them."""
    rows = local_logits.shape[0]
    values, indices, pairs = _greedy_pair_buffers(
        rows, vocab, tp_size, local_logits.device
    )
    greedy_shard_pair(local_logits, vocab, vocab_start, pairs, values, indices)
    if tp_size > 1:
        pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
    return pairs


def vocab_parallel_pairs_from_head(
    head: torch.nn.Module,
    hidden_states: torch.Tensor,
    vocab: int,
    vocab_start: int,
    tp_size: int,
    *,
    cut_cols: torch.Tensor | None = None,
    top_k: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Every rank's ``(max, global index)`` pair of each row, all-gathered
    ([rows, PAIR_WIDTH * tp_size] FP32, in rank order), projected and reduced
    directly from a prepared packed vocabulary head without materializing the
    shard's logits. When ``top_k > 1``, performs a single all-gather of
    ``row_topk`` (``[rows, 2 * top_k * tp_size]`` FP32) and derives ``pairs``
    from it without a second collective."""
    from spark_ds41.tilelang.vocab import project_head_greedy_pairs

    out = project_head_greedy_pairs(
        head,
        hidden_states,
        vocab=vocab,
        vocab_start=vocab_start,
        pair_width=PAIR_WIDTH,
        scratch_pairs=tp_size > 1,
        cut_cols=cut_cols,
        top_k=top_k,
    )
    if top_k > 1:
        pairs, row_topk = out
        if tp_size > 1:
            row_topk = tensor_model_parallel_all_gather(row_topk, dim=-1)
            rows = row_topk.shape[0]
            rt = row_topk.view(rows, tp_size, 2 * top_k)
            pairs = torch.empty(
                (rows, tp_size, PAIR_WIDTH),
                dtype=torch.float32,
                device=row_topk.device,
            )
            pairs[..., 0] = rt[..., 0]
            pairs[..., 1] = rt[..., top_k]
            pairs = pairs.view(rows, tp_size * PAIR_WIDTH)
        return pairs, row_topk
    pairs = out
    if tp_size > 1:
        pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
    return pairs


def vocab_parallel_topk_from_head(
    head: torch.nn.Module,
    hidden_states: torch.Tensor,
    vocab: int,
    vocab_start: int,
    tp_size: int,
    *,
    cut_cols: torch.Tensor | None = None,
    top_k: int = 4,
    gap: float = float("inf"),
) -> torch.Tensor:
    """Single-collective top-``top_k`` shard candidates for greedy verification
    under sink rejection: all-gathers ``row_topk`` once
    (``[rows, 2 * top_k * tp_size]`` FP32) so both greedy verification and sink
    alternates read from the same gathered tensor without a second collective.
    ``gap``: see ``project_head_greedy_pairs``; for callers that use nothing further below the best."""
    from spark_ds41.tilelang.vocab import project_head_greedy_pairs

    _, row_topk = project_head_greedy_pairs(
        head,
        hidden_states,
        vocab=vocab,
        vocab_start=vocab_start,
        pair_width=PAIR_WIDTH,
        scratch_pairs=True,
        cut_cols=cut_cols,
        top_k=top_k,
        gap=gap,
    )
    if tp_size > 1:
        row_topk = tensor_model_parallel_all_gather(row_topk, dim=-1)
    return row_topk


def register_greedy_verification_warmups(
    *,
    logits_dtype: torch.dtype,
    logits_stride: int,
    vocab: int,
    vocab_start: int,
    tp_size: int,
    num_speculative_steps: int,
    step_widths: tuple[int, ...] = (),
    num_alternates: int = 0,
    draft_dtypes: tuple[torch.dtype, ...] = (torch.int32, torch.int64),
) -> None:
    """Declare the kernels ``vocab_parallel_pairs`` and ``greedy_rejection_sample``
    launch: this rank's shard of ``compute_logits_local`` (``logits_dtype``, rows
    ``logits_stride`` elements apart, ``vocab`` real columns from global index
    ``vocab_start``), the pairs of ``tp_size`` ranks, drafts and logits offsets from
    the input batch."""
    register_greedy_shard_pair_warmup(
        logits_dtype=logits_dtype,
        logits_stride=logits_stride,
        vocab=vocab,
        vocab_start=vocab_start,
    )
    from spark_ds41.sampling import tilelang_sampling

    widths = dict.fromkeys(step_widths or (num_speculative_steps,))
    tilelang_sampling.declare(
        lambda: tilelang_sampling.greedy_calls(
            rejection=[(steps + 1, tp_size, PAIR_WIDTH) for steps in widths],
            num_alternates=num_alternates,
            draft_dtypes=draft_dtypes,
        )
    )


def greedy_rejection_sample(
    pairs: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rejection_sample`` for an all-greedy batch from the gathered shard pairs
    (``vocab_parallel_pairs``): each row's target is the first maximum over its
    ranks' pairs, selected in the verification's launch.

    Returns ``sampled`` ([num_reqs, num_speculative_steps + 1], int64) and
    ``num_sampled`` ([num_reqs], int32), the committed prefix of each row.
    """
    from spark_ds41.sampling import tilelang_sampling

    return tilelang_sampling.greedy_rejection_sample(
        pairs, draft_sampled, cu_num_logits, num_speculative_steps, PAIR_WIDTH
    )


def greedy_rejection_sample_fused(
    pairs: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
    seq_lens: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    *,
    dead_row_cut: torch.Tensor | None = None,
    pair_width: int = PAIR_WIDTH,
    idx_offset: int = 1,
    k: int = 0,
    num_alternates: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused greedy verification + ``get_num_sampled_and_rejected`` + optional
    ``sink_merge`` in one TileLang launch."""
    from spark_ds41.sampling import tilelang_sampling

    return tilelang_sampling.greedy_rejection_sample_fused(
        pairs,
        draft_sampled,
        cu_num_logits,
        num_speculative_steps,
        seq_lens,
        idx_mapping,
        prefill_len,
        dead_row_cut=dead_row_cut,
        pair_width=pair_width,
        idx_offset=idx_offset,
        k=k,
        num_alternates=num_alternates,
    )


def sampled_rejection_sample_from_shards(
    local_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    vocab: int,
    vocab_start: int,
    vocab_size: int,
    tp_size: int,
    dead_row_cut: torch.Tensor | None = None,
    kernel_steps: int | None = None,
    apply_temperature: bool = False,
    coupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shard-local block verification and resampling for batches containing
    sampled (``temperature > 0``) requests without gathering full-vocabulary
    logits across tensor-parallel ranks."""
    from spark_ds41.sampling.tilelang_rejection import (
        verify_and_resample_from_shards,
    )

    shard_logits = local_logits[:, :vocab]
    all_gather_fn = (
        (lambda t: tensor_model_parallel_all_gather(t, dim=-1))
        if tp_size > 1
        else None
    )
    return verify_and_resample_from_shards(
        target_logits=shard_logits,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx_mapping,
        expanded_local_pos=expanded_local_pos,
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_speculative_steps,
        vocab_start=vocab_start,
        vocab_size=vocab_size,
        tp_size=tp_size,
        all_gather_fn=all_gather_fn,
        dead_row_cut=dead_row_cut,
        kernel_steps=kernel_steps,
        apply_temperature=apply_temperature,
        coupled=coupled,
    )


def sampled_rejection_sample_and_alternates_from_shards(
    local_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    vocab: int,
    vocab_start: int,
    vocab_size: int,
    tp_size: int,
    num_alternates: int,
    dead_row_cut: torch.Tensor | None = None,
    kernel_steps: int | None = None,
    apply_temperature: bool = False,
    coupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-collective shard-local block verification, resampling, and
    without-replacement sink alternates."""
    from spark_ds41.sampling.tilelang_rejection import (
        verify_resample_and_alternates_from_shards,
    )

    shard_logits = local_logits[:, :vocab]
    all_gather_fn = (
        (lambda t: tensor_model_parallel_all_gather(t, dim=-1))
        if tp_size > 1
        else None
    )
    return verify_resample_and_alternates_from_shards(
        target_logits=shard_logits,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx_mapping,
        expanded_local_pos=expanded_local_pos,
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_speculative_steps,
        vocab_start=vocab_start,
        vocab_size=vocab_size,
        tp_size=tp_size,
        num_alternates=num_alternates,
        all_gather_fn=all_gather_fn,
        dead_row_cut=dead_row_cut,
        kernel_steps=kernel_steps,
        apply_temperature=apply_temperature,
        coupled=coupled,
    )


def sample_tokens_from_shards(
    local_logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    vocab: int,
    vocab_start: int,
    tp_size: int,
    apply_temperature: bool = True,
) -> torch.Tensor:
    """Shard-local Gumbel/greedy token sampling for 1-token-per-request steps
    without gathering full-vocabulary logits across tensor-parallel ranks."""
    from spark_ds41.sampling.tilelang_rejection import (
        resample_from_shards,
    )

    shard_logits = local_logits[:, :vocab]
    all_gather_fn = (
        (lambda t: tensor_model_parallel_all_gather(t, dim=-1))
        if tp_size > 1
        else None
    )
    sampled, _ = resample_from_shards(
        target_logits=shard_logits,
        draft_sampled=None,
        cu_num_logits=cu_num_logits,
        pos=pos,
        expanded_idx_mapping=expanded_idx_mapping,
        temperature=temperature,
        seed=seed,
        vocab_start=vocab_start,
        tp_size=tp_size,
        all_gather_fn=all_gather_fn,
        apply_temperature=apply_temperature,
    )
    return sampled


def sample_tokens_and_alternates_from_shards(
    local_logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    vocab: int,
    vocab_start: int,
    tp_size: int,
    num_alternates: int,
    apply_temperature: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-collective 1-token-per-request shard-local Gumbel/greedy token
    sampling and without-replacement sink alternates."""
    from spark_ds41.sampling.tilelang_rejection import (
        sample_and_alternates_from_shards,
    )

    all_gather_fn = (
        (lambda t: tensor_model_parallel_all_gather(t, dim=-1))
        if tp_size > 1
        else None
    )
    return sample_and_alternates_from_shards(
        local_logits=local_logits,
        vocab_cols=vocab,
        vocab_start=vocab_start,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        temperature=temperature,
        seed=seed,
        tp_size=tp_size,
        num_alternates=num_alternates,
        all_gather_fn=all_gather_fn,
        apply_temperature=apply_temperature,
    )


def register_sampled_verification_warmups(
    *,
    logits_dtype: torch.dtype,
    shard_vocab_size: int,
    tp_size: int,
    num_speculative_steps: int,
    step_widths: tuple[int, ...] = (),
    dead_rows: bool = False,
    num_alternates: int = 0,
) -> None:
    """Declare the shard-local sampled verification and resampling kernels."""
    from spark_ds41.sampling.tilelang_rejection import (
        register_shard_block_verification,
    )

    register_shard_block_verification(
        logits_dtypes=(logits_dtype,),
        shard_vocab_size=shard_vocab_size,
        tp_size=tp_size,
        num_speculative_steps=num_speculative_steps,
        step_widths=step_widths,
        dead_rows=dead_rows,
        num_alternates=num_alternates,
    )


def vocab_parallel_coupled_pairs(
    local_logits: torch.Tensor,
    vocab: int,
    vocab_start: int,
    tp_size: int,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    *,
    cut_cols: torch.Tensor | None = None,
    top_k: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Every rank's Coupled Gumbel-Max / greedy ``(score, global_index)`` pair
    of each row, all-gathered (``[rows, PAIR_WIDTH * tp_size]`` FP32, in rank
    order) from this rank's materialized shard logits. When ``top_k > 1``,
    performs a single all-gather of ``row_topk`` (``[rows, 2 * top_k * tp_size]``
    FP32, preserving any shard-winning ``NaN`` at rank-slot ``0`` while mapping
    secondary ``NaN``s to ``-inf``) and derives ``pairs`` from it without a
    second collective."""
    from spark_ds41.sampling import tilelang_sampling

    out = tilelang_sampling.coupled_shard_pair_and_topk(
        local_logits,
        vocab,
        vocab_start,
        expanded_idx_mapping,
        temperature,
        seeds,
        pos,
        top_k=top_k,
        cut_cols=cut_cols,
    )
    if top_k > 1:
        pairs, row_topk = out
        if tp_size > 1:
            row_topk = tensor_model_parallel_all_gather(row_topk, dim=-1)
            rows = row_topk.shape[0]
            rt = row_topk.view(rows, tp_size, 2 * top_k)
            pairs = torch.empty(
                (rows, tp_size, PAIR_WIDTH),
                dtype=torch.float32,
                device=row_topk.device,
            )
            pairs[..., 0] = rt[..., 0]
            pairs[..., 1] = rt[..., top_k]
            if PAIR_WIDTH >= 4:
                pairs[..., 2] = float("-inf")
                pairs[..., 3] = float(1 << 30)
            pairs = pairs.view(rows, tp_size * PAIR_WIDTH)
        return pairs, row_topk
    pairs = out
    if tp_size > 1:
        pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
    return pairs


def vocab_parallel_coupled_pairs_from_head(
    head: torch.nn.Module,
    hidden_states: torch.Tensor,
    vocab: int,
    vocab_start: int,
    tp_size: int,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    *,
    cut_cols: torch.Tensor | None = None,
    top_k: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``CERT=2`` certified Cauchy-Schwarz ``W_q`` screening for Coupled Gumbel-Max
    directly from the 12-bit packed LM head without materializing full logits.
    When ``top_k > 1``, performs a single all-gather of ``row_topk``
    (``[rows, 2 * top_k * tp_size]`` FP32, preserving any shard-winning ``NaN``
    at rank-slot ``0`` while mapping secondary ``NaN``s to ``-inf``) and derives
    ``pairs`` from it."""
    from spark_ds41.tilelang.vocab import project_head_coupled_pairs

    out = project_head_coupled_pairs(
        head,
        hidden_states,
        vocab=vocab,
        vocab_start=vocab_start,
        expanded_idx_mapping=expanded_idx_mapping,
        temperature=temperature,
        seeds=seeds,
        pos=pos,
        tp_size=tp_size,
        pair_width=PAIR_WIDTH,
        scratch_pairs=tp_size > 1,
        cut_cols=cut_cols,
        top_k=top_k,
    )
    if top_k > 1:
        pairs, row_topk = out
        if tp_size > 1:
            row_topk = tensor_model_parallel_all_gather(row_topk, dim=-1)
            rows = row_topk.shape[0]
            rt = row_topk.view(rows, tp_size, 2 * top_k)
            pairs = torch.empty(
                (rows, tp_size, PAIR_WIDTH),
                dtype=torch.float32,
                device=row_topk.device,
            )
            pairs[..., 0] = rt[..., 0]
            pairs[..., 1] = rt[..., top_k]
            if PAIR_WIDTH >= 4:
                pairs[..., 2] = float("-inf")
                pairs[..., 3] = float(1 << 30)
            pairs = pairs.view(rows, tp_size * PAIR_WIDTH)
        return pairs, row_topk
    pairs = out
    if tp_size > 1:
        pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
    return pairs


def register_coupled_verification_warmups(
    *,
    logits_dtype: torch.dtype,
    tp_size: int,
    num_speculative_steps: int,
    step_widths: tuple[int, ...] = (),
    top_ks: tuple[int, ...] = (1,),
    draft_dtypes: tuple[torch.dtype, ...] = (torch.int32, torch.int64),
    idx_dtypes: tuple[torch.dtype, ...] = (torch.int32, torch.int64),
) -> None:
    """Declare target-side Coupled Gumbel-Max shard pair and rejection kernels."""
    from spark_ds41.sampling import tilelang_sampling

    widths = dict.fromkeys(step_widths or (num_speculative_steps,))
    tilelang_sampling.declare(
        lambda: (
            tilelang_sampling.coupled_target_calls(
                logits_dtypes=(logits_dtype,),
                idx_dtypes=idx_dtypes,
                pos_dtypes=(torch.int64,),
                top_ks=top_ks,
                cut_cols=(False, True),
            )
            + tilelang_sampling.greedy_calls(
                rejection=[(steps + 1, tp_size, PAIR_WIDTH) for steps in widths],
                draft_dtypes=draft_dtypes,
            )
        )
    )
