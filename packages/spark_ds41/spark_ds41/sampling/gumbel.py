# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import torch


def apply_temperature(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    from spark_ds41.sampling import tilelang_sampling

    tilelang_sampling.apply_temperature(logits, expanded_idx_mapping, temperature)


def register_sampling_warmups(
    *,
    logits: Sequence[tuple[torch.dtype, int]],
    processed_logits_strides: Sequence[int],
    vocab_size: int,
    use_fp64: bool,
) -> None:
    """Declare the target sampler's temperature scaling of processed FP32 logits
    and its Gumbel-max sampling without a logits cache of ``vocab_size``-wide
    logits of each ``(dtype, row stride)``; the TileLang kernels take any stride."""
    from spark_ds41.sampling import tilelang_sampling

    if use_fp64:
        raise ValueError(
            "use_fp64_gumbel: the V2 runner's TileLang sampler draws in FP32 only"
        )
    tilelang_sampling.declare(
        lambda: tilelang_sampling.sampling_calls(
            [dtype for dtype, _ in logits],
            temperature=bool(processed_logits_strides),
            logits_strides=logits,
            temperature_strides=processed_logits_strides,
        )
        + tilelang_sampling.gumbel_finish_calls(vocab_size)
    )


def register_drafting_warmups(
    *,
    logits_dtypes: Sequence[torch.dtype],
    cache_dtype: torch.dtype,
    vocab_size: int,
    use_fp64: bool,
) -> None:
    """Declare a speculator's probabilistic draft sampling: the temperature in the
    kernel, the drafting noise stream and the logits cache of ``cache_dtype``, for
    ``vocab_size``-wide logits of each of ``logits_dtypes`` and a step column of
    either index type, one per token or shared."""
    from spark_ds41.sampling import tilelang_sampling

    if use_fp64:
        raise ValueError(
            "use_fp64_gumbel: the V2 runner's TileLang sampler draws in FP32 only"
        )
    tilelang_sampling.declare(
        lambda: [
            call
            for dtype in dict.fromkeys(logits_dtypes)
            for col_dtype in (torch.int32, torch.int64)
            for per_token_col in (False, True)
            for call in tilelang_sampling.drafting_calls(
                dtype, cache_dtype, col_dtype, per_token_col
            )
        ]
        + tilelang_sampling.gumbel_finish_calls(vocab_size)
    )


def gumbel_sample(
    logits: torch.Tensor,  # [num_tokens, vocab_size]
    expanded_idx_mapping: torch.Tensor,  # [num_tokens]
    temperature: torch.Tensor,  # [max_num_reqs]
    seed: torch.Tensor,  # [max_num_reqs]
    pos: torch.Tensor,  # [num_tokens]
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor | None = None,  # [max_num_reqs, num_cols, vocab_size]
    logits_cache_col: torch.Tensor | None = None,  # scalar or [num_tokens]
    use_fp64: bool = False,
) -> torch.Tensor:
    from spark_ds41.sampling import tilelang_sampling

    return tilelang_sampling.gumbel_sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature,
        is_drafting,
        logits_cache,
        logits_cache_col,
        use_fp64,
    )


def warmup_processed_gumbel(
    vocab_size: int, device: torch.device, *, use_fp64: bool = False
) -> None:
    """Compile target sampling of processed FP32 logits without a model forward.

    FlashInfer handles unseeded filtered warmup requests, but explicit seeds
    dispatch to Gumbel-max. Greedy warmup covers only native-dtype logits and
    therefore cannot initialize this specialization. Temporary inputs do not
    consume a serving request's RNG stream or modify request state.
    """
    logits = torch.zeros((1, vocab_size), dtype=torch.float32, device=device)
    mapping = torch.zeros(1, dtype=torch.int64, device=device)
    temperature = torch.ones(1, dtype=torch.float32, device=device)
    seed = torch.zeros(1, dtype=torch.int64, device=device)
    position = torch.zeros(1, dtype=torch.int64, device=device)
    gumbel_sample(
        logits,
        mapping,
        temperature,
        seed,
        position,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=use_fp64,
    )

_TRITON_REFS = frozenset(
    (
        "_DRAFT_NOISE_SALT",
        "_TL_RAND_MIN",
        "_gumbel_sample_kernel",
        "_temperature_kernel",
        "gumbel_block_argmax",
        "gumbel_noised_argmax",
        "gumbel_noised_scores",
        "spec_step_seed",
        "tl_rand32",
        "tl_rand64",
    )
)


def __getattr__(name: str):
    if name in _TRITON_REFS:
        from spark_ds41.sampling import _triton_refs

        return getattr(_triton_refs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
