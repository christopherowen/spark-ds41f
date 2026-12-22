# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from spark_ds41.sampling import tilelang_inputs
from spark_ds41.sampling.gpu_sink import SinkAlternates, SinkSampler
from spark_ds41.sampling.logprob import (
    compute_topk_scores,
    register_topk_scores_warmup,
)
from spark_ds41.sampling.tilelang_inputs import logits_rows
from spark_ds41.sampling.tilelang_rejection import (
    register_shard_block_verification,
    verify_and_resample_from_shards,
)
from spark_ds41.sampling.tilelang_resampled import register_insert
from vllm.config import SpeculativeConfig, get_current_vllm_config
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    get_num_sampled_and_rejected,
)
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    unconditional_to_conditional_rates,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _RESAMPLE_BLOCK_SIZE,
    register_rejection_sample_warmups,
    rejection_sample,
)

MAX_CHUNK_BYTES = 2**30  # 1GB
_FP32_BYTES = 4


def get_max_chunk_logits(vocab_size: int) -> int:
    """Largest number of logits rows one verification chunk may hold."""
    return max(1, MAX_CHUNK_BYTES // (vocab_size * _FP32_BYTES))


def _iter_request_chunks(
    cu_num_logits: np.ndarray, max_chunk_logits: int
) -> Iterator[tuple[int, int]]:
    """Yield maximally packed request ranges without splitting requests."""
    assert max_chunk_logits > 0
    num_reqs = cu_num_logits.size - 1
    start = 0
    while start < num_reqs:
        max_logit = int(cu_num_logits[start]) + max_chunk_logits
        end = int(np.searchsorted(cu_num_logits, max_logit, side="right") - 1)
        end = min(num_reqs, max(start + 1, end))
        yield start, end
        start = end


@dataclass
class _SinkChunk:
    """A verification chunk's sink flags, and the alternates of its last
    draws once verified (sink rejection)."""

    flags: torch.Tensor
    alternates: torch.Tensor | None = None


class RejectionSampler:
    # Whether the drafter picks its drafts with the target's own keyed noise (set by
    # the model runner). Such a draft is not independent of the redraw that replaces
    # it, so the accept-or-redraw test would commit tokens off the target's
    # distribution: a draft is then kept only when it is the target's own draw.
    shared_noise_drafts: bool = False

    def __init__(
        self,
        sampler: Any,
        spec_config: SpeculativeConfig,
        device: torch.device,
        *,
        watermark_key: int | None = None,
    ):
        self.sampler = sampler
        self.watermark_key = watermark_key
        # Sink rejection (set by the model runner): the drafter-row cut and
        # the alternates of each request's last draw.
        self.sink: SinkSampler | None = None
        if watermark_key is not None:
            assert isinstance(sampler, GPUWatermarkSampler)
        self.num_speculative_steps = spec_config.num_verification_tokens
        self.num_draft_steps = spec_config.num_speculative_tokens
        self.enable_adaptive_verification = spec_config.enable_adaptive_verification
        rejection_sample_method = spec_config.rejection_sample_method
        self.use_block_verification: bool = False
        self.synthetic_conditional_rates: torch.Tensor | None = None
        if rejection_sample_method == "synthetic":
            assert spec_config.synthetic_acceptance_rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(
                    spec_config.synthetic_acceptance_rates
                ),
                dtype=torch.float32,
                device=device,
            )
        elif rejection_sample_method == "block":
            self.use_block_verification = True

    def _verifies_shared_noise(self, has_draft_logits: bool) -> bool:
        return (
            self.shared_noise_drafts
            and self.use_block_verification
            and not has_draft_logits
            and self.synthetic_conditional_rates is None
            and self.watermark_key is None
            and not self.sampler.use_fp64_gumbel
        )

    def register_warmups(
        self,
        logits: Sequence[tuple[torch.dtype, int]],
        vocab_size: int,
        num_speculative_steps: int | None = None,
        *,
        processed_logits: Sequence[tuple[torch.dtype, int]] | None = None,
        has_draft_logits: bool = False,
        dead_rows: bool = False,
    ) -> None:
        if processed_logits is None:
            processed_strides = tuple(
                dict.fromkeys((vocab_size, *(stride for _, stride in logits)))
            )
            processed_logits = tuple(
                (torch.float32, stride) for stride in processed_strides
            )
        triton_only = (
            has_draft_logits
            or self.watermark_key is not None
            or self.sampler.use_fp64_gumbel
        )
        if dead_rows and self.use_block_verification and triton_only:
            raise ValueError(
                "Adaptive verification's dead rows (dead_rows_tau) "
                "need block verification's TileLang kernels, which end each block at "
                "its cut: one-hot drafts (draft_sample_method greedy), FP32 draws and "
                "no watermark. Set the threshold to 0 or use standard verification."
            )
        limits = (
            (False, True) if dead_rows and not self.use_block_verification else (False,)
        )
        step_list = (
            (num_speculative_steps,)
            if num_speculative_steps is not None
            else tuple(dict.fromkeys((self.num_speculative_steps, self.num_draft_steps)))
        )
        for steps in step_list:
            register_insert(
                cdiv(vocab_size, _RESAMPLE_BLOCK_SIZE),
                self.sampler.use_fp64_gumbel,
                steps + 1,
                limits,
            )
            if has_draft_logits:
                register_insert(
                    get_current_vllm_config().parallel_config.tensor_parallel_size,
                    self.sampler.use_fp64_gumbel,
                    steps + 1,
                    limits,
                )
        if has_draft_logits or self.watermark_key is not None:
            return
        for steps in step_list:
            register_rejection_sample_warmups(
                logits=(*logits, *processed_logits),
                vocab_size=vocab_size,
                num_speculative_steps=steps,
                synthetic_mode=self.synthetic_conditional_rates is not None,
                use_block_verification=self.use_block_verification,
                use_fp64=self.sampler.use_fp64_gumbel,
                dead_rows=dead_rows,
            )
        if self._verifies_shared_noise(has_draft_logits):
            # The gathered vocabulary is one shard of one rank.
            for dtype, stride in dict.fromkeys((*logits, *processed_logits)):
                register_shard_block_verification(
                    logits_dtypes=(dtype,),
                    shard_vocab_size=stride,
                    tp_size=1,
                    num_speculative_steps=self.num_speculative_steps,
                    step_widths=step_list,
                    dead_rows=dead_rows,
                )
        tilelang_inputs.declare(tilelang_inputs.flatten_sampled_calls)
        if dead_rows and self.use_block_verification:
            tilelang_inputs.declare(tilelang_inputs.mask_dead_rows_calls)
        use_processed = self.sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
        register_topk_scores_warmup(
            logits=processed_logits if use_processed else logits,
            vocab_size=vocab_size,
            logits_mode=self.sampler.logprobs_mode
            in ("raw_logits", "processed_logits"),
        )

    def _get_logprobs_tensors(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        cu_num_logits_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        logprobs_dims: tuple[int, int] | None,
    ) -> LogprobsTensors | None:
        if logprobs_dims is None:
            return None

        num_logprobs, max_per_req_token_ids = logprobs_dims
        num_reqs = cu_num_logits.shape[0] - 1
        num_logits = logits.shape[0]
        flat_sampled = tilelang_inputs.flatten_sampled(
            sampled, num_sampled, cu_num_logits[: num_reqs + 1], num_logits
        )
        expanded_logits = num_logits != num_reqs
        cu_num_generated_tokens: list[int] | torch.Tensor | None = None
        if expanded_logits:
            if self.enable_adaptive_verification:
                cu_num_generated_tokens = cu_num_logits.clone()
            else:
                cu_num_generated_tokens = cu_num_logits_np.tolist()
        return compute_topk_scores(
            logits,
            num_logprobs,
            flat_sampled,
            cu_num_generated_tokens,
            logprob_token_ids_state=self.sampler.logprob_token_ids_state,
            expanded_idx_mapping=expanded_idx_mapping,
            max_per_req_token_ids=max_per_req_token_ids,
            logits_mode=self.sampler.logprobs_mode
            in ("raw_logits", "processed_logits"),
        )

    def _watermarking_kwargs(
        self,
        draft_sampled: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
    ) -> dict[str, Any]:
        if self.watermark_key is None:
            return {}
        assert isinstance(self.sampler, GPUWatermarkSampler)
        return {
            "contexts": self.sampler._get_contexts(
                expanded_idx_mapping, expanded_local_pos, draft_sampled
            ),
            "watermarking": self.sampler.watermarking.gpu,
            "watermark_key": self.watermark_key,
        }

    def _verify(
        self,
        logits: torch.Tensor,
        draft_logits: DraftLogitsCache | torch.Tensor | None,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        dead_row_cut: torch.Tensor | None = None,
        sink: _SinkChunk | None = None,
        kernel_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        in_kernel_temperature = (
            self.use_block_verification
            and draft_logits is None
            and self.synthetic_conditional_rates is None
            and self.watermark_key is None
            and not getattr(self.sampler, "use_fp64_gumbel", False)
            and sink is None
            and self.sampler.logprobs_mode not in PROCESSED_LOGPROBS_MODES
            and bool(np.any(self.sampler.needs_logits_processing[idx_mapping_np]))
            and not self.sampler.any_non_temperature_logits_processing(idx_mapping_np)
        )
        live_row_cut = (
            dead_row_cut
            if self.use_block_verification
            and self.sampler.logprobs_mode not in PROCESSED_LOGPROBS_MODES
            else None
        )
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            skip_temperature=in_kernel_temperature,
            **(
                {"dead_row_cut": live_row_cut, "cu_num_logits": cu_num_logits}
                if live_row_cut is not None
                else {}
            ),
        )
        cut = None
        if sink is not None:
            assert self.sink is not None
            cut = self.sink.cut(
                processed_logits,
                sink.flags,
                draft_sampled,
                cu_num_logits,
                idx_mapping.shape[0],
            )
        shared_noise = self._verifies_shared_noise(draft_logits is not None)
        if shared_noise:
            num_reqs = idx_mapping.shape[0]
            sampled, num_sampled = verify_and_resample_from_shards(
                processed_logits,
                draft_sampled,
                cu_num_logits,
                pos,
                idx_mapping,
                expanded_idx_mapping,
                expanded_local_pos,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                self.num_speculative_steps,
                vocab_start=0,
                vocab_size=processed_logits.shape[1],
                tp_size=1,
                dead_row_cut=dead_row_cut,
                kernel_steps=kernel_steps,
                apply_temperature=in_kernel_temperature,
                sampled=draft_sampled.new_empty(
                    num_reqs, self.num_speculative_steps + 1, dtype=torch.int64
                ),
                num_sampled=draft_sampled.new_empty(num_reqs, dtype=torch.int32),
                coupled=True,
            )
        else:
            sampled, num_sampled = rejection_sample(
                processed_logits,
                draft_logits,
                draft_sampled,
                cu_num_logits,
                pos,
                idx_mapping,
                expanded_idx_mapping,
                expanded_local_pos,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                self.num_speculative_steps,
                self.synthetic_conditional_rates,
                use_fp64=self.sampler.use_fp64_gumbel,
                use_block_verification=self.use_block_verification,
                dead_row_cut=dead_row_cut,
                kernel_steps=kernel_steps,
                **({"apply_temperature": True} if in_kernel_temperature else {}),
                **self._watermarking_kwargs(
                    draft_sampled, expanded_idx_mapping, expanded_local_pos
                ),
            )
        if cut is not None:
            assert self.sink is not None and sink is not None
            sink.alternates = self.sink.alternates_of(
                processed_logits,
                cu_num_logits,
                num_sampled,
                sampled,
                draft_sampled,
                idx_mapping,
                self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu,
                pos,
                # A draft that lost to the target's own draw stays a candidate.
                mask_rejected_draft=not shared_noise,
                dead_cut=(
                    dead_row_cut
                    if self.use_block_verification and not shared_noise
                    else None
                ),
            )
            cut.restore()
        return processed_logits, sampled, num_sampled

    def _verify_in_chunks(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | torch.Tensor | None,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        max_chunk_logits: int,
        logprobs_dims: tuple[int, int] | None,
        dead_row_cut: torch.Tensor | None = None,
        sink_flags: torch.Tensor | None = None,
        sink_alternates: list[SinkAlternates] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, LogprobsTensors | None]:
        cu_num_logits_np = input_batch.cu_num_logits_np
        use_processed_logits = self.sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
        num_reqs = input_batch.num_reqs
        kernel_steps = None
        drafts = input_batch.num_draft_tokens_per_req
        if self.num_draft_steps < self.num_speculative_steps and (
            drafts is None
            or min(int(drafts.max(initial=0)), input_batch.num_draft_tokens)
            <= self.num_draft_steps
        ):
            kernel_steps = self.num_draft_steps

        if logits.shape[0] <= max_chunk_logits:
            request_chunks: Iterable[tuple[int, int]] = ((0, num_reqs),)
        else:
            assert not self.enable_adaptive_verification
            request_chunks = _iter_request_chunks(cu_num_logits_np, max_chunk_logits)

        sampled_chunks: list[torch.Tensor] = []
        num_sampled_chunks: list[torch.Tensor] = []
        logprobs_chunks: list[LogprobsTensors] = []
        alternates_chunks: list[SinkAlternates] = (
            sink_alternates if sink_alternates is not None else []
        )

        for start, end in request_chunks:
            lo = int(cu_num_logits_np[start])
            hi = int(cu_num_logits_np[end])
            chunk_cu_num_logits_np = cu_num_logits_np[start : end + 1] - lo
            if lo == 0:
                chunk_cu_num_logits = input_batch.cu_num_logits[start : end + 1]
            else:
                chunk_cu_num_logits = async_tensor_h2d(
                    chunk_cu_num_logits_np, device=input_batch.cu_num_logits.device
                )
            sink = None if sink_flags is None else _SinkChunk(sink_flags[lo:hi])
            processed_logits, sampled, num_sampled = self._verify(
                logits[lo:hi],
                draft_logits,
                draft_sampled[lo:hi],
                pos[lo:hi],
                chunk_cu_num_logits,
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                None if dead_row_cut is None else dead_row_cut[start:end],
                sink,
                kernel_steps,
            )
            if sink is not None:
                alternates = sink.alternates
                assert self.sink is not None and alternates is not None
                if logprobs_dims is not None:
                    alternates_chunks.append(
                        self.sink.alternate_logprobs_of(
                            processed_logits if use_processed_logits else logits[lo:hi],
                            chunk_cu_num_logits,
                            num_sampled,
                            alternates,
                            logits_mode=self.sampler.logprobs_mode
                            in ("raw_logits", "processed_logits"),
                        )
                    )
                else:
                    alternates_chunks.append(SinkAlternates(alternates))
            chunk_logprobs = self._get_logprobs_tensors(
                sampled,
                num_sampled,
                processed_logits if use_processed_logits else logits[lo:hi],
                chunk_cu_num_logits,
                chunk_cu_num_logits_np,
                input_batch.expanded_idx_mapping[lo:hi],
                logprobs_dims,
            )
            if chunk_logprobs is not None:
                logprobs_chunks.append(chunk_logprobs)
            del processed_logits
            sampled_chunks.append(sampled)
            num_sampled_chunks.append(num_sampled)

        if len(sampled_chunks) == 1:
            logprobs_tensors = logprobs_chunks[0] if logprobs_chunks else None
            return sampled_chunks[0], num_sampled_chunks[0], logprobs_tensors

        logprobs_tensors = None
        if logprobs_chunks:
            expanded_logits = logits.shape[0] != input_batch.num_reqs
            logprobs_tensors = LogprobsTensors.cat(
                logprobs_chunks,
                cu_num_generated_tokens=(
                    cu_num_logits_np.tolist() if expanded_logits else None
                ),
            )

        sampled = torch.cat(sampled_chunks)
        num_sampled = torch.cat(num_sampled_chunks)
        return sampled, num_sampled, logprobs_tensors

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | torch.Tensor | None = None,
        dead_row_cut: torch.Tensor | None = None,
        sink_flags: torch.Tensor | None = None,
    ) -> SamplerOutput:
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None

        draft_sampled, pos = logits_rows(input_batch)

        logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        chunk_logit_limit = get_max_chunk_logits(logits.shape[1])
        sink_rejection = sink_flags is not None and self.sink is not None
        alternates_chunks: list[SinkAlternates] = []
        sampled, num_sampled, logprobs_tensors = self._verify_in_chunks(
            logits,
            input_batch,
            draft_logits,
            draft_sampled,
            pos,
            chunk_logit_limit,
            logprobs_dims,
            dead_row_cut,
            sink_flags if sink_rejection else None,
            alternates_chunks,
        )
        alternates = None
        if len(alternates_chunks) == 1:
            alternates = alternates_chunks[0]
        elif alternates_chunks:
            first = alternates_chunks[0]
            alternates = SinkAlternates(
                torch.cat([a.tokens for a in alternates_chunks]),
                torch.cat([a.logprobs for a in alternates_chunks])  # type: ignore[misc]
                if first.logprobs is not None
                else None,
                torch.cat([a.ranks for a in alternates_chunks])  # type: ignore[misc]
                if first.ranks is not None
                else None,
            )

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            dead_row_cut=dead_row_cut,
        )

        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sink_alternates=alternates,
        )
