# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of ``num_speculative_tokens`` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly ``N =
    num_speculative_tokens`` query tokens (anchor + N-1 noise), NOT ``1 + N``.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and ``sample_pos = query_pos + 1``
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the ``sample_from_anchor`` path in the shared prepare-inputs kernel.
    Speculators-format checkpoints instead use the DFlash ``1 + N`` fill-in
    layout (anchor is the bonus token).
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.gpu.async_utils import stream as async_stream
from spark_ds41.lite import COUPLED_DRAFT_DIVISOR, get_lite_config
from spark_ds41.sampling import tilelang_inputs
from spark_ds41.sampling.gumbel import gumbel_sample
from spark_ds41.spec_decode.dflash import (
    DFlashSpeculator,
    DraftBlockTableLayout,
)
from spark_ds41.spec_decode.dspark_greedy import (
    greedy_markov_shard_pair,
    markov_anchor_embed,
    register_greedy_markov_shard_pair_warmup,
    register_sample_greedy_markov_warmup,
    register_select_first_argmax_warmup,
    sample_greedy_markov,
    scratch_shape,
    select_first_argmax,
)


def _use_fused_markov_greedy_step(tp_size: int, step: int, num_reqs: int) -> bool:
    """Whether draft position ``step`` fuses the Markov bias GEMM and shard
    argmax into one kernel or projects ``markov_bias_local`` and reduces with
    ``greedy_markov_shard_pair``.

    On TP == 1 the full 129,280-row Markov W2 exceeds GB10's L2 cache, so the
    fused projection wins at every step and batch size. On multi-rank TP (TP3 /
    TP4), each rank's 12-bit packed W2 shard (16.55 MB / 12.40 MB) stays L2-hot
    after position 0; unfused GEMM + ``greedy_markov_shard_pair`` is faster on
    L2-hot steps (``step >= 1``) and at ``num_reqs <= 2`` on position 0.
    """
    return tp_size <= 1 or (step == 0 and num_reqs >= 3)
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)

# Dynamic DSpark draft depth (5 <-> 7): when configured with >5 speculative
# steps (e.g. 7), default to 5-step drafting across all concurrencies and widen
# to full depth (7) on small batches (num_reqs <= 4) once an active decode
# request sustains >= _DYNAMIC_WIDE_STREAK consecutive steps accepting all base
# drafts (num_sampled >= base + 1). A 3-slot async D2H ring matches
# async_scheduling pipeline depth (2) so draining slot (t - 2) never stalls the
# CPU on in-flight GPU step (t - 1).
_DYNAMIC_BASE_DRAFT_STEPS = 5
_DYNAMIC_MAX_WIDE_REQS = 4
_DYNAMIC_WIDE_STREAK = 2
_ACCEPT_RING_SIZE = 3


def _needs_logits_for_acceptance(speculator: "DSparkSpeculator") -> bool:
    """Whether ``acceptance_estimator`` reads full vocabulary draft logits.

    When ``use_confidence_head`` is true, the estimator calibrates the scalar
    confidence head output instead of reducing draft logits, so local and
    vocabulary-parallel greedy draft reductions remain eligible.
    """
    return (
        getattr(speculator, "acceptance_estimator", None) is not None
        and not getattr(speculator, "use_confidence_head", False)
    )


def _resolve_active_spec_steps(
    speculator: "DSparkSpeculator", num_speculative_tokens: int | None
) -> int:
    """Clamp dynamic speculative token count to ``[1, num_speculative_steps]``."""
    n_spec = speculator.num_speculative_steps
    if num_speculative_tokens is None:
        return n_spec
    return max(1, min(int(num_speculative_tokens), n_spec))


def _select_sample_hidden(
    speculator: "DSparkSpeculator",
    head_hidden: torch.Tensor,
    num_reqs: int,
    active_steps: int,
    *,
    compact_query: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return per-(req, active_step) hidden states before the base draft lm_head."""
    n_spec = speculator.num_speculative_steps
    num_sample = num_reqs * (active_steps if compact_query else n_spec)
    sample_from_anchor = getattr(speculator, "sample_from_anchor", False)
    if compact_query or active_steps == n_spec:
        sample_hidden = (
            head_hidden[:num_sample]
            if sample_from_anchor
            else tilelang_inputs.gather_hidden_rows(
                head_hidden, speculator.sample_indices[:num_sample]
            )
        )
        return sample_hidden, None
    if sample_from_anchor:
        conf_sample_hidden = head_hidden[:num_sample]
        sample_hidden = (
            conf_sample_hidden.view(num_reqs, n_spec, -1)[:, :active_steps]
            .reshape(num_reqs * active_steps, -1)
            .contiguous()
        )
        return sample_hidden, conf_sample_hidden
    active_indices = (
        speculator.sample_indices[:num_sample]
        .view(num_reqs, n_spec)[:, :active_steps]
        .reshape(-1)
        .contiguous()
    )
    return tilelang_inputs.gather_hidden_rows(head_hidden, active_indices), None


def _compute_confidence_probs(
    speculator: "DSparkSpeculator",
    head_hidden: torch.Tensor,
    sample_hidden: torch.Tensor,
    conf_sample_hidden: torch.Tensor | None,
    confidence_embeds: torch.Tensor | None,
    confidence_markov_embeds: list[torch.Tensor],
    num_reqs: int,
    active_steps: int,
    margins: torch.Tensor | None = None,
    *,
    compact_query: bool = False,
) -> None:
    """Evaluate and calibrate DSpark confidence probabilities over active draft steps.
    ``margins`` ([num_reqs, active_steps or n_spec] FP32): this step's top-2 draft
    logit margins, when the step measured them and the head calibrates on them."""
    n_spec = speculator.num_speculative_steps
    truncated = active_steps < n_spec
    if compact_query and truncated:
        num_active = num_reqs * active_steps
        if confidence_embeds is not None:
            conf_embeds = confidence_embeds.flatten(0, 1)
        else:
            conf_embeds = torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1)
        conf_hidden = sample_hidden
        conf_idx_mapping = speculator.sample_idx_mapping[:num_active]
        conf_out = speculator.draft_token_confidence_probs[:num_reqs].view(-1)
        estimator = getattr(speculator, "acceptance_estimator", None)
        if estimator is not None and hasattr(
            speculator.model, "compute_and_calibrate_confidence"
        ):
            speculator.model.compute_and_calibrate_confidence(
                conf_hidden,
                conf_embeds,
                conf_out,
                estimator,
                conf_idx_mapping,
                **({} if margins is None else {"margins": margins.reshape(-1)}),
                active_steps=active_steps,
            )
        else:
            active_probs = speculator.model.compute_confidence(
                conf_hidden, conf_embeds
            )
            speculator.draft_token_confidence_probs[:num_reqs, :active_steps].copy_(
                active_probs.view(num_reqs, active_steps)
            )
            speculator.draft_token_confidence_probs[:num_reqs, active_steps:].zero_()
            if estimator is not None:
                full_idx = torch.full(
                    (num_reqs, n_spec),
                    -1,
                    dtype=conf_idx_mapping.dtype,
                    device=conf_idx_mapping.device,
                )
                full_idx[:, :active_steps].copy_(
                    conf_idx_mapping.view(num_reqs, active_steps)
                )
                estimator.calibrate_confidence_probs(
                    speculator.draft_token_confidence_probs[:num_reqs],
                    full_idx.reshape(-1),
                )
        speculator.draft_token_confidence_probs[:num_reqs, active_steps:].zero_()
        return

    num_sample = num_reqs * n_spec
    if confidence_embeds is not None:
        conf_embeds = confidence_embeds.flatten(0, 1)
    else:
        stacked = torch.stack(confidence_markov_embeds, dim=1)
        if not truncated:
            conf_embeds = stacked.flatten(0, 1)
        else:
            padded = torch.zeros(
                (num_reqs, n_spec, stacked.shape[-1]),
                dtype=stacked.dtype,
                device=stacked.device,
            )
            padded[:, :active_steps].copy_(stacked)
            conf_embeds = padded.flatten(0, 1)

    if not truncated:
        conf_hidden = sample_hidden
        conf_idx_mapping = speculator.sample_idx_mapping[:num_sample]
    else:
        conf_hidden = (
            conf_sample_hidden
            if conf_sample_hidden is not None
            else tilelang_inputs.gather_hidden_rows(
                head_hidden, speculator.sample_indices[:num_sample]
            )
        )
        # Mask tail slots to -1 so calibration neither writes tail features nor predictions.
        conf_idx_mapping = speculator.sample_idx_mapping[:num_sample].clone()
        conf_idx_mapping.view(num_reqs, n_spec)[:, active_steps:].fill_(-1)

    conf_out = speculator.draft_token_confidence_probs[:num_reqs].view(-1)
    estimator = getattr(speculator, "acceptance_estimator", None)
    if estimator is not None and hasattr(
        speculator.model, "compute_and_calibrate_confidence"
    ):
        speculator.model.compute_and_calibrate_confidence(
            conf_hidden,
            conf_embeds,
            conf_out,
            estimator,
            conf_idx_mapping,
            **({} if margins is None else {"margins": margins.reshape(-1)}),
        )
    else:
        speculator.model.compute_confidence(
            conf_hidden,
            conf_embeds,
            out=conf_out,
        )
        if estimator is not None:
            estimator.calibrate_confidence_probs(
                speculator.draft_token_confidence_probs[:num_reqs],
                conf_idx_mapping,
            )
    if truncated:
        speculator.draft_token_confidence_probs[:num_reqs, active_steps:].zero_()


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"
    # The step's own cut, where the forward may have lowered it (spec_decode.mid_cut).
    mid_cut_before: torch.Tensor | None = None

    def _can_replay_truncated_graph(self) -> bool:
        return self.draft_logits is None and not _needs_logits_for_acceptance(self)

    def _supports_dynamic_draft_depth(self) -> bool:
        """Whether dynamic 5 <-> N draft-depth switching is active."""
        return (
            self.num_speculative_steps > _DYNAMIC_BASE_DRAFT_STEPS
            and self.draft_logits is None
            and not _needs_logits_for_acceptance(self)
        )

    def _cudagraph_decode_query_lens(self) -> dict[int, int]:
        max_seqs = self.vllm_config.scheduler_config.max_num_seqs
        if not self._supports_dynamic_draft_depth():
            return {self.num_query_per_req: max_seqs}
        base_q = (
            self._base_draft_steps
            if getattr(self, "sample_from_anchor", False)
            else 1 + self._base_draft_steps
        )
        return {
            base_q: max_seqs,
            self.num_query_per_req: min(self._dynamic_max_wide_reqs, max_seqs),
        }

    def _init_dynamic_draft_depth_state(self, device: torch.device) -> None:
        self._base_draft_steps = min(
            _DYNAMIC_BASE_DRAFT_STEPS, self.num_speculative_steps
        )
        self._coupled_temperature = torch.zeros(
            self.max_num_reqs, dtype=torch.float32, device=device
        )
        self._has_coupled_temp = False
        self._dynamic_max_wide_reqs = min(_DYNAMIC_MAX_WIDE_REQS, self.max_num_reqs)
        self._slot_accept_streak = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._slot_wide_draft = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._lite_slot_mask = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._coupled_host_ring: torch.Tensor | None = (
            torch.zeros((4, self.max_num_reqs), dtype=torch.float32, pin_memory=True)
            if device.type == "cuda"
            else None
        )
        self._coupled_ring_idx: int = 0
        self._slot_draft_depth = np.full(
            self.max_num_reqs, self._base_draft_steps, dtype=np.int32
        )
        self._accept_ring_idx = 0
        self._accept_pending_n = [0] * _ACCEPT_RING_SIZE
        self._accept_pending_slots: list[np.ndarray | None] = [
            None
        ] * _ACCEPT_RING_SIZE
        self._accept_slot_resets: list[list[int]] = [
            [] for _ in range(_ACCEPT_RING_SIZE)
        ]
        # A rank-local streak can dispatch different numbers of Markov
        # collectives. Keep rank zero's counts separate from sampler output.
        parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        self._share_accept_counts = getattr(parallel, "tensor_parallel_size", 1) > 1
        self._accept_device_ring: torch.Tensor | None = None
        if self.num_speculative_steps > _DYNAMIC_BASE_DRAFT_STEPS:
            # One fixed, aligned message per observation, including small batches.
            width = (self.max_num_reqs + 3) // 4 * 4
            self._accept_device_ring = torch.zeros(
                (_ACCEPT_RING_SIZE, width), dtype=torch.int32, device=device
            )
        self._accept_host_ring: torch.Tensor | None = None
        self._accept_copy_events: list[torch.cuda.Event] | None = None
        self._accept_copy_stream: torch.cuda.Stream | None = None
        if self.num_speculative_steps > _DYNAMIC_BASE_DRAFT_STEPS and device.type == "cuda":
            self._accept_host_ring = torch.empty(
                (_ACCEPT_RING_SIZE, self.max_num_reqs),
                dtype=torch.int32,
                pin_memory=True,
            )
            self._accept_copy_events = [
                torch.cuda.Event(blocking=False) for _ in range(_ACCEPT_RING_SIZE)
            ]
            self._accept_copy_stream = torch.cuda.Stream(device)

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        if hasattr(self, "_lite_slot_mask"):
            from spark_ds41 import lite

            self._lite_slot_mask[req_index] = lite.is_marked(
                getattr(new_req_data, "sampling_params", None)
            )
        if hasattr(self, "_slot_wide_draft"):
            self._slot_accept_streak[req_index] = 0
            self._slot_wide_draft[req_index] = False
            self._slot_draft_depth[req_index] = self._base_draft_steps
            for ring_slot, pending_n in enumerate(self._accept_pending_n):
                if pending_n > 0:
                    self._accept_slot_resets[ring_slot].append(int(req_index))

    def reset_state(self) -> None:
        super().reset_state()
        if hasattr(self, "_lite_slot_mask"):
            self._lite_slot_mask.fill(False)
        if hasattr(self, "_slot_wide_draft"):
            # Rewinding the ring discards the usual per-slot event wait.
            if self._accept_copy_stream is not None and any(self._accept_pending_n):
                with gpu_sync_allowed():
                    self._accept_copy_stream.synchronize()
            self._slot_accept_streak.fill(0)
            self._slot_wide_draft.fill(False)
            self._slot_draft_depth.fill(self._base_draft_steps)
            self._accept_ring_idx = 0
            self._accept_pending_n = [0] * _ACCEPT_RING_SIZE
            self._accept_pending_slots = [None] * _ACCEPT_RING_SIZE
            self._accept_slot_resets = [[] for _ in range(_ACCEPT_RING_SIZE)]

    def get_slot_draft_depths(self, slots: np.ndarray) -> np.ndarray:
        """Return each slot's last proposed DSpark draft depth (5 or 7), TP-identical."""
        return self._slot_draft_depth[slots]

    def _apply_dynamic_draft_observations(
        self, slots: np.ndarray, ns_np: np.ndarray, threshold: int
    ) -> None:
        valid = slots >= 0
        if not np.any(valid):
            return
        v_slots = slots[valid]
        hits = ns_np[valid] >= threshold
        streaks = self._slot_accept_streak[v_slots]
        streaks = np.where(hits, streaks + 1, 0)
        self._slot_accept_streak[v_slots] = streaks
        self._slot_wide_draft[v_slots] = streaks >= _DYNAMIC_WIDE_STREAK

    def _observe_dynamic_draft_streak(
        self, input_batch: Any, num_sampled: torch.Tensor
    ) -> None:
        """Track all-base-accepted streaks from a common TP observation."""
        if not hasattr(
            self, "_slot_wide_draft"
        ) or not self._supports_dynamic_draft_depth():
            return
        num_reqs = int(getattr(input_batch, "num_reqs", 0))
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        threshold = self._base_draft_steps + 1  # 1 bonus + >= 5 accepted drafts
        write_idx = self._accept_ring_idx
        assert self._accept_device_ring is not None
        snapshot = self._accept_device_ring[write_idx]
        if num_reqs > 0 and idx_np is not None:
            # Copy on the producer stream. The side stream may still be
            # reading these counts when the sampler reuses its output.
            snapshot[:num_reqs].copy_(num_sampled[:num_reqs])
            if self._share_accept_counts:
                get_tp_group().broadcast(snapshot, src=0)
        if (
            self._accept_host_ring is None
            or self._accept_copy_events is None
            or self._accept_copy_stream is None
            or not num_sampled.is_cuda
        ):
            if num_reqs > 0 and idx_np is not None:
                ns_np = snapshot[:num_reqs].cpu().numpy()
                slots = np.asarray(idx_np[:num_reqs], dtype=np.intp)
                self._apply_dynamic_draft_observations(slots, ns_np, threshold)
            return

        # 3-slot ring: write_idx holds step t; ready_idx = (write_idx + 1) % 3
        # holds step t - 2, which completed before EngineCore scheduled step t
        # under async_scheduling=True (pipeline depth 2), so synchronize() never
        # stalls on in-flight GPU work.
        ready_idx = (write_idx + 1) % _ACCEPT_RING_SIZE
        pending_n = self._accept_pending_n[ready_idx]
        if pending_n > 0:
            with gpu_sync_allowed():
                self._accept_copy_events[ready_idx].synchronize()
            prev_slots = self._accept_pending_slots[ready_idx]
            if prev_slots is not None:
                ns_np = self._accept_host_ring[ready_idx, :pending_n].numpy()
                self._apply_dynamic_draft_observations(prev_slots, ns_np, threshold)
            resets = self._accept_slot_resets[ready_idx]
            if resets:
                self._slot_accept_streak[resets] = 0
                self._slot_wide_draft[resets] = False
                resets.clear()
            self._accept_pending_n[ready_idx] = 0
            self._accept_pending_slots[ready_idx] = None

        self._accept_slot_resets[write_idx].clear()
        if num_reqs > 0 and idx_np is not None:
            current_stream = torch.cuda.current_stream(num_sampled.device)
            self._accept_copy_stream.wait_stream(current_stream)
            with async_stream(self._accept_copy_stream, current_stream):
                self._accept_host_ring[write_idx, :num_reqs].copy_(
                    snapshot[:num_reqs], non_blocking=True
                )
                self._accept_copy_events[write_idx].record()
            self._accept_pending_n[write_idx] = num_reqs
            self._accept_pending_slots[write_idx] = np.asarray(
                idx_np[:num_reqs], dtype=np.intp
            ).copy()
        else:
            self._accept_pending_n[write_idx] = 0
            self._accept_pending_slots[write_idx] = None
        self._accept_ring_idx = ready_idx

    def _choose_dynamic_draft_steps(
        self, input_batch: Any, requested_steps: int | None
    ) -> int:
        max_steps = _resolve_active_spec_steps(self, requested_steps)
        if not self._supports_dynamic_draft_depth() or not hasattr(
            self, "_slot_wide_draft"
        ):
            return max_steps
        if max_steps <= self._base_draft_steps:
            return max_steps
        num_reqs = int(getattr(input_batch, "num_reqs", 0))
        if num_reqs <= 0 or num_reqs > self._dynamic_max_wide_reqs:
            return self._base_draft_steps
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if idx_np is None:
            return self._base_draft_steps
        slots = np.asarray(idx_np[:num_reqs], dtype=np.intp)
        is_prefilling = getattr(input_batch, "is_prefilling_np", None)
        if is_prefilling is not None:
            decode_mask = (slots >= 0) & ~np.asarray(
                is_prefilling[:num_reqs], dtype=bool
            )
            if not np.any(decode_mask):
                return self._base_draft_steps
            slots = slots[decode_mask]
        else:
            slots = slots[slots >= 0]
        if slots.size == 0:
            return self._base_draft_steps
        if bool(np.any(self._slot_wide_draft[slots])):
            return max_steps
        return self._base_draft_steps

    def _resolve_propose_spec_steps(
        self,
        input_batch: Any,
        num_speculative_tokens: int | None,
        *,
        dummy_run: bool = False,
    ) -> int:
        if num_speculative_tokens == 0:
            return 0
        if dummy_run:
            return _resolve_active_spec_steps(self, num_speculative_tokens)
        return self._choose_dynamic_draft_steps(input_batch, num_speculative_tokens)

    def _record_proposed_draft_depth(
        self, input_batch: Any, active_spec: int
    ) -> None:
        if not hasattr(self, "_slot_draft_depth") or active_spec <= 0:
            return
        num_reqs = int(getattr(input_batch, "num_reqs", 0))
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if num_reqs <= 0 or idx_np is None:
            return
        slots = np.asarray(idx_np[:num_reqs], dtype=np.intp)
        valid = slots >= 0
        if np.any(valid):
            self._slot_draft_depth[slots[valid]] = int(active_spec)

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # Whether to sample from the anchor position. When True, uses anchor-as-first
        # (N slots, each position predicts the next token). When False, uses 1+N
        # fill-in block (anchor is a bonus token).
        self.sample_from_anchor = getattr(
            self.draft_model_config.hf_config, "sample_from_anchor", True
        )
        if self.sample_from_anchor:
            self.num_query_per_req = self.num_speculative_steps
        else:
            self.num_query_per_req = 1 + self.num_speculative_steps

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). Reuse DFlashSpeculator's buffer when the
        # draft width matches the target width (e.g. DeepSeek-V4.1-Flash), and
        # release the base allocation before reallocating when widths differ so
        # two max_num_tokens buffers never coexist.
        draft_hidden = self.draft_model_config.get_hidden_size()
        if (
            self.hidden_states.shape != (self.max_num_tokens, draft_hidden)
            or self.hidden_states.dtype != self.dtype
        ):
            self.hidden_states = torch.empty(0, dtype=self.dtype, device=device)
            self.hidden_states = torch.zeros(
                self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
            )

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )
        self._init_dynamic_draft_depth_state(device)
        self._anchor_idx_by_q: dict[int, torch.Tensor] = {
            self.num_query_per_req: self._anchor_idx
        }
        base_q = (
            self._base_draft_steps
            if self.sample_from_anchor
            else 1 + self._base_draft_steps
        )
        if base_q not in self._anchor_idx_by_q:
            self._anchor_idx_by_q[base_q] = (
                torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
                * base_q
            )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None
        self._draft_topk: int | None = getattr(
            self.draft_model_config.hf_config, "dspark_draft_topk", None
        )

        self.use_confidence_head: bool = False
        self._top2_branch_margin: float = float(
            getattr(
                self.draft_model_config.hf_config,
                "dspark_top2_branch_margin",
                0.0,
            )
        )
        self._top2_branch_weight: float = float(
            getattr(
                self.draft_model_config.hf_config,
                "dspark_top2_branch_weight",
                1.0,
            )
        )
        # The greedy steps always report each draft's runner-up: the confidence head
        # calibrates on the top-2 margin (tilelang/confidence.py). With a zero branch
        # margin the runner-up changes no draft.
        self._enable_top2_branch: bool = True
        # Set by ``load_model``: whether the draft steps measure the margin and the
        # head takes it.
        self._confidence_margin: bool = False
        draft_vocab = max(
            self.draft_model_config.hf_config.vocab_size,
            getattr(self.draft_model_config.hf_config, "draft_vocab_size", None) or 0,
        )
        shape = scratch_shape(
            self.max_num_reqs, draft_vocab, top2=self._enable_top2_branch
        )
        self._greedy_partial_values = torch.empty(
            shape, dtype=torch.float32, device=device
        )
        self._greedy_partial_indices = torch.empty(
            shape, dtype=torch.int32, device=device
        )
        # Per-request (max, global index) of this rank's vocabulary shard,
        # for vocabulary-parallel greedy drafts.
        # (value, index) and two slack columns (used for shard runner-up
        # (second_value, second_index) when top-2 branch tracking is enabled):
        # 16-byte rows, which the one-shot all-gather writes in place.
        self._greedy_shard_pairs = torch.zeros(
            (self.max_num_reqs, 4), dtype=torch.float32, device=device
        )
        self.draft_runner_up_tokens = torch.zeros_like(self.draft_tokens)
        self._draft_top2_margins_flat = torch.zeros(
            self.max_num_reqs * self.num_speculative_steps,
            dtype=torch.float32,
            device=device,
        )
        self.draft_top2_margins = self._draft_top2_margins_flat.view(
            self.max_num_reqs, self.num_speculative_steps
        )
        # The vocabulary-parallel greedy steps' Markov embeddings, which the
        # anchor lookup and each step's selection write (with a replicated BF16
        # W1): the next step's rows, and every step's in the (request, step)
        # order the confidence head reads.
        rank = getattr(self.draft_model_config.hf_config, "dspark_markov_rank", 0)
        self._markov_step_embed = torch.empty(
            (self.max_num_reqs, rank), dtype=torch.bfloat16, device=device
        )
        self._markov_confidence_embeds_flat = torch.empty(
            (self.max_num_reqs * self.num_speculative_steps, rank),
            dtype=torch.bfloat16,
            device=device,
        )
        self._markov_confidence_embeds = self._markov_confidence_embeds_flat.view(
            self.max_num_reqs, self.num_speculative_steps, rank
        )
        self._markov_conf_weight = torch.zeros(
            rank, dtype=torch.float32, device=device
        )
        logger.info_once("DSpark pre-drafting Markov head truncation enabled")

    @property
    def attn_vllm_config(self) -> VllmConfig:
        config = super().attn_vllm_config
        if self.draft_model_config.hf_config.model_type != "glm53_dspark":
            return config
        # The draft's sliding-window MLA geometry differs from the GLM verifier.
        config.model_config = self.draft_model_config
        config.quant_config = None
        config.attention_config = replace(
            config.attention_config,
            backend=self.speculative_config.attention_backend,
        )
        if self.speculative_config.kv_cache_dtype is not None:
            config.cache_config = replace(
                config.cache_config,
                cache_dtype=self.speculative_config.kv_cache_dtype,
            )
        return config

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        bind_auxiliary_stream = getattr(model, "bind_target_auxiliary_stream", None)
        if callable(bind_auxiliary_stream):
            bind_auxiliary_stream(target_model, self.hidden_states)
        set_mask = getattr(model, "set_mask_token_id", None)
        if callable(set_mask) and self.parallel_drafting_token_id is not None:
            set_mask(self.parallel_drafting_token_id)
        # Reduced draft vocab: probabilistic rejection sampling indexes draft
        # logits by target id, so precompute the draft->target column map and a
        # scratch buffer to scatter logits into target vocab before sampling.
        if self.draft_logits is not None and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            # -inf once; the per-step scatter overwrites the draft->target
            # columns. Kept separate from draft_logits to avoid aliasing.
            self._draft_scatter_buf = torch.full(
                (self.max_num_reqs, self.vocab_size),
                float("-inf"),
                dtype=self.draft_logits.dtype,
                device=self.device,
            )
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and getattr(model.model, "confidence_head", None) is not None
        )
        # Keep the online acceptance estimator active when a trained confidence
        # head is present so it calibrates the head's per-position survival and
        # slope from observed target verification outcomes. Instantiate Spark's
        # calibrated estimator in load_model() instead of base DraftModelSpeculator.
        self._dspark_use_acceptance_estimator = self.enable_adaptive_verification
        self.use_acceptance_estimator = False
        head = getattr(model.model, "confidence_head", None)
        proj = getattr(head, "proj", None)
        weight = getattr(proj, "weight", None)
        rank = self._markov_step_embed.shape[1]
        hidden = self.hidden_states.shape[1]
        if (
            weight is not None
            and weight.dtype == torch.float32
            and weight.numel() == hidden + rank
            and rank > 0
        ):
            self._markov_conf_weight = weight.view(-1)[hidden:].contiguous()
        return model

    def load_model(self, target_model: torch.nn.Module) -> None:
        from spark_ds41.spec_decode.acceptance_estimator import (
            OnlineAcceptanceEstimator as SparkOnlineAcceptanceEstimator,
        )

        super().load_model(target_model)
        self.use_acceptance_estimator = bool(
            getattr(self, "_dspark_use_acceptance_estimator", False)
        )
        if self.use_acceptance_estimator:
            if not self.use_confidence_head and self.use_local_argmax_reduction:
                raise ValueError(
                    "Adaptive verification without a confidence head estimates "
                    "per-position acceptance from the draft logits, which "
                    "use_local_argmax_reduction never materializes. Disable one "
                    "of them."
                )
            self.acceptance_estimator = SparkOnlineAcceptanceEstimator(
                self.max_num_reqs,
                self.num_speculative_steps,
                self.device,
            )
        if self.use_confidence_head and self.acceptance_estimator is not None:
            # The vocabulary-parallel greedy steps measure each draft's top-2 margin;
            # a head that takes it calibrates on it, from that feature's start.
            local_head = getattr(
                self.model, "supports_local_draft_argmax", lambda: False
            )()
            self._confidence_margin = bool(
                self._enable_top2_branch
                and self._vocab_parallel_greedy(local_head)
                and getattr(self.model, "confidence_takes_margin", False)
            )
            self.acceptance_estimator.reset_for_confidence_head(
                warm_start=True, with_margin=self._confidence_margin
            )

    def observe_verification(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        dead_row_cut: torch.Tensor | None = None,
        copy_int_state: torch.Tensor | None = None,
        sink_events: torch.Tensor | None = None,
    ) -> None:
        if self.acceptance_estimator is not None:
            # A draft the target dropped half way (mid_cut) counts as rejected, not as
            # unseen: the confidences would otherwise be fitted on survivors alone.
            if self.mid_cut_before is not None:
                dead_row_cut = self.mid_cut_before
            self.acceptance_estimator.step(
                idx_mapping,
                num_sampled,
                num_rejected,
                dead_row_cut=dead_row_cut,
                copy_int_state=copy_int_state,
                sink_events=sink_events,
            )

    def prepare_propose(
        self,
        input_batch: Any,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        sampler: Any,
        *,
        dead_row_cut: torch.Tensor | None = None,
        copy_int_state: torch.Tensor | None = None,
        sink_events: torch.Tensor | None = None,
    ) -> None:
        from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler

        self.observe_verification(
            input_batch.idx_mapping,
            num_sampled,
            num_rejected,
            dead_row_cut=dead_row_cut,
            copy_int_state=copy_int_state,
            sink_events=sink_events,
        )
        self._observe_dynamic_draft_streak(input_batch, num_sampled)
        self._update_coupled_temperature(input_batch, sampler)
        if isinstance(sampler, GPUWatermarkSampler):
            self.prepare_watermarking(sampler, input_batch.idx_mapping)
        if self.draft_logits is not None:
            self.draft_logits.prepare_propose()

    def _update_coupled_temperature(self, input_batch: Any, sampler: Any) -> None:
        """Populate ``self._coupled_temperature`` for coupled keyed Gumbel-Max drafting.

        Pure-temperature requests draft from the exact per-(seed, pos, vocab)
        Philox Gumbel noise their target token is drawn with, at their temperature
        over ``COUPLED_DRAFT_DIVISOR`` (lite's requests, over its ``gcouple_scale``);
        a sharper draft agrees with the target's draw more often. Greedy (T=0) and
        requests with non-temperature controls (top_p/top_k/penalties/logprobs/
        watermarks/fp64) stay at 0.0.
        """
        if not hasattr(self, "_coupled_temperature"):
            return
        from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler

        states = getattr(sampler, "sampling_states", None)
        temp_gpu = getattr(getattr(states, "temperature", None), "gpu", None)
        if temp_gpu is None:
            self._coupled_temperature.zero_()
            self._has_coupled_temp = False
            return
        use_coupled = (
            not isinstance(sampler, GPUWatermarkSampler)
            and not getattr(sampler, "use_fp64_gumbel", False)
            and self.draft_logits is None
        )
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if use_coupled and idx_np is not None and hasattr(sampler, "get_logprobs_dims"):
            if sampler.get_logprobs_dims(idx_np) is not None:
                use_coupled = False
        if not use_coupled:
            if self._has_coupled_temp:
                self._coupled_temperature.zero_()
                self._has_coupled_temp = False
            return
        n = min(self._coupled_temperature.shape[0], temp_gpu.shape[0])
        temp_np = getattr(getattr(states, "temperature", None), "np", None)
        if temp_np is not None and idx_np is not None and not bool(np.any(temp_np[idx_np] > 0.0)):
            if self._has_coupled_temp:
                self._coupled_temperature.zero_()
                self._has_coupled_temp = False
            return
        ctrl_flags = (
            getattr(
                sampler,
                "needs_full_vocab_logits_processing",
                getattr(sampler, "needs_non_temperature_logits_processing", None),
            )
            if idx_np is not None
            else None
        )
        has_ctrl = (
            ctrl_flags is not None
            and idx_np is not None
            and len(idx_np) > 0
            and bool(np.any(ctrl_flags[idx_np]))
        )
        lite_divisor = COUPLED_DRAFT_DIVISOR
        lite_mask = getattr(self, "_lite_slot_mask", None)
        if lite_mask is not None and idx_np is not None and np.any(lite_mask[idx_np]):
            lite_config = get_lite_config()
            if lite_config.enabled:
                lite_divisor = lite_config.speculative.gcouple_scale or 1.0
        # Lite's slots only need the host's way when their divisor is not everyone's.
        own_lite_divisor = lite_divisor != COUPLED_DRAFT_DIVISOR

        if has_ctrl or own_lite_divisor:
            if (
                self._coupled_temperature.is_cuda
                and torch.cuda.is_current_stream_capturing()
            ):
                return
            if temp_np is None and self._coupled_temperature.is_cuda:
                self._coupled_temperature.zero_()
                self._has_coupled_temp = False
                return
            cap = int(self._coupled_temperature.shape[0])
            src_np = (
                temp_np
                if temp_np is not None
                else temp_gpu[:n].detach().to("cpu").numpy()
            )
            if self._coupled_temperature.is_cuda:
                ring = getattr(self, "_coupled_host_ring", None)
                if ring is None or ring.shape[1] < cap:
                    ring = torch.zeros((4, cap), dtype=torch.float32, pin_memory=True)
                    self._coupled_host_ring = ring
                    self._coupled_ring_idx = 0
                rslot = (getattr(self, "_coupled_ring_idx", 0) + 1) & 3
                self._coupled_ring_idx = rslot
                host_np = ring.numpy()[rslot, :cap]
            else:
                host_np = np.empty(cap, dtype=np.float32)

            # Only this batch's slots: _has_coupled_temp describes them alone, so a
            # temperature left in another slot would outlive its request.
            host_np.fill(0.0)
            host_np[idx_np] = src_np[idx_np] / COUPLED_DRAFT_DIVISOR
            if own_lite_divisor:
                lite_slots = idx_np[lite_mask[idx_np]]
                host_np[lite_slots] = src_np[lite_slots] / lite_divisor
            if has_ctrl and idx_np is not None and ctrl_flags is not None:
                host_np[idx_np[ctrl_flags[idx_np]]] = 0.0
            if self._coupled_temperature.is_cuda:
                assert self._coupled_host_ring is not None
                self._coupled_temperature.copy_(
                    self._coupled_host_ring[self._coupled_ring_idx, :cap],
                    non_blocking=True,
                )
            else:
                self._coupled_temperature.copy_(torch.from_numpy(host_np))
            self._has_coupled_temp = bool(
                idx_np is not None and len(idx_np) > 0 and np.any(host_np[idx_np] > 0.0)
            )
            return

        torch.mul(
            temp_gpu[:n],
            1.0 / COUPLED_DRAFT_DIVISOR,
            out=self._coupled_temperature[:n],
        )
        if n < self._coupled_temperature.shape[0]:
            self._coupled_temperature[n:].zero_()
        if temp_np is not None and idx_np is not None:
            self._has_coupled_temp = bool(
                len(idx_np) > 0 and np.any(temp_np[idx_np] > 0.0)
            )
        else:
            self._has_coupled_temp = True

    @property
    def tp_invariant_confidence(self) -> bool:
        """Whether every TP rank computes bitwise-identical draft confidences
        when TP reductions are rank-ordered."""
        if not self.use_confidence_head:
            return False
        head = getattr(getattr(self.model, "model", None), "confidence_head", None)
        return bool(getattr(head, "tp_invariant", False))

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        if not getattr(self, "use_confidence_head", False):
            self._maybe_predict_acceptance(logits, idx_map, self._step_cols[step])
        if self.draft_logits is None:
            draft_ids = logits.argmax(dim=-1)
            return self.model.map_draft_to_target(draft_ids)

        # Probabilistic sampling and rejection operate in target-vocabulary
        # space. A reduced draft vocabulary is scattered into its target rows.
        if self._d2t_scatter_index is not None:
            assert self._draft_scatter_buf is not None
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._d2t_scatter_index, logits.to(buf.dtype))
            logits = buf

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sampled = gumbel_sample(
            logits,
            idx_map,
            self.temperature,
            self.seeds,
            sample_pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
        )
        if self.draft_watermarker is not None:
            sampled = self.draft_watermarker.sample(
                logits,
                sampled,
                idx_map,
                self.temperature,
            )
        return sampled

    def _vocab_parallel_greedy(self, local_head: bool) -> bool:
        """Whether greedy drafts over the full target vocabulary stay sharded:
        each rank reduces its shard and only (max, index) pairs are gathered."""
        return (
            not local_head
            and getattr(self.model, "vocab_parallel_greedy", False)
            and self.draft_logits is None
            and self.model.draft_id_to_target_id is None
            and not _needs_logits_for_acceptance(self)
        )

    def register_warmups(
        self, block_table_layouts: Sequence[DraftBlockTableLayout]
    ) -> None:
        """Also register the greedy reduction of each draft position: the
        vocabulary-parallel one's selection over the ranks' shard pairs (draft
        position ``i`` is column ``i`` of the draft tokens; the Markov head
        declares the fused projection that reduces each shard, and a head
        without one fails here); or the full-vocabulary one, when no logits
        cache, vocabulary map or estimator needs the logits."""
        super().register_warmups(block_table_layouts)
        est = getattr(self, "acceptance_estimator", None)
        if est is not None and hasattr(est, "register_warmups"):
            processor = getattr(self.model, "logits_processor", None)
            head_dt = (
                (processor.head_dtype or self.dtype)
                if processor is not None and hasattr(processor, "head_dtype")
                else self.dtype
            )
            est.register_warmups(
                needs_logits=_needs_logits_for_acceptance(self),
                logits_dtypes=tuple(dict.fromkeys((head_dt, self.dtype, torch.float32))),
            )
        local_head = getattr(self.model, "supports_local_draft_argmax", lambda: False)()
        if self._draft_topk is not None:
            if not getattr(self, "sample_from_anchor", False):
                tilelang_inputs.declare(
                    lambda: tilelang_inputs.gather_hidden_rows_calls(
                        self.hidden_states.dtype, self.hidden_states.shape[1]
                    )
                )
            if self._can_sample_sparse_topk():
                from spark_ds41.sampling import tilelang_sampling

                processor = getattr(self.model, "logits_processor", None)
                logits_dtype = (
                    (processor.head_dtype or self.dtype)
                    if processor is not None and hasattr(processor, "head_dtype")
                    else self.dtype
                )
                cache_dtype = (
                    self.draft_logits.dtype if self.draft_logits is not None else None
                )
                col_dtype = (
                    self._step_cols.dtype if self.draft_logits is not None else None
                )
                topk = int(self._draft_topk)
                tilelang_sampling.declare(
                    lambda: tilelang_sampling.topk_drafting_calls(
                        logits_dtype,
                        cache_dtype,
                        col_dtype,
                        False,
                        topk,
                    )
                )
            return
        if not self._vocab_parallel_greedy(local_head):
            processor = getattr(self.model, "logits_processor", None)
            if (
                not local_head
                and processor is not None
                and self.draft_logits is None
                and self.model.draft_id_to_target_id is None
                and not _needs_logits_for_acceptance(self)
            ):
                register_sample_greedy_markov_warmup(
                    dtype=(processor.head_dtype or self.dtype), output_dtype=self.draft_tokens.dtype
                )
            return
        if not self.model.fuses_markov_greedy:
            raise RuntimeError(
                "Vocabulary-parallel greedy drafts reduce each shard in the Markov "
                "projection's epilogue, which only a TileLang packed or BF16 Markov "
                "head without a logit scale or soft cap declares"
            )
        prep_accel = getattr(self.model, "prepare_drafter_accelerated_heads", None)
        accel_ready = bool(callable(prep_accel) and prep_accel())
        n_spec = self.num_speculative_steps
        use_top2 = self._enable_top2_branch
        tp_size = get_tensor_model_parallel_world_size()
        has_local_layout = hasattr(self.model, "draft_logits_local_layout")
        if not accel_ready and tp_size > 1 and has_local_layout:
            vocab_start, shard_vocab = self.model.draft_vocab_shard
            dtype, head_width, markov_width = self.model.draft_logits_local_layout
            step_counts = (
                dict.fromkeys((self._base_draft_steps, n_spec))
                if self._supports_dynamic_draft_depth()
                else (n_spec,)
            )
            for step_count in step_counts:
                for i in range(step_count):
                    register_greedy_markov_shard_pair_warmup(
                        base_dtype=dtype,
                        base_stride=step_count * head_width,
                        base_aligned=i * head_width * dtype.itemsize % 16 == 0,
                        bias_dtype=dtype,
                        bias_stride=markov_width,
                        vocab=shard_vocab,
                        vocab_start=vocab_start,
                        top2=use_top2,
                    )
        for i in range(n_spec):
            register_select_first_argmax_warmup(
                ranks=get_tensor_model_parallel_world_size(),
                output_dtype=self.draft_tokens.dtype,
                output_stride=self.draft_tokens.stride(0),
                output_aligned=i * self.draft_tokens.element_size() % 16 == 0,
                top2=use_top2,
            )
        if not getattr(self, "sample_from_anchor", False):
            tilelang_inputs.declare(
                lambda: tilelang_inputs.gather_hidden_rows_calls(
                    self.hidden_states.dtype, self.hidden_states.shape[1]
                )
            )
        table = self._markov_table()
        if table is not None:
            from spark_ds41.sampling import tilelang_sampling

            ids_dtype = self.input_buffers.input_ids.dtype
            tilelang_sampling.declare(
                lambda: tilelang_sampling.markov_embed_calls(
                    ids_dtype,
                    self._anchor_idx.dtype,
                    self.draft_tokens.dtype,
                    get_tensor_model_parallel_world_size(),
                    table.shape[1],
                    top2_branch=use_top2,
                )
            )

    def _markov_table(self) -> torch.Tensor | None:
        """The Markov W1 the vocabulary-parallel greedy steps look up in their own
        kernels: the model's replicated BF16 table, or None (``markov_embed``)."""
        table = getattr(self.model, "markov_embed_table", lambda: None)()
        if (
            table is None
            or table.dtype != torch.bfloat16
            or table.shape[1] != self._markov_step_embed.shape[1]
        ):
            return None
        return table

    def _sample_sequential(
        self,
        num_reqs: int,
        head_hidden: torch.Tensor,
        num_speculative_tokens: int | None = None,
        *,
        compact_query: bool = False,
    ) -> None:
        if self._draft_topk is not None:
            self._sample_sequential_topk(
                num_reqs,
                head_hidden,
                num_speculative_tokens=num_speculative_tokens,
                compact_query=compact_query,
            )
            return

        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = self.num_speculative_steps
        active_steps = _resolve_active_spec_steps(self, num_speculative_tokens)
        is_compact = compact_query and active_steps < n_spec
        step_width = active_steps if is_compact else n_spec
        num_sample = num_reqs * step_width
        sample_hidden, conf_sample_hidden = _select_sample_hidden(
            self,
            head_hidden,
            num_reqs,
            active_steps,
            compact_query=is_compact,
        )
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        local_head = getattr(self.model, "supports_local_draft_argmax", lambda: False)()
        vocab_parallel = self._vocab_parallel_greedy(local_head)
        can_unfuse_markov = vocab_parallel and hasattr(self.model, "markov_bias_local")
        tp_size = get_tensor_model_parallel_world_size() if can_unfuse_markov else 1
        use_accel_markov = (
            vocab_parallel
            and not local_head
            and getattr(self.model, "fuses_accelerated_markov_greedy", False)
        )
        use_screened_markov = (
            not use_accel_markov
            and vocab_parallel
            and not local_head
            and num_reqs == 1
            and active_steps <= 16
            and getattr(self.model, "fuses_screened_markov_greedy", False)
        )
        if local_head:
            base_logits = self.model.compute_local_draft_logits(sample_hidden)
        elif use_accel_markov:
            accel_norm, accel_base = self.model.accelerated_draft_base_local(
                sample_hidden
            )
            accel_norm_3d = accel_norm.view(num_reqs, active_steps, -1)
            base_logits = accel_base
        elif use_screened_markov:
            screened_norm, screened_u_base, screened_x_norm = (
                self.model.screen_draft_logits_local(sample_hidden)
            )
            base_logits = None
        elif vocab_parallel:
            if can_unfuse_markov:
                vocab_start, shard_vocab = self.model.draft_vocab_shard
            base_logits = self.model.compute_draft_logits_local(sample_hidden)
        else:
            base_logits = self.model.compute_draft_logits(sample_hidden)
        if base_logits is not None:
            vocab_size = base_logits.shape[-1]
            base_logits = base_logits.view(num_reqs, active_steps, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, step_width)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, step_width)
        if not is_compact and active_steps < n_spec:
            idx_map = idx_map[:, :active_steps]
            sample_pos = sample_pos[:, :active_steps]
        confidence_markov_embeds: list[torch.Tensor] = []

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        # The vocabulary-parallel greedy steps embed it, and each step's selection
        # the next step's token, in their own kernels.
        anchor_map = getattr(self, "_anchor_idx_by_q", None)
        if is_compact and anchor_map is not None:
            active_query_per_req = (
                active_steps
                if getattr(self, "sample_from_anchor", False)
                else 1 + active_steps
            )
            anchor_idx = anchor_map.get(active_query_per_req, self._anchor_idx)[
                :num_reqs
            ]
        else:
            anchor_idx = self._anchor_idx[:num_reqs]
        table = self._markov_table() if vocab_parallel else None
        if table is not None:
            step_embed = self._markov_step_embed[:num_reqs]
            if is_compact and hasattr(self, "_markov_confidence_embeds_flat"):
                rank = self._markov_step_embed.shape[1]
                confidence_embeds = self._markov_confidence_embeds_flat[
                    : num_reqs * active_steps
                ].view(num_reqs, active_steps, rank)
            else:
                confidence_embeds = self._markov_confidence_embeds[:num_reqs]
            markov_anchor_embed(
                self.input_buffers.input_ids,
                anchor_idx,
                table,
                step_embed,
                confidence_embeds[:, 0],
            )
        else:
            confidence_embeds = None
            prev = self.input_buffers.input_ids[anchor_idx]

        if is_compact and hasattr(self, "_draft_top2_margins_flat"):
            margins_buf = self._draft_top2_margins_flat[
                : num_reqs * active_steps
            ].view(num_reqs, active_steps)
        else:
            raw_margins = getattr(self, "draft_top2_margins", None)
            margins_buf = raw_margins[:num_reqs] if raw_margins is not None else None

        for i in range(active_steps):
            # Sequential stage: Markov bias from the previously sampled token.
            if table is not None:
                markov_embed = step_embed
            else:
                markov_embed = self.model.markov_embed(prev)
                if self.use_confidence_head:
                    confidence_markov_embeds.append(markov_embed)
            if local_head:
                bias = self.model.compute_local_markov_bias(markov_embed)
                if self.draft_logits is None and not _needs_logits_for_acceptance(self):
                    draft_sampled_i = self.model.sample_local_draft_logits(
                        base_logits[:, i], bias
                    )
                else:
                    logits_i = self.model.gather_local_draft_logits(
                        base_logits[:, i], bias
                    )
                    draft_sampled_i = self._sample_logits(
                        logits_i, idx_map[:, i], sample_pos[:, i], i
                    )
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i
                continue
            if vocab_parallel:
                use_top2 = self._enable_top2_branch
                pairs = self._greedy_shard_pairs[:num_reqs]
                if use_accel_markov:
                    coupled_temp = getattr(self, "_coupled_temperature", None)
                    self.model.accelerated_markov_greedy_pairs_local(
                        markov_embed,
                        accel_norm_3d[:, i],
                        base_logits[:, i],
                        pairs,
                        top2=use_top2,
                        reverse=bool(i & 1),
                        idx_map=idx_map[:, i] if coupled_temp is not None else None,
                        sample_pos=sample_pos[:, i] if coupled_temp is not None else None,
                        temperature=coupled_temp,
                        seeds=self.seeds if coupled_temp is not None else None,
                    )
                elif use_screened_markov:
                    self.model.screened_markov_greedy_pairs_local(
                        markov_embed,
                        screened_norm[i : i + 1],
                        screened_u_base[i : i + 1],
                        screened_x_norm[i : i + 1],
                        pairs,
                        top2=use_top2,
                        reverse=bool(i & 1),
                    )
                elif not can_unfuse_markov or _use_fused_markov_greedy_step(
                    tp_size, i, num_reqs
                ):
                    # The Markov projection adds the base logits and reduces
                    # this rank's shard: no bias tensor.
                    self.model.markov_greedy_pairs_local(
                        markov_embed, base_logits[:, i], pairs, top2=use_top2
                    )
                else:
                    bias = self.model.markov_bias_local(markov_embed)
                    greedy_markov_shard_pair(
                        base_logits[:, i, :shard_vocab],
                        bias[:, :shard_vocab],
                        vocab_start,
                        pairs,
                        self._greedy_partial_values,
                        self._greedy_partial_indices,
                        top2=use_top2,
                    )
                draft_sampled_i = self.draft_tokens[:num_reqs, i]
                has_embed = table is not None and i + 1 < active_steps
                select_first_argmax(
                    tensor_model_parallel_all_gather(pairs, dim=-1),
                    draft_sampled_i,
                    pair_width=4,
                    embed=(
                        (table, step_embed, confidence_embeds[:, i + 1])
                        if has_embed
                        else None
                    ),
                    top2_branch=(
                        (
                            self._markov_conf_weight if has_embed else None,
                            self.draft_runner_up_tokens[:num_reqs, i],
                            margins_buf[:, i],
                            0.0
                            if getattr(self, "_has_coupled_temp", False)
                            else self._top2_branch_margin,
                            self._top2_branch_weight,
                        )
                        if use_top2
                        else None
                    ),
                )
                prev = draft_sampled_i
                continue
            bias = self.model.markov_bias(markov_embed)
            if (
                self.draft_logits is None
                and self.model.draft_id_to_target_id is None
                and base_logits.dtype == bias.dtype
                and not _needs_logits_for_acceptance(self)
            ):
                draft_sampled_i = self.draft_tokens[:num_reqs, i]
                sample_greedy_markov(
                    base_logits[:, i],
                    bias,
                    draft_sampled_i,
                    self._greedy_partial_values,
                    self._greedy_partial_indices,
                )
            else:
                logits_i = base_logits[:, i] + bias
                draft_sampled_i = self._sample_logits(
                    logits_i, idx_map[:, i], sample_pos[:, i], i
                )
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if is_compact:
            self.draft_tokens[:num_reqs, active_steps:].fill_(-1)

        if self.use_confidence_head:
            _compute_confidence_probs(
                self,
                head_hidden,
                sample_hidden,
                conf_sample_hidden,
                confidence_embeds if table is not None else None,
                confidence_markov_embeds,
                num_reqs,
                active_steps,
                # Only the vocabulary-parallel greedy steps measure the margin.
                margins=(
                    margins_buf
                    if getattr(self, "_confidence_margin", False)
                    and vocab_parallel
                    and not local_head
                    else None
                ),
                compact_query=is_compact,
            )

    def _can_sample_sparse_topk(self) -> bool:
        """Whether top-k sequential Markov sampling can operate directly on the
        compact ``[num_reqs, k]`` candidate tensors without filling or
        scattering into the full-vocabulary ``[num_reqs, n_spec, vocab_size]``
        buffer."""
        w2 = getattr(
            getattr(getattr(self.model, "model", None), "markov_head", None),
            "markov_w2",
            None,
        )
        uses_fused_nvfp4_scatter = bool(
            w2 is not None
            and getattr(w2, "_retain_weight_for_gather", False)
            and getattr(w2, "is_w4a16_nvfp4", False)
        )
        return (
            hasattr(self.model, "apply_markov_bias_topk")
            and not uses_fused_nvfp4_scatter
            and not _needs_logits_for_acceptance(self)
            and getattr(self, "_d2t_scatter_index", None) is None
            and getattr(self, "draft_watermarker", None) is None
            and not (
                self.draft_logits is not None
                and getattr(self, "use_fp64_gumbel", False)
            )
        )

    def _sample_sequential_topk(
        self,
        num_reqs: int,
        head_hidden: torch.Tensor,
        num_speculative_tokens: int | None = None,
        *,
        compact_query: bool = False,
    ) -> None:
        """Apply the sequential Markov head only to top-k base-logit candidates.

        Candidate selection is done once for all draft positions. When
        ``_can_sample_sparse_topk`` holds, each sequential step adds the Markov
        bias on the compact ``[num_reqs, k]`` slice and samples directly over
        the ``k`` candidates (keying Gumbel draws and tie-breaking by
        ``draft_indices``), avoiding the full-vocabulary ``-inf`` fill,
        per-step scatter, and full-vocabulary sampler scan.
        """
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        active_steps = _resolve_active_spec_steps(self, num_speculative_tokens)
        is_compact = compact_query and active_steps < n_spec
        step_width = active_steps if is_compact else n_spec
        num_sample = num_reqs * step_width
        sample_hidden, conf_sample_hidden = _select_sample_hidden(
            self,
            head_hidden,
            num_reqs,
            active_steps,
            compact_query=is_compact,
        )
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, active_steps, vocab_size)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, step_width)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, step_width)
        if not is_compact and active_steps < n_spec:
            idx_map = idx_map[:, :active_steps]
            sample_pos = sample_pos[:, :active_steps]
        confidence_markov_embeds: list[torch.Tensor] = []
        anchor_map = getattr(self, "_anchor_idx_by_q", None)
        if is_compact and anchor_map is not None:
            active_query_per_req = (
                active_steps
                if getattr(self, "sample_from_anchor", False)
                else 1 + active_steps
            )
            anchor_idx = anchor_map.get(active_query_per_req, self._anchor_idx)[
                :num_reqs
            ]
        else:
            anchor_idx = self._anchor_idx[:num_reqs]
        prev = self.input_buffers.input_ids[anchor_idx]

        if self._can_sample_sparse_topk():
            from spark_ds41.sampling import tilelang_sampling

            if self.draft_logits is not None:
                cached_idx = getattr(self, "_cached_topk_indices", None)
                expected_shape = (
                    self.draft_logits.shape[0],
                    self.draft_logits.shape[1],
                    int(self._draft_topk),
                )
                if cached_idx is None or cached_idx.shape != expected_shape:
                    self.draft_logits.fill_(float("-inf"))
                    cached_idx = torch.zeros(
                        expected_shape,
                        dtype=torch.int64,
                        device=self.draft_logits.device,
                    )
                    self._cached_topk_indices = cached_idx
            else:
                cached_idx = None

            for i in range(active_steps):
                markov_embed = self.model.markov_embed(prev)
                if self.use_confidence_head:
                    confidence_markov_embeds.append(markov_embed)
                cand_logits_i = self.model.apply_markov_bias_topk(
                    markov_embed,
                    base_values[:, i],
                    draft_indices[:, i],
                )
                if self.draft_logits is None:
                    draft_ids = tilelang_sampling.topk_greedy_sample(
                        cand_logits_i,
                        draft_indices[:, i],
                        vocab_size,
                    )
                    draft_sampled_i = self.model.map_draft_to_target(draft_ids)
                else:
                    draft_sampled_i = tilelang_sampling.topk_gumbel_sample(
                        cand_logits_i,
                        draft_indices[:, i],
                        idx_map[:, i],
                        self.temperature,
                        self.seeds,
                        sample_pos[:, i] - 1,
                        True,
                        vocab_size,
                        is_drafting=True,
                        logits_cache=self.draft_logits,
                        logits_cache_col=self._step_cols[i],
                        cached_indices=cached_idx,
                    )
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i
        else:
            # Reuse the dense backbone output as the normal sampler's input. Fill
            # once for all positions, then scatter only the corrected candidates
            # during the sequential loop.
            base_logits.fill_(float("-inf"))
            for i in range(active_steps):
                markov_embed = self.model.markov_embed(prev)
                if self.use_confidence_head:
                    confidence_markov_embeds.append(markov_embed)
                logits_i = self.model.apply_markov_bias_gathered(
                    markov_embed,
                    base_logits[:, i],
                    base_values[:, i],
                    draft_indices[:, i],
                )
                draft_sampled_i = self._sample_logits(
                    logits_i, idx_map[:, i], sample_pos[:, i], i
                )
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i

        if is_compact:
            self.draft_tokens[:num_reqs, active_steps:].fill_(-1)

        if self.use_confidence_head:
            _compute_confidence_probs(
                self,
                head_hidden,
                sample_hidden,
                conf_sample_hidden,
                None,
                confidence_markov_embeds,
                num_reqs,
                active_steps,
                compact_query=is_compact,
            )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        num_speculative_tokens: int | None = None,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        active_steps = _resolve_active_spec_steps(self, num_speculative_tokens)
        active_query_per_req = (
            active_steps if getattr(self, "sample_from_anchor", False) else 1 + active_steps
        )
        anchor_map = getattr(self, "_anchor_idx_by_q", None)
        compact_query = (
            anchor_map is not None
            and active_steps < self.num_speculative_steps
            and active_query_per_req in anchor_map
            and num_tokens_padded == num_reqs * active_query_per_req
        )
        run_kwargs = (
            {"num_query_per_req": active_query_per_req} if compact_query else {}
        )
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            **run_kwargs,
        )
        self._sample_sequential(
            num_reqs,
            head_hidden,
            num_speculative_tokens=num_speculative_tokens,
            compact_query=compact_query,
        )
