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
import os
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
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


def gcouple_scale() -> float:
    """Coupled Gumbel-Max drafter logit scale (``SPARK_DS41F_GCOUPLE``, default
    ``0.0`` = disabled; TURBO v2 sets ``0.8``)."""
    raw = os.environ.get("SPARK_DS41F_GCOUPLE", "0").strip()
    try:
        val = float(raw) if raw else 0.0
        return val if val > 0.0 else 0.0
    except ValueError:
        return 0.0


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
    packed_steps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return per-(req, active_step) hidden states before the base draft lm_head."""
    n_spec = speculator.num_speculative_steps if packed_steps is None else packed_steps
    num_sample = num_reqs * n_spec
    sample_from_anchor = getattr(speculator, "sample_from_anchor", False)
    if active_steps == n_spec:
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
    packed_steps: int | None = None,
    couple_inv_temp: torch.Tensor | None = None,
) -> None:
    """Evaluate and calibrate DSpark confidence probabilities over active draft steps.
    ``margins`` ([num_reqs, active_steps or n_spec] FP32): this step's top-2 draft
    logit margins, when the step measured them and the head calibrates on them."""
    from spark_ds41.tilelang.confidence import gcouple_cf_bias

    n_spec = speculator.num_speculative_steps
    use_packed_active = packed_steps is not None and packed_steps == active_steps < n_spec
    want_cf_bias = couple_inv_temp is not None and gcouple_cf_bias() != 0.0
    estimator = getattr(speculator, "acceptance_estimator", None)
    conf_head = getattr(getattr(speculator.model, "model", None), "confidence_head", None)

    if use_packed_active or (
        want_cf_bias
        and estimator is not None
        and conf_head is not None
        and hasattr(conf_head, "probability_and_calibrate")
        and sample_hidden.is_cuda
    ):
        num_active = num_reqs * active_steps
        if confidence_embeds is not None:
            conf_embeds = confidence_embeds[:num_reqs, :active_steps].contiguous().view(
                num_active, -1
            )
        else:
            conf_embeds = (
                torch.stack(confidence_markov_embeds[:active_steps], dim=1)
                .contiguous()
                .view(num_active, -1)
            )
        conf_hidden = sample_hidden
        conf_idx_mapping = speculator.sample_idx_mapping[:num_active]
        flat_margins = (
            None
            if margins is None or not getattr(speculator.model, "confidence_takes_margin", False)
            else margins[:num_reqs, :active_steps].contiguous().view(-1)
        )
        if use_packed_active:
            out_buf_map = getattr(speculator, "_conf_out_by_q", None)
            conf_out_active = (
                out_buf_map[active_steps][:num_active]
                if out_buf_map is not None and active_steps in out_buf_map
                else torch.empty(num_active, dtype=torch.float32, device=sample_hidden.device)
            )
        else:
            conf_out_active = speculator.draft_token_confidence_probs[:num_reqs].view(-1)
        if (
            estimator is not None
            and conf_head is not None
            and hasattr(conf_head, "probability_and_calibrate")
            and conf_hidden.is_cuda
            and conf_idx_mapping.dtype == torch.int32
            and conf_idx_mapping.is_contiguous()
        ):
            conf_head.probability_and_calibrate(
                conf_hidden,
                conf_embeds,
                conf_out_active,
                estimator.slope,
                estimator.intercepts,
                conf_idx_mapping,
                estimator.features,
                estimator.predictions,
                flat_margins,
                active_steps=active_steps,
                couple_inv_temp=couple_inv_temp if want_cf_bias else None,
            )
            if use_packed_active:
                speculator.draft_token_confidence_probs[:num_reqs, :active_steps].copy_(
                    conf_out_active.view(num_reqs, active_steps)
                )
                speculator.draft_token_confidence_probs[:num_reqs, active_steps:].zero_()
            return
        # Non-fused fallback for packed active_steps < n_spec.
        speculator.model.compute_confidence(
            conf_hidden, conf_embeds, out=conf_out_active
        )
        speculator.draft_token_confidence_probs[:num_reqs, :active_steps].copy_(
            conf_out_active.view(num_reqs, active_steps)
        )
        speculator.draft_token_confidence_probs[:num_reqs, active_steps:].zero_()
        if estimator is not None:
            full_idx = torch.full(
                (num_reqs, n_spec),
                -1,
                dtype=conf_idx_mapping.dtype,
                device=conf_idx_mapping.device,
            )
            full_idx[:, :active_steps].copy_(conf_idx_mapping.view(num_reqs, active_steps))
            estimator.calibrate_confidence_probs(
                speculator.draft_token_confidence_probs[:num_reqs],
                full_idx.view(-1),
            )
            speculator.draft_token_confidence_probs[:num_reqs, active_steps:].zero_()
        return

    num_sample = num_reqs * n_spec
    truncated = active_steps < n_spec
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

    def _can_replay_truncated_graph(self) -> bool:
        return self.draft_logits is None and not _needs_logits_for_acceptance(self)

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
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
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
        self._anchor_idx_by_q: dict[int, torch.Tensor] = {
            self.num_query_per_req: self._anchor_idx
        }
        if self._uses_dynamic_draft_depth():
            short_q = self._query_len_for_spec(5)
            self._anchor_idx_by_q[short_q] = (
                torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
                * short_q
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
        if gcouple_scale() > 0.0:
            # Coupled Markov partial stores 3 slots/part (raw1, raw2, best_c).
            parts_1 = scratch_shape(self.max_num_reqs, draft_vocab, top2=False)[1]
            shape = (self.max_num_reqs, parts_1 * 3)
        self._greedy_partial_values = torch.empty(
            shape, dtype=torch.float32, device=device
        )
        self._greedy_partial_indices = torch.empty(
            shape, dtype=torch.int32, device=device
        )
        # Persistent per-slot inverse coupled temperature (gc_scale / T[s], or 0.0
        # for greedy/ineligible slots), allocated ONLY when SPARK_DS41F_GCOUPLE > 0
        # so profile=exact allocates literally 0 extra bytes.
        self._couple_inv_temp: torch.Tensor | None = (
            torch.zeros(self.max_num_reqs, dtype=torch.float32, device=device)
            if gcouple_scale() > 0.0
            else None
        )
        self._couple_host_ring: torch.Tensor | None = None
        self._couple_ring_idx: int = 0
        self._step_has_grammar: bool = False
        # Per-request (max, global index) of this rank's vocabulary shard,
        # for vocabulary-parallel greedy drafts.
        # (value, index) and two slack columns (used for shard runner-up
        # (second_value, second_index) when top-2 branch tracking is enabled):
        # 16-byte rows, which the one-shot all-gather writes in place.
        self._greedy_shard_pairs = torch.empty(
            (self.max_num_reqs, 4), dtype=torch.float32, device=device
        )
        self.draft_runner_up_tokens = torch.zeros_like(self.draft_tokens)
        self.draft_top2_margins = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )
        # The vocabulary-parallel greedy steps' Markov embeddings, which the
        # anchor lookup and each step's selection write (with a replicated BF16
        # W1): the next step's rows, and every step's in the (request, step)
        # order the confidence head reads.
        rank = getattr(self.draft_model_config.hf_config, "dspark_markov_rank", 0)
        self._markov_step_embed = torch.empty(
            (self.max_num_reqs, rank), dtype=torch.bfloat16, device=device
        )
        self._markov_confidence_embeds = torch.empty(
            (self.max_num_reqs, self.num_speculative_steps, rank),
            dtype=torch.bfloat16,
            device=device,
        )
        self._markov_confidence_embeds_by_q: dict[int, torch.Tensor] = {
            self.num_speculative_steps: self._markov_confidence_embeds
        }
        self._draft_top2_margins_by_q: dict[int, torch.Tensor] = {
            self.num_speculative_steps: self.draft_top2_margins
        }
        self._conf_out_by_q: dict[int, torch.Tensor] = {}
        if self._uses_dynamic_draft_depth():
            self._markov_confidence_embeds_by_q[5] = torch.empty(
                (self.max_num_reqs, 5, rank), dtype=torch.bfloat16, device=device
            )
            self._draft_top2_margins_by_q[5] = torch.zeros(
                (self.max_num_reqs, 5), dtype=torch.float32, device=device
            )
            self._conf_out_by_q[5] = torch.empty(
                self.max_num_reqs * 5, dtype=torch.float32, device=device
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

        # Module 3: Drafter MXFP4 LM head & FP8 Markov W2 (gated off by default;
        # NEVER mutates target_model.lm_head or markov_w2).
        from spark_ds41.tilelang.draft_head_quant import (
            DraftLMHeadMXFP4,
            DraftMarkovMXFP8,
            QUANT_CHUNK_ROWS,
            is_draft_head4_enabled,
            is_draft_markov8_enabled,
        )

        processor = getattr(model, "logits_processor", None) or getattr(
            target_model, "logits_processor", None
        )
        head_out_dtype = getattr(processor, "head_dtype", None) or torch.bfloat16
        if is_draft_head4_enabled():
            target_lm_head = getattr(model, "lm_head", None) or getattr(
                target_model, "lm_head", None
            )
            if target_lm_head is not None:
                model._draft_lm_head_mxfp4 = DraftLMHeadMXFP4.from_lm_head(
                    target_lm_head,
                    out_dtype=head_out_dtype,
                    max_rows=max(128, self.max_num_reqs * self.num_speculative_steps),
                    chunk_rows=QUANT_CHUNK_ROWS,
                )
                logger.info(
                    "DSpark drafter MXFP4 LM head enabled (N=%d, K=%d, %.2f MB, "
                    "out_dtype=%s; target_model.lm_head untouched)",
                    model._draft_lm_head_mxfp4.out_features,
                    model._draft_lm_head_mxfp4.in_features,
                    model._draft_lm_head_mxfp4.nbytes() / (1024 * 1024),
                    head_out_dtype,
                )
        if is_draft_markov8_enabled():
            markov_w2 = getattr(
                getattr(getattr(model, "model", None), "markov_head", None),
                "markov_w2",
                None,
            )
            if markov_w2 is not None:
                model._draft_markov_mxfp8 = DraftMarkovMXFP8.from_markov_w2(
                    markov_w2,
                    out_dtype=head_out_dtype,
                    max_rows=max(32, self.max_num_reqs),
                    chunk_rows=QUANT_CHUNK_ROWS,
                )
                logger.info(
                    "DSpark drafter 1x32 MXFP8 Markov W2 enabled (N=%d, K=%d, %.2f MB, "
                    "out_dtype=%s)",
                    model._draft_markov_mxfp8.out_features,
                    model._draft_markov_mxfp8.in_features,
                    model._draft_markov_mxfp8.nbytes() / (1024 * 1024),
                    head_out_dtype,
                )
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
            self.acceptance_estimator.step(
                idx_mapping,
                num_sampled,
                num_rejected,
                dead_row_cut=dead_row_cut,
                copy_int_state=copy_int_state,
                sink_events=sink_events,
            )

    def _update_couple_inv_temp(self, input_batch: Any, sampler: Any) -> None:
        """Update persistent ``_couple_inv_temp`` asynchronously via 4-slot pinned
        host ring (zero GPU sync, CUDA-graph-safe). Zeroes all slots when
        structured-output grammar or logprobs are active so
        drafter eligibility matches target verification."""
        gc_scale = gcouple_scale()
        if gc_scale <= 0.0 or sampler is None:
            return
        if self._couple_inv_temp is None:
            self._couple_inv_temp = torch.zeros(
                self.max_num_reqs, dtype=torch.float32, device=self.device
            )
        if self._couple_inv_temp.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        cap = int(self._couple_inv_temp.shape[0])
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if idx_np is None or len(idx_np) == 0:
            return
        states = getattr(sampler, "sampling_states", None)
        temps_np = getattr(getattr(states, "temperature", None), "np", None)
        if temps_np is None:
            return
        needs_full = getattr(sampler, "needs_full_vocab_logits_processing", None)
        if needs_full is None:
            needs_full = getattr(sampler, "needs_logits_processing", None)
        get_lp = getattr(sampler, "get_logprobs_dims", None)
        has_logprobs = callable(get_lp) and get_lp(idx_np) is not None
        has_grammar = bool(
            getattr(self, "_step_has_grammar", False)
            or getattr(input_batch, "has_structured_output", False)
            or getattr(input_batch, "grammar_output", None) is not None
        )
        disable_all = has_logprobs or has_grammar

        if self._couple_inv_temp.is_cuda:
            ring = self._couple_host_ring
            if ring is None or ring.shape[1] < cap:
                ring = torch.zeros((4, cap), dtype=torch.float32, pin_memory=True)
                self._couple_host_ring = ring
                self._couple_ring_idx = 0
            rslot = (self._couple_ring_idx + 1) & 3
            self._couple_ring_idx = rslot
            host_np = ring.numpy()[rslot, :cap]
            host_np.fill(0.0)
        else:
            host_np = np.zeros(cap, dtype=np.float32)

        if not disable_all:
            for raw_slot in idx_np:
                s = int(raw_slot)
                if 0 <= s < cap:
                    t = float(temps_np[s])
                    bad = bool(needs_full[s]) if needs_full is not None else False
                    if t > 0.0 and not bad:
                        host_np[s] = np.float32(gc_scale / t)

        if self._couple_inv_temp.is_cuda:
            assert self._couple_host_ring is not None
            self._couple_inv_temp.copy_(
                self._couple_host_ring[self._couple_ring_idx, :cap],
                non_blocking=True,
            )
        else:
            self._couple_inv_temp.copy_(torch.from_numpy(host_np))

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
        self._update_couple_inv_temp(input_batch, sampler)
        if isinstance(sampler, GPUWatermarkSampler):
            self.prepare_watermarking(sampler, input_batch.idx_mapping)
        if self.draft_logits is not None:
            self.draft_logits.prepare_propose()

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
        n_spec = self.num_speculative_steps
        use_top2 = self._enable_top2_branch
        tp_size = get_tensor_model_parallel_world_size()
        has_local_layout = hasattr(self.model, "draft_logits_local_layout")
        draft_head4 = getattr(self.model, "_draft_lm_head_mxfp4", None)
        draft_markov8 = getattr(self.model, "_draft_markov_mxfp8", None)
        if draft_head4 is not None:
            draft_head4.declare_kernels()
        if draft_markov8 is not None:
            draft_markov8.declare_kernels()
        if tp_size > 1 and has_local_layout:
            vocab_start, shard_vocab = self.model.draft_vocab_shard
            dtype, head_width, markov_width = self.model.draft_logits_local_layout
        spec_depths = (5, n_spec) if self._uses_dynamic_draft_depth() else (n_spec,)
        for depth in spec_depths:
            for i in range(depth):
                if tp_size > 1 and has_local_layout:
                    register_greedy_markov_shard_pair_warmup(
                        base_dtype=dtype,
                        base_stride=depth * head_width,
                        base_aligned=i * head_width * dtype.itemsize % 16 == 0,
                        bias_dtype=dtype,
                        bias_stride=markov_width,
                        vocab=shard_vocab,
                        vocab_start=vocab_start,
                        top2=use_top2,
                    )
                register_select_first_argmax_warmup(
                    ranks=get_tensor_model_parallel_world_size(),
                    output_dtype=self.draft_tokens.dtype,
                    output_stride=self.draft_tokens.stride(0),
                    output_aligned=i * self.draft_tokens.element_size() % 16 == 0,
                    top2=use_top2,
                )
        if gcouple_scale() > 0.0 and (
            hasattr(self.model, "markov_bias_local") or draft_markov8 is not None
        ):
            from spark_ds41.sampling import tilelang_sampling

            c_dtype = (
                dtype
                if (tp_size > 1 and has_local_layout)
                else self.dtype
            )
            c_table = self._markov_table()
            c_embed_w = c_table.shape[1] if c_table is not None else 0
            tilelang_sampling.declare(
                lambda: tilelang_sampling.coupled_draft_calls(
                    base_dtype=c_dtype,
                    bias_dtype=c_dtype,
                    idx_dtype=self.sample_idx_mapping.dtype,
                    pos_dtype=self.sample_pos.dtype,
                    output_dtype=self.draft_tokens.dtype,
                    ranks=tp_size,
                    embed_width=c_embed_w,
                )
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
    ) -> None:
        if self._draft_topk is not None:
            self._sample_sequential_topk(
                num_reqs,
                head_hidden,
                num_speculative_tokens=num_speculative_tokens,
            )
            return

        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = self.num_speculative_steps
        active_steps = _resolve_active_spec_steps(self, num_speculative_tokens)
        use_dyn_q = self._uses_dynamic_draft_depth() and active_steps in (5, n_spec)
        packed_steps = active_steps if use_dyn_q else n_spec
        step_q = self._query_len_for_spec(active_steps) if use_dyn_q else self.num_query_per_req
        anchor_idx = self._anchor_idx_by_q.get(step_q, self._anchor_idx)
        num_sample = num_reqs * packed_steps
        sample_hidden, conf_sample_hidden = _select_sample_hidden(
            self, head_hidden, num_reqs, active_steps, packed_steps=packed_steps
        )
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        local_head = getattr(self.model, "supports_local_draft_argmax", lambda: False)()
        vocab_parallel = self._vocab_parallel_greedy(local_head)
        can_unfuse_markov = vocab_parallel and hasattr(self.model, "markov_bias_local")
        tp_size = get_tensor_model_parallel_world_size() if can_unfuse_markov else 1
        draft_head4 = getattr(self.model, "_draft_lm_head_mxfp4", None)
        draft_markov8 = getattr(self.model, "_draft_markov_mxfp8", None)
        use_coupled = (
            gcouple_scale() > 0.0
            and vocab_parallel
            and not local_head
            and (can_unfuse_markov or draft_markov8 is not None)
            and self._couple_inv_temp is not None
        )
        use_screened_markov = (
            vocab_parallel
            and not local_head
            and not use_coupled
            and draft_head4 is None
            and draft_markov8 is None
            and num_reqs == 1
            and active_steps <= 16
            and getattr(self.model, "fuses_screened_markov_greedy", False)
        )
        if local_head:
            base_logits = self.model.compute_local_draft_logits(sample_hidden)
        elif use_screened_markov:
            screened_norm, screened_u_base, screened_x_norm = (
                self.model.screen_draft_logits_local(sample_hidden)
            )
            base_logits = None
        elif vocab_parallel:
            if can_unfuse_markov or use_coupled or draft_head4 is not None or draft_markov8 is not None:
                vocab_start, shard_vocab = self.model.draft_vocab_shard
            if draft_head4 is not None:
                normed_hidden = self.model.model.norm(sample_hidden)
                base_logits = draft_head4(normed_hidden)
            else:
                base_logits = self.model.compute_draft_logits_local(sample_hidden)
        else:
            base_logits = self.model.compute_draft_logits(sample_hidden)
        if base_logits is not None:
            vocab_size = base_logits.shape[-1]
            base_logits = base_logits.view(num_reqs, active_steps, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, packed_steps)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, packed_steps)
        if active_steps < packed_steps:
            idx_map = idx_map[:, :active_steps]
            sample_pos = sample_pos[:, :active_steps]
        confidence_markov_embeds: list[torch.Tensor] = []

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        # The vocabulary-parallel greedy steps embed it, and each step's selection
        # the next step's token, in their own kernels.
        table = self._markov_table() if vocab_parallel else None
        margins_buf = self._draft_top2_margins_by_q.get(
            packed_steps, self.draft_top2_margins
        )
        if table is not None:
            step_embed = self._markov_step_embed[:num_reqs]
            confidence_embeds = self._markov_confidence_embeds_by_q.get(
                packed_steps, self._markov_confidence_embeds
            )[:num_reqs]
            markov_anchor_embed(
                self.input_buffers.input_ids,
                anchor_idx[:num_reqs],
                table,
                step_embed,
                confidence_embeds[:, 0],
            )
        else:
            confidence_embeds = None
            prev = self.input_buffers.input_ids[anchor_idx[:num_reqs]]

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
                if use_coupled:
                    from spark_ds41.sampling import tilelang_sampling

                    bias = (
                        draft_markov8(markov_embed)
                        if draft_markov8 is not None
                        else self.model.markov_bias_local(markov_embed)
                    )
                    tilelang_sampling.coupled_markov_shard_pair(
                        base_logits[:, i, :shard_vocab],
                        bias[:, :shard_vocab],
                        vocab_start,
                        idx_map[:, i],
                        self._couple_inv_temp,
                        self.seeds,
                        sample_pos[:, i],
                        pairs,
                        self._greedy_partial_values,
                        self._greedy_partial_indices,
                    )
                elif use_screened_markov:
                    self.model.screened_markov_greedy_pairs_local(
                        markov_embed,
                        screened_norm[i : i + 1],
                        screened_u_base[i : i + 1],
                        screened_x_norm[i : i + 1],
                        pairs,
                        top2=use_top2,
                    )
                elif draft_markov8 is not None:
                    bias = draft_markov8(markov_embed)
                    greedy_markov_shard_pair(
                        base_logits[:, i, :shard_vocab],
                        bias[:, :shard_vocab],
                        vocab_start,
                        pairs,
                        self._greedy_partial_values,
                        self._greedy_partial_indices,
                        top2=use_top2,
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
                gathered_pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
                embed_arg = (
                    (table, step_embed, confidence_embeds[:, i + 1])
                    if has_embed
                    else None
                )
                top2_arg = (
                    (
                        self._markov_conf_weight if has_embed else None,
                        self.draft_runner_up_tokens[:num_reqs, i],
                        margins_buf[:num_reqs, i],
                        self._top2_branch_margin,
                        self._top2_branch_weight,
                    )
                    if use_top2
                    else None
                )
                if use_coupled:
                    from spark_ds41.sampling import tilelang_sampling

                    tilelang_sampling.select_coupled_argmax(
                        gathered_pairs,
                        idx_map[:, i],
                        self._couple_inv_temp,
                        draft_sampled_i,
                        pair_width=4,
                        embed=embed_arg,
                        top2_branch=top2_arg,
                    )
                else:
                    select_first_argmax(
                        gathered_pairs,
                        draft_sampled_i,
                        pair_width=4,
                        embed=embed_arg,
                        top2_branch=top2_arg,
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

        if active_steps < n_spec:
            self.draft_tokens[:num_reqs, active_steps:n_spec].fill_(-1)
            if not self.use_confidence_head and getattr(
                self, "draft_token_confidence_probs", None
            ) is not None:
                self.draft_token_confidence_probs[:num_reqs, active_steps:n_spec].zero_()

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
                # Only the vocabulary-parallel greedy/coupled steps measure the margin.
                margins=(
                    margins_buf[:num_reqs]
                    if getattr(self, "_confidence_margin", False)
                    and vocab_parallel
                    and not local_head
                    else None
                ),
                packed_steps=packed_steps,
                couple_inv_temp=self._couple_inv_temp if use_coupled else None,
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
        num_sample = num_reqs * n_spec
        sample_hidden, conf_sample_hidden = _select_sample_hidden(
            self, head_hidden, num_reqs, active_steps
        )
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, active_steps, vocab_size)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        if active_steps < n_spec:
            idx_map = idx_map[:, :active_steps]
            sample_pos = sample_pos[:, :active_steps]
        confidence_markov_embeds: list[torch.Tensor] = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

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
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        self._sample_sequential(
            num_reqs,
            head_hidden,
            num_speculative_tokens=num_speculative_tokens,
        )
