# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence

import torch

from spark_ds41.sampling.sink import SinkOutcome
from spark_ds41.tilelang import acceptance as _tl_acceptance

# The feature is a log-odds, log(q / (1 - q)), which a row carrying all of its
# mass on one token sends to infinity. Clamp it symmetrically.
_MAX_LOG_ODDS = 40.0

# Cold-start coefficients: the median slope and intercept fitted online across
# DeepSeek-V4-Flash, Muse-Glimmer-30B, MiMo-V2.5-Pro, Inkling and Kimi-K2.5.
# Log-loss is flat near the optimum, so one starting point serves all of them
# and a real fit replaces it within a refit or two.
_INIT_SLOPE = 0.5
_INIT_BIAS = -0.2

# A trained scalar confidence head (e.g. DSpark's confidence_head) already
# emits a probability in (0, 1); start at identity in log-odds space (slope 1,
# intercept 0) so cold-start predictions match the raw head until the first
# online IRLS refit calibrates the per-position decay and slope.
_INIT_CONFIDENCE_HEAD_SLOPE = 1.0
_INIT_CONFIDENCE_HEAD_BIAS = 0.0

# Empirical per-position log-odds calibration intercepts fitted across DSpark's
# 5-step Markov confidence head on DeepSeek-V4.1-Flash (positions 0..4).
# Maps DSpark's overconfident raw head onto empirical conditional acceptance from
# step 0 so c1 avoids cold-boot starvation during the initial IRLS window while
# still adapting online.
_WARM_CONFIDENCE_HEAD_INTERCEPTS: tuple[float, ...] = (
    -0.52,
    -0.64,
    -0.96,
    -0.85,
    -0.74,
)


# A confidence head that takes the draft's top-2 logit margin calibrates on
# ``logit(p) + _CONFIDENCE_MARGIN_GAIN * log(1 + margin)`` (the TileLang head's fused
# kernel, whose MARGIN_GAIN this is). Its start: the slope and the intercept shifts
# between the two fits on the AgentX turns of
# experiments/2026-11-17-draft-calibration-sizing (slope 1.086 -> 0.728, intercepts
# lower by 0.89, 1.15, 1.29, 1.40, 1.49), applied to the values above.
_CONFIDENCE_MARGIN_GAIN = 2.0
_WARM_MARGIN_CONFIDENCE_SLOPE = 0.67
_WARM_MARGIN_CONFIDENCE_INTERCEPTS: tuple[float, ...] = (
    -1.41,
    -1.79,
    -2.25,
    -2.25,
    -2.23,
)
# Bound on the margin (confidence.MARGIN_CAP).
_MARGIN_CAP = 64.0


def add_margin_to_confidence_probs(
    confidence_probs: torch.Tensor,
    margins: torch.Tensor,
    gain: float = _CONFIDENCE_MARGIN_GAIN,
) -> None:
    """``p <- sigmoid(logit(p) + gain * log(1 + margin))`` in place, for the paths
    that calibrate the head's probabilities outside its fused kernel. ``margins``
    has ``confidence_probs``' elements in its order; a row the drafter left at 0
    stays 0, and a NaN margin counts as 0."""
    raw = confidence_probs.float()
    eps = 1e-6
    clamped = raw.clamp(eps, 1.0 - eps)
    features = torch.log(clamped / (1.0 - clamped)).clamp(-_MAX_LOG_ODDS, _MAX_LOG_ODDS)
    margin = torch.nan_to_num(margins.float().view_as(raw), nan=0.0).clamp(
        0.0, _MARGIN_CAP
    )
    features = (features + gain * torch.log1p(margin)).clamp(
        -_MAX_LOG_ODDS, _MAX_LOG_ODDS
    )
    probs = torch.where(raw > 0.0, torch.sigmoid(features), torch.zeros_like(raw))
    confidence_probs.copy_(probs.to(confidence_probs.dtype))


class OnlineAcceptanceEstimator:
    """Predicts per-position acceptance, and calibrates itself while serving.

    Lifecycle per step, driven by ``DraftModelSpeculator``:

    1. ``step`` folds the previous step's drafts, now graded by the target,
       into the IRLS accumulators, and periodically solves for new coefficients,
       independently but identically on every rank.
    2. ``predict`` runs inside the captured draft graph, turning this step's
       draft logits into acceptance probabilities for adaptive verification.

    Trimming starts immediately: survival is a running product of sigmoids, so it
    decreases with draft position whatever the coefficients are, and an unfitted
    estimator degrades to uniform-depth truncation rather than to anything harmful.
    """

    # Fixed-block TileLang reductions over rank-ordered inputs are TP-invariant.
    tp_invariant: bool = True

    # Refit every this many steps, accumulating samples in between.
    REFIT_INTERVAL = 100
    # Newton steps are damped by n / (n + DAMPING_OBSERVATIONS), so a round
    # carrying this many observations moves a parameter half of a full step. It
    # replaces a hard minimum-sample gate: a data-poor position keeps learning,
    # just slowly, instead of freezing until it crosses a threshold. Lower values
    # track a drifting workload faster, higher ones are steadier on thin data.
    DAMPING_OBSERVATIONS = 50.0
    # Ridge on the Newton solve.
    L2 = 1e-3
    # Largest change of any coefficient in one refit, and coefficient bounds.
    # A single confidently wrong draft otherwise moved an intercept by ~-20,
    # predicting ~1e-8 acceptance for everything after it.
    # Exponential Fisher curvature retention across refit windows (~400-step
    # effective horizon at 0.75 while zeroing consumed gradients each round).
    INFO_RETENTION = 0.75
    _WARM_PRIOR_CURVATURE = 40.0
    _WARM_PRIOR_COUNTS = 200.0
    MAX_STEP = 1.0
    MAX_SLOPE = 4.0
    MAX_ABS_INTERCEPT = 8.0

    def __init__(
        self,
        max_num_reqs: int,
        num_speculative_steps: int,
        device: torch.device,
        *,
        init_slope: float = _INIT_SLOPE,
        init_bias: float = _INIT_BIAS,
    ):
        self.num_speculative_steps = num_speculative_steps
        self._slope_steps = num_speculative_steps
        self.device = device
        self._initial_slope = init_slope
        self._initial_bias = init_bias
        self._steps_since_refit = 0
        self._refits = 0
        self._warm_started = False

        # The learned coefficients used for predicting acceptance, backed by a
        # single 16-byte-padded FP32 buffer so periodic refits can synchronize
        # [slope, intercepts] across TP ranks in one 32-byte all-reduce.
        param_len = ((1 + num_speculative_steps + 3) // 4) * 4
        self._param_buf = torch.zeros(param_len, dtype=torch.float32, device=device)
        self.slope = self._param_buf[:1]
        self.intercepts = self._param_buf[1 : 1 + num_speculative_steps]
        self.slope.fill_(init_slope)
        self.intercepts.fill_(init_bias)
        # Holds logit(max q), which is used as the feature for the logistic.
        # Stored in stable slots keyed by persistent request-state index.
        self.features = torch.zeros(
            max_num_reqs, num_speculative_steps, dtype=torch.float32, device=device
        )
        # Holds the acceptance predictions made at draft time, computed as:
        #   p = σ(ω * f + βₖ)
        # where f is feature (logit(max q)) at draft position k, ω is the learned
        # shared slope, and βₖ is the learned per-position intercept. Stored in
        # stable slots keyed by the persistent request-state index.
        self.predictions = torch.zeros(
            max_num_reqs, num_speculative_steps, dtype=torch.float32, device=device
        )

        # Per-round Newton-IRLS statistics, cleared after each refit. For observation
        # i the design row is xᵢ = [fᵢ, eₖ], the IRLS weight is wᵢ = pᵢ(1-pᵢ), and the
        # residual is yᵢ - pᵢ, where yᵢ is the label (1 for accepted, 0 for rejected).
        # XᵀWX is then the negative Hessian of the Bernoulli log-likelihood loss and
        # Xᵀ(Y-P) is its gradient, so the Newton step for θ = [ω, β₀ … βₙ₋₁] is the
        # the solution of (XᵀWX + λI) Δθ = Xᵀ(Y-P).
        #
        # Columns [aₖ, bₖ, cₖ] are each position's contribution to the XᵀWX arrowhead:
        #   ⎡ a    b₀   b₁ … bₙ₋₁ ⎤
        #   ⎢ b₀   c₀             ⎥
        #   ⎢ b₁        c₁        ⎥
        #   ⎢ ⋮            ⋱      ⎥
        #   ⎣ bₙ₋₁           cₙ₋₁ ⎦
        # bₖ and cₖ are per-position, but a = Σₖ aₖ is one scalar shared by all of
        # them.
        self.info = torch.zeros(
            num_speculative_steps, 3, dtype=torch.float32, device=device
        )
        # Columns [g₀ₖ, g₁ₖ] are each position's contribution to the Xᵀ(Y-P) vector:
        #   ⎡ g₀    ⎤
        #   ⎢ g₁₀   ⎥
        #   ⎢ g₁₁   ⎥
        #   ⎢  ⋮    ⎥
        #   ⎣ g₁ₙ₋₁ ⎦
        # As above, g₁ₖ is per-position and g₀ = Σₖ g₀ₖ is shared.
        self.grad = torch.zeros(
            num_speculative_steps, 2, dtype=torch.float32, device=device
        )
        # Number of graded drafts per-position in the current round, zeroed after
        # each refit. _refit_kernel uses this to damp coefficient updates by:
        # n / (n + DAMPING_OBSERVATIONS)
        self.counts = torch.zeros(
            num_speculative_steps, dtype=torch.float32, device=device
        )
        self._local_max_buf: torch.Tensor | None = None
        self._local_sumexp_buf: torch.Tensor | None = None

    @property
    def is_calibrated(self) -> bool:
        """Whether per-position intercepts are calibrated (warm prior or refit)."""
        return bool(getattr(self, "_warm_started", False) or self._refits > 0)

    @classmethod
    def for_confidence_head(
        cls,
        max_num_reqs: int,
        num_speculative_steps: int,
        device: torch.device,
        *,
        warm_start: bool = False,
        prior_intercepts: tuple[float, ...] | list[float] | None = None,
    ) -> "OnlineAcceptanceEstimator":
        """Create an estimator for a scalar confidence head."""
        est = cls(
            max_num_reqs,
            num_speculative_steps,
            device,
            init_slope=_INIT_CONFIDENCE_HEAD_SLOPE,
            init_bias=_INIT_CONFIDENCE_HEAD_BIAS,
        )
        if warm_start or prior_intercepts is not None:
            est.reset_for_confidence_head(
                warm_start=True, prior_intercepts=prior_intercepts
            )
        return est

    def warmup(self) -> None:
        return

    def register_warmups(
        self,
        *,
        needs_logits: bool = False,
        logits_dtypes: Sequence[torch.dtype] = (torch.bfloat16, torch.float32),
    ) -> None:
        _tl_acceptance.declare_acceptance_kernels(
            self.num_speculative_steps,
            needs_logits=needs_logits,
            logits_dtypes=logits_dtypes,
        )

    def reset_after_warmup(self, *, confidence_head: bool, with_margin: bool) -> None:
        """Restore DSpark's initial fit without replacing graph-bound buffers."""
        self._steps_since_refit = 0
        self._refits = 0
        self.features.zero_()
        self.predictions.zero_()
        if confidence_head:
            self.reset_for_confidence_head(warm_start=True, with_margin=with_margin)
        else:
            self._warm_started = False
            self._slope_steps = self.num_speculative_steps
            self.slope.fill_(self._initial_slope)
            self.intercepts.fill_(self._initial_bias)
            self.info.zero_()
            self.grad.zero_()
            self.counts.zero_()

    def reset_for_confidence_head(
        self,
        *,
        warm_start: bool = False,
        prior_intercepts: tuple[float, ...] | list[float] | None = None,
        with_margin: bool = False,
    ) -> None:
        """Reset coefficients for a scalar confidence head; ``with_margin``, for
        the feature that carries the draft's top-2 margin."""
        self.slope.fill_(
            _WARM_MARGIN_CONFIDENCE_SLOPE
            if with_margin and warm_start
            else _INIT_CONFIDENCE_HEAD_SLOPE
        )
        if warm_start or prior_intercepts is not None:
            priors = (
                (
                    _WARM_MARGIN_CONFIDENCE_INTERCEPTS
                    if with_margin
                    else _WARM_CONFIDENCE_HEAD_INTERCEPTS
                )
                if prior_intercepts is None
                else prior_intercepts
            )
            vals = [
                float(priors[i])
                if i < len(priors)
                else float(priors[-1] if priors else _INIT_CONFIDENCE_HEAD_BIAS)
                for i in range(self.num_speculative_steps)
            ]
            self.intercepts.copy_(
                torch.tensor(vals, dtype=torch.float32, device=self.device)
            )
            base_steps = max(1, min(self.num_speculative_steps, len(priors)))
            self._slope_steps = base_steps
            self.info.zero_()
            self.info[:, 0].fill_(
                (self._WARM_PRIOR_CURVATURE * 4.0) / base_steps
            )
            self.info[:, 2].fill_(self._WARM_PRIOR_CURVATURE)
            self.grad.zero_()
            self.counts.fill_(self._WARM_PRIOR_COUNTS)
            self._warm_started = True
        else:
            self._slope_steps = self.num_speculative_steps
            self.intercepts.fill_(_INIT_CONFIDENCE_HEAD_BIAS)
            self.info.zero_()
            self.grad.zero_()
            self.counts.zero_()
            self._warm_started = False

    def step(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        dead_row_cut: torch.Tensor | None = None,
        copy_int_state: torch.Tensor | None = None,
        sink_events: torch.Tensor | None = None,
    ) -> None:
        # Accumulate the previous step's graded drafts into the IRLS statistics.
        num_reqs = idx_mapping.shape[0]
        if self.device.type != "cuda":
            if sink_events is not None and num_reqs > 0:
                num_rejected = num_rejected.masked_fill(
                    sink_events[:num_reqs, 0] == int(SinkOutcome.REJECTED), 0
                )
            if dead_row_cut is not None and num_reqs > 0:
                num_accepted = (num_sampled - 1).clamp_min(0)
                live_rejected = (dead_row_cut[:num_reqs] - num_accepted).clamp_min(0)
                num_rejected = torch.minimum(num_rejected, live_rejected)
            if copy_int_state is not None and num_reqs > 0:
                safe_idx = idx_mapping.clamp_min(0)
                idx_mapping = torch.where(
                    (idx_mapping >= 0) & (copy_int_state[safe_idx, 1] > 0),
                    -1,
                    idx_mapping,
                )
            self._step_cpu(idx_mapping, num_sampled, num_rejected)
            return
        if num_reqs > 0:
            _tl_acceptance.launch_accumulate(
                self.info,
                self.grad,
                idx_mapping,
                num_sampled,
                num_rejected,
                dead_row_cut,
                copy_int_state,
                sink_events,
                self.features,
                self.predictions,
                self.counts,
                self.num_speculative_steps,
            )

        self._steps_since_refit += 1
        if self._steps_since_refit < self.REFIT_INTERVAL:
            return
        self._steps_since_refit = 0

        # Fit the coefficients to the accumulated statistics gathered over the
        # course of the last REFIT_INTERVAL steps.
        _tl_acceptance.launch_refit(
            self.slope,
            self.intercepts,
            self.info,
            self.grad,
            self.counts,
            num_steps=self.num_speculative_steps,
            slope_steps=self._slope_steps,
            l2=self.L2,
            damping=self.DAMPING_OBSERVATIONS,
            max_step=self.MAX_STEP,
            max_slope=self.MAX_SLOPE,
            max_abs_intercept=self.MAX_ABS_INTERCEPT,
            info_retention=self.INFO_RETENTION,
        )
        self._refits += 1

    def _scratch_stats(
        self, num_tokens: int, num_blocks: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        buf_max = getattr(self, "_local_max_buf", None)
        buf_sumexp = getattr(self, "_local_sumexp_buf", None)
        if (
            buf_max is None
            or buf_sumexp is None
            or buf_max.shape[0] < num_tokens
            or buf_max.shape[1] != num_blocks
        ):
            rows = max(num_tokens, self.features.shape[0])
            buf_max = torch.empty(
                rows, num_blocks, dtype=torch.float32, device=self.device
            )
            buf_sumexp = torch.empty_like(buf_max)
            self._local_max_buf = buf_max
            self._local_sumexp_buf = buf_sumexp
        return buf_max[:num_tokens], buf_sumexp[:num_tokens]

    def predict_from_stats(
        self,
        local_max: torch.Tensor,
        local_sumexp: torch.Tensor,
        idx_mapping: torch.Tensor,
        draft_step: torch.Tensor,
        confidence_probs: torch.Tensor,
    ) -> None:
        num_tokens, _ = local_max.shape
        if num_tokens == 0:
            return
        _tl_acceptance.launch_predict_from_stats(
            self.features,
            self.predictions,
            confidence_probs,
            self.slope,
            self.intercepts,
            local_max,
            local_sumexp,
            idx_mapping,
            draft_step,
            num_steps=self.num_speculative_steps,
            max_log_odds=_MAX_LOG_ODDS,
        )

    def predict(
        self,
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        draft_step: torch.Tensor,
        confidence_probs: torch.Tensor,
        temperature: torch.Tensor,
    ) -> None:
        num_tokens, vocab_size = logits.shape
        if num_tokens == 0:
            return
        vocab_block_size = _tl_acceptance.VOCAB_BLOCK_SIZE
        num_blocks = -(-vocab_size // vocab_block_size)
        local_max, local_sumexp = self._scratch_stats(num_tokens, num_blocks)
        _tl_acceptance.launch_local_max_sumexp(
            local_max,
            local_sumexp,
            logits,
            idx_mapping,
            temperature,
        )
        self.predict_from_stats(
            local_max,
            local_sumexp,
            idx_mapping,
            draft_step,
            confidence_probs,
        )

    def _step_cpu(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
    ) -> None:
        slots = idx_mapping.to(torch.int64)
        valid_req = slots >= 0
        safe_slots = slots.clamp_min(0)
        num_accepted = (num_sampled.to(torch.int64) - 1).clamp_min(0)
        num_admitted = num_accepted + num_rejected.to(torch.int64)
        steps = torch.arange(
            self.num_speculative_steps, device=self.device, dtype=torch.int64
        )[None, :]
        observed = (
            valid_req[:, None]
            & (steps <= num_accepted[:, None])
            & (steps < num_admitted[:, None])
        )
        labels = (steps < num_accepted[:, None]).to(torch.float32)
        feat = self.features[safe_slots]
        pred = self.predictions[safe_slots]
        w = torch.where(observed, pred * (1.0 - pred), torch.zeros_like(pred))
        resid = torch.where(observed, labels - pred, torch.zeros_like(pred))
        self.info[:, 0] += (w * feat * feat).sum(dim=0)
        self.info[:, 1] += (w * feat).sum(dim=0)
        self.info[:, 2] += w.sum(dim=0)
        self.grad[:, 0] += (resid * feat).sum(dim=0)
        self.grad[:, 1] += resid.sum(dim=0)
        self.counts += observed.to(torch.float32).sum(dim=0)

        self._steps_since_refit += 1
        if self._steps_since_refit < self.REFIT_INTERVAL:
            return
        self._steps_since_refit = 0

        s = max(1, min(int(self._slope_steps), self.num_speculative_steps))
        a_k = self.info[:, 0]
        b_k = self.info[:, 1]
        c_k = self.info[:, 2] + self.L2
        a = a_k[:s].sum() + self.L2
        g0 = self.grad[:s, 0].sum()
        g1_k = self.grad[:, 1]
        n = self.counts
        w_cur = self.slope[0]
        bias_cur = self.intercepts

        shrink = b_k[:s] * b_k[:s] / c_k[:s]
        coupling = b_k[:s] * g1_k[:s] / c_k[:s]
        step_w = (g0 - coupling.sum()) / (a - shrink.sum())
        total_n = n[:s].sum()
        step_w = step_w * (total_n / (total_n + self.DAMPING_OBSERVATIONS))
        if torch.isnan(step_w) or (w_cur + step_w < 0.0):
            step_w = torch.zeros_like(step_w)
        step_w = step_w.clamp(-self.MAX_STEP, self.MAX_STEP)
        new_w = (w_cur + step_w).clamp_max(self.MAX_SLOPE)

        step_bias = (g1_k - b_k * step_w) / c_k
        step_bias = step_bias * (n / (n + self.DAMPING_OBSERVATIONS))
        step_bias = torch.where(
            torch.isnan(step_bias), torch.zeros_like(step_bias), step_bias
        )
        step_bias = step_bias.clamp(-self.MAX_STEP, self.MAX_STEP)
        new_bias = (bias_cur + step_bias).clamp(
            -self.MAX_ABS_INTERCEPT, self.MAX_ABS_INTERCEPT
        )
        self.slope[0] = new_w
        self.intercepts.copy_(new_bias)
        self._sync_params_across_tp()
        self.info.mul_(self.INFO_RETENTION)
        self.grad.zero_()
        self.counts.mul_(self.INFO_RETENTION)
        self._refits += 1

    def _sync_params_across_tp(self) -> None:
        if (
            self._param_buf.device.type != "cuda"
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        try:
            from vllm.distributed import (
                get_tp_group,
                model_parallel_is_initialized,
                tensor_model_parallel_all_reduce,
            )

            if not model_parallel_is_initialized():
                return
            tp_group = get_tp_group()
            if int(getattr(tp_group, "world_size", 1) or 1) <= 1:
                return
            if getattr(tp_group, "device_communicator", None) is None:
                return
            sync = torch.zeros_like(self._param_buf)
            if int(getattr(tp_group, "rank_in_group", 0) or 0) == 0:
                sync[: 1 + self.num_speculative_steps].copy_(
                    self._param_buf[: 1 + self.num_speculative_steps]
                )
            synced = tensor_model_parallel_all_reduce(sync)
            self._param_buf[: 1 + self.num_speculative_steps].copy_(
                synced[: 1 + self.num_speculative_steps]
            )
        except Exception:
            return

    def calibrate_confidence_probs(
        self,
        confidence_probs: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        """Calibrate scalar confidence-head probabilities in place and record features.

        ``confidence_probs`` has shape ``[num_reqs, num_speculative_steps]`` in
        current batch order, and ``idx_mapping`` has either ``num_reqs *
        num_speculative_steps`` entries (per-(req, step) persistent slot) or
        ``num_reqs`` entries (per-req persistent slot).
        """
        num_reqs, num_steps = confidence_probs.shape
        assert num_steps == self.num_speculative_steps
        num_tokens = num_reqs * num_steps
        if num_tokens == 0:
            return
        if idx_mapping.numel() == num_reqs and num_steps > 1:
            token_idx_mapping = idx_mapping.repeat_interleave(num_steps)
        else:
            token_idx_mapping = idx_mapping[:num_tokens]

        if confidence_probs.device.type != "cuda":
            raw = confidence_probs.float()
            active = raw > 0.0
            eps = 1e-6
            clamped = raw.clamp(eps, 1.0 - eps)
            features = torch.log(clamped / (1.0 - clamped)).clamp(
                -_MAX_LOG_ODDS, _MAX_LOG_ODDS
            )
            probs = torch.sigmoid(
                self.slope.float() * features + self.intercepts.float()[None, :]
            )
            probs = torch.where(active, probs, torch.zeros_like(probs))
            confidence_probs.copy_(probs.to(confidence_probs.dtype))
            req_slots = token_idx_mapping.view(num_reqs, num_steps)[:, 0].to(
                torch.int64
            )
            valid = req_slots >= 0
            if valid.any():
                live_slots = req_slots[valid]
                live_active = active[valid]
                self.features[live_slots] = torch.where(
                    live_active, features[valid], self.features[live_slots]
                )
                self.predictions[live_slots] = torch.where(
                    live_active, probs[valid], self.predictions[live_slots]
                )
            return

        _tl_acceptance.launch_calibrate_confidence(
            self.features,
            self.predictions,
            confidence_probs,
            self.slope,
            self.intercepts,
            token_idx_mapping,
            num_steps=self.num_speculative_steps,
            max_log_odds=_MAX_LOG_ODDS,
        )
