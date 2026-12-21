# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification for DSpark speculative decoding."""

import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.utils import CpuGpuBuffer
from spark_ds41.sampling import tilelang_inputs
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.attn_utils import (
    get_attn_cg_support,
    get_query_lens_mismatch_unsupported_backend,
)
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdmittedDraftCounts
from spark_ds41.cluster_features import (
    get_additional_config,
    get_dead_rows_tau,
    get_expert_offload_config,
)
from spark_ds41.sampling.tilelang_inputs import DeadRows

logger = init_logger(__name__)
# Dead rows: verification rows past the first draft whose survival (running
# product of this step's confidences) falls below this threshold are marked
# as padding, so routed MoE skips them, and the request commits at most one
# token past its last live row. Decided on device, inside the draft combine,
# from the current drafts' confidences; the batch shape is unchanged. 0 = off.
_DEAD_ROWS_TAU = get_dead_rows_tau()
_CONFIGURED_FROM_VLLM_CONFIG = False


def configure_from_vllm_config(vllm_config: Any = None) -> float:
    """Update module ``_DEAD_ROWS_TAU`` from ``vllm_config.additional_config``."""
    global _DEAD_ROWS_TAU, _CONFIGURED_FROM_VLLM_CONFIG
    add_cfg = get_additional_config(vllm_config)
    if "dead_rows_tau" in add_cfg and add_cfg["dead_rows_tau"] is not None:
        _DEAD_ROWS_TAU = float(add_cfg["dead_rows_tau"])
        _CONFIGURED_FROM_VLLM_CONFIG = True
    elif _CONFIGURED_FROM_VLLM_CONFIG:
        _DEAD_ROWS_TAU = get_dead_rows_tau(vllm_config)
        _CONFIGURED_FROM_VLLM_CONFIG = False
    return _DEAD_ROWS_TAU


def dead_rows_enabled(vllm_config: Any = None) -> bool:
    """Whether an adaptive verification manager marks dead verification rows."""
    from spark_ds41.lite import get_lite_config

    tcfg = get_lite_config(vllm_config)
    if tcfg.enabled and (tcfg.speculative.dead_rows_tau or 0.0) > 0.0:
        return True
    if vllm_config is not None:
        return get_dead_rows_tau(vllm_config) > 0.0
    add_cfg = get_additional_config()
    if "dead_rows_tau" in add_cfg and add_cfg["dead_rows_tau"] is not None:
        return float(add_cfg["dead_rows_tau"]) > 0.0
    return _DEAD_ROWS_TAU > 0.0 or get_dead_rows_tau() > 0.0


if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.attn_utils import AttentionCGSupportInfo
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup


# Consecutive steps that may schedule drafts yet verify none before one step
# verifies a draft per request anyway (see ``get_num_tokens``).
EXPLORE_AFTER_IDLE_STEPS = 32

# Two-slope verification row-cost knee: once a step crosses one 16-row Tensor
# Core MMA tile, additional verification rows share the already-launched expert
# and dense weight tiles at a reduced marginal cost.
HIGH_ROW_COST_KNEE = 16
HIGH_ROW_COST_SCALE = 0.55
SINGLE_REQ_TILE_SPILL_SCALE = 2.0
# For single-request (c1) DSpark verification, cold-L2 routed MoE touches ~5.5
# distinct experts per live draft row (~+2.5-4.1 ms/row) without cross-request
# coalescing; scale the calibrated c1 row cost accordingly while leaving
# multi-request concurrency (c2..c16) and long copy-draft proposals untouched.
SINGLE_REQ_CALIBRATED_ROW_COST_SCALE = 2.5
WIDE_ROW_COST_KNEE = 32
CALIBRATED_HIGH_ROW_COST_SCALE = 0.65
CALIBRATED_WIDE_ROW_COST_SCALE = 0.50
SMALL_BATCH_L2_ROW_COST_BONUS = 0.76
SMALL_BATCH_COALESCE_REQS = 8
CALIBRATED_TILE_COST_SHARE = 0.30
CALIBRATED_STEP_TAU_CAP = 0.25
CALIBRATED_STALE_FIRST_DRAFT_SHRINK = 0.25
# Deterministic zero-timing Dinkelbach EMA for single-request (c1) DeadRows:
# tracks expected tokens / expected cost from TP-broadcast stale confidences
# anchored at the single-row routed-MoE marginal cost (C1_DINKELBACH_RC_SCALE *
# row_cost), so tau_c1 = R_ema * rc_dk adapts smoothly (~0.16-0.18 on prose,
# ~0.23-0.26 on code at row_cost=0.035) without over-pruning c1 drafts.
C1_DINKELBACH_ALPHA = 0.05
C1_DINKELBACH_RC_SCALE = 2.5
C1_DINKELBACH_RC_CAP = 0.25
C1_DINKELBACH_TAU_MAX = 0.38
C1_DINKELBACH_TAU_FLOOR = 0.14
_ONLINE_COST_DECAY = 0.97
_ONLINE_COST_MIN_RC = 0.02
_ONLINE_COST_MAX_RC = 0.50


class OnlineStepCostModel:
    """Exponentially decayed weighted least-squares fit of ``step_s = a + s * rows``
    for single-rank expert-offload shapes, where NVMe miss latency dominates marginal
    verification row cost and varies across prompts (e.g. code vs prose).

    A concurrency-scaled prior of 2 pseudo-passes at ``x_bar +/- num_reqs``
    passing through the observed mean ``(x_bar, y_bar)`` with relative slope
    ``min(prior_row_cost, 0.18)`` keeps the fit well-conditioned before 2+
    distinct row counts arrive without introducing off-center leverage or
    fixed-intercept distortion at multi-request concurrencies (c2..c16).
    """

    def __init__(
        self,
        prior_row_cost: float,
        *,
        decay: float = _ONLINE_COST_DECAY,
        prior_base_s: float = 0.10,
        min_row_cost: float = _ONLINE_COST_MIN_RC,
        max_row_cost: float = _ONLINE_COST_MAX_RC,
    ) -> None:
        self.prior_row_cost = max(min_row_cost, min(max_row_cost, float(prior_row_cost)))
        self.decay = float(decay)
        self.prior_base_s = float(prior_base_s)
        self.min_row_cost = float(min_row_cost)
        self.max_row_cost = float(max_row_cost)
        self._rc_init = min(self.prior_row_cost, 0.18)
        # Per-concurrency running sufficient statistics: [w, wx, wxx, wy, wxy].
        self._stats: dict[int, list[float]] = {}
        self._last_t: float | None = None
        self._last_reqs: int = 0
        self._last_rows: int = 0
        self._last_pure_decode: bool = False

    def observe(
        self,
        *,
        now_s: float,
        num_reqs: int,
        rows: int,
        pure_decode: bool,
    ) -> None:
        if (
            self._last_t is not None
            and self._last_pure_decode
            and self._last_reqs > 0
            and self._last_rows > 0
        ):
            dt = float(now_s - self._last_t)
            if 0.005 <= dt <= 1.5:
                st = self._stats.get(self._last_reqs)
                if st is None:
                    st = [0.0, 0.0, 0.0, 0.0, 0.0]
                    self._stats[self._last_reqs] = st
                g = self.decay
                x = float(self._last_rows)
                st[0] = st[0] * g + 1.0
                st[1] = st[1] * g + x
                st[2] = st[2] * g + x * x
                st[3] = st[3] * g + dt
                st[4] = st[4] * g + x * dt
        self._last_t = float(now_s)
        self._last_reqs = int(num_reqs)
        self._last_rows = int(rows)
        self._last_pure_decode = bool(pure_decode)

    def row_cost(self, num_reqs: int) -> float:
        n = max(1, int(num_reqs))
        st = self._stats.get(n)
        if st is None or st[0] < 1.0:
            return self.prior_row_cost
        w = st[0]
        x_bar = st[1] / w
        y_bar = st[3] / w
        s_xx = max(0.0, st[2] - w * x_bar * x_bar)
        s_xy = st[4] - w * x_bar * y_bar
        rc_init = self._rc_init
        a0 = y_bar / (1.0 + rc_init * x_bar) if y_bar > 0.0 else self.prior_base_s
        s0 = a0 * rc_init
        p_xx = 2.0 * (float(n) ** 2)
        denom = s_xx + p_xx
        if denom <= 1e-9:
            return self.prior_row_cost
        s = (s_xy + p_xx * s0) / denom
        a = y_bar - s * x_bar
        if a <= 0.005 or s <= 0.0:
            return self.min_row_cost if s <= 0.0 else self.prior_row_cost
        rc = s / a
        return max(self.min_row_cost, min(self.max_row_cost, float(rc)))
CALIBRATED_STALE_FIRST_DRAFT_PRIOR = 0.60
_CALIBRATED_INIT_PROBS: tuple[float, ...] = (0.68, 0.55, 0.50, 0.48, 0.46)


def _wave_padded_rows(rows: np.ndarray, num_reqs: int) -> np.ndarray:
    """Round admitted draft counts up to full active-request waves."""
    r = np.asarray(rows, dtype=np.int64)
    if r.size == 0 or num_reqs <= 1:
        return r.astype(np.float64)
    base = int(r.reshape(-1)[0])
    drafts = np.maximum(r - base, 0)
    padded = base + ((drafts + num_reqs - 1) // num_reqs) * num_reqs
    return padded.astype(np.float64)


def resolve_adaptive_cudagraph_mode(
    mode: CUDAGraphMode, *, piecewise_capture_available: bool
) -> CUDAGraphMode:
    """Select a separate decode route for variable-length verification."""
    if not mode.has_full_cudagraphs():
        return mode
    if mode == CUDAGraphMode.FULL_DECODE_ONLY or not piecewise_capture_available:
        return CUDAGraphMode.FULL_DECODE_ONLY
    return CUDAGraphMode.FULL_AND_PIECEWISE


def preparation_tail_sizes(
    capture_sizes: Iterable[int], max_num_tokens: int
) -> tuple[int, ...]:
    """Exact eager token counts past the capture limit, warmed once at startup."""
    capture_sizes = tuple(capture_sizes)
    size = capture_sizes[-1] if capture_sizes else 0
    tail_sizes = set()
    if size:
        tail_sizes.add(min(size + size // 2, max_num_tokens))
        while size < max_num_tokens:
            size = min(size * 2, max_num_tokens)
            tail_sizes.add(size)
        tail_sizes -= set(capture_sizes)
    return tuple(sorted(tail_sizes))


class AdaptiveVerificationManager:
    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        row_cost: float,
        planned_confidences: bool = False,
        num_draft_steps: int | None = None,
        *,
        tp_invariant_confidence: bool = False,
        calibrated_confidence: bool | Callable[[], bool] = False,
        single_req_calibrated_row_cost_scale: float = SINGLE_REQ_CALIBRATED_ROW_COST_SCALE,
        calibrated_high_row_cost_scale: float = CALIBRATED_HIGH_ROW_COST_SCALE,
        wide_row_cost_knee: int = WIDE_ROW_COST_KNEE,
        calibrated_wide_row_cost_scale: float = CALIBRATED_WIDE_ROW_COST_SCALE,
        c1_concave: bool = False,
        c1_dinkelbach: bool = False,
        online_row_cost: bool = False,
        utility_dead_rows: bool = False,
        max_cudagraph_tokens: int = 0,
        copy_admitted_drafts_to_host: bool = False,
        pp_size: int = 1,
        dead_rows_tau: float | None = None,
        lite_dead_rows_tau: float | None = None,
    ):
        self.req_states = req_states
        self.num_speculative_steps = req_states.num_speculative_steps
        self.num_draft_steps = num_draft_steps or self.num_speculative_steps
        self.step_steps = self.num_speculative_steps
        device = req_states.device
        self._copy_stream = torch.cuda.Stream(device)

        self.num_bonus_tokens = num_bonus_tokens
        # Rejection sampling verifies logits in one contiguous chunk; the
        # chunked path indexes by scheduled (untrimmed) offsets and cannot
        # address the compacted layout, so the budget must fit one chunk.
        self._max_total_logits = max_total_logits
        # The cost of one more verification row as a fraction of a step's fixed
        # cost: a recipe constant, so the budget is a rule of the inputs, the same
        # on every build and boot, with nothing timed.
        self.row_cost = row_cost
        self.high_row_cost_knee = HIGH_ROW_COST_KNEE
        self.high_row_cost_scale = HIGH_ROW_COST_SCALE
        self.single_req_tile_spill_scale = SINGLE_REQ_TILE_SPILL_SCALE
        self.tp_invariant_confidence = tp_invariant_confidence
        self.calibrated_confidence = calibrated_confidence
        self.planned_confidences = bool(planned_confidences)
        self.single_req_calibrated_row_cost_scale = float(
            single_req_calibrated_row_cost_scale
        )
        self.calibrated_high_row_cost_scale = float(calibrated_high_row_cost_scale)
        self.wide_row_cost_knee = int(wide_row_cost_knee)
        self.calibrated_wide_row_cost_scale = float(calibrated_wide_row_cost_scale)
        self.c1_concave = bool(c1_concave)
        self.c1_dinkelbach = c1_dinkelbach
        self._online_cost: OnlineStepCostModel | None = (
            OnlineStepCostModel(row_cost) if online_row_cost and row_cost > 0.0 else None
        )
        self.utility_dead_rows = bool(utility_dead_rows)
        self._pending_c1_obs: tuple[int, int, int, float, bool] | None = None
        self.max_cudagraph_tokens = int(max_cudagraph_tokens)
        self.pp_size = int(pp_size)
        self.dead_rows_tau = float(
            _DEAD_ROWS_TAU if dead_rows_tau is None else dead_rows_tau
        )
        self.lite_dead_rows_tau = (
            None if lite_dead_rows_tau is None else float(lite_dead_rows_tau)
        )
        self._lite_req_ids: set[str] | None = None
        self._has_admitted_drafts = False
        self._step_dead_rows_tau: float | None = None
        self._step_dead_rows_rc: float | None = None
        self._c1_dinkelbach_rate: float | None = None
        self._draft_depth_provider: Callable[[np.ndarray], np.ndarray] | None = None
        self._batch_max_query_len: int | None = None
        self._dead_row_cut = torch.empty(
            req_states.max_num_reqs, dtype=torch.int32, device=device
        )
        if self.dead_rows_tau > 0:
            logger.info(
                "DSpark dead verification rows below survival %.3g", self.dead_rows_tau
            )
        self.query_start_loc = query_start_loc
        self._batch_budget: tuple[dict[str, int], dict[str, int], int] | None = None
        max_num_reqs = req_states.max_num_reqs
        # Current per-slot confidences, and with copy drafts (planned_confidences)
        # the confidences a later step's budget reads: a copy's are those of the
        # proposal after the current one, whose rows the scheduler lays out from
        # the same copy state. One buffer, so one broadcast keeps both TP-wide.
        self._confidence_buffer = torch.empty(
            (1 + planned_confidences, max_num_reqs, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )
        self._confidence_probs = self._confidence_buffer[0]
        self._planned_probs = self._confidence_buffer[-1]
        self._realloc_ring_size = 4
        self._realloc_ring_idx = 0
        self._realloc_host_ring = torch.empty(
            (self._realloc_ring_size, 2 * max_num_reqs),
            dtype=torch.int32,
            pin_memory=device.type == "cuda",
        )
        self._realloc_host_np = self._realloc_host_ring.numpy()
        self._realloc_gpu_ring = torch.zeros(
            (self._realloc_ring_size, 2 * max_num_reqs),
            dtype=torch.int32,
            device=device,
        )
        self._batch_draft_capacity = self._realloc_gpu_ring[0, :max_num_reqs]
        self._num_non_draft_tokens = self._realloc_gpu_ring[
            0, max_num_reqs : 2 * max_num_reqs
        ]
        self._cu_num_logits = torch.empty_like(query_start_loc)
        self._copy_admitted_drafts_to_host = bool(copy_admitted_drafts_to_host)
        self.step_admitted_draft_tokens: AdmittedDraftCounts | None = None
        if self._copy_admitted_drafts_to_host:
            self._admitted_drafts_cpu = torch.empty(
                max_num_reqs,
                dtype=torch.int32,
                pin_memory=device.type == "cuda",
            )
            self._admitted_drafts_event = torch.cuda.Event(blocking=True)

        # Three D2H slots form a non-blocking ring so record_confidences never
        # stalls waiting for the previous step's DSpark copy; sync is deferred
        # to get_num_tokens(), after Step N-1 has already completed on GPU.
        self._stale_ring_size = 3
        self._stale_confidences = [
            CpuGpuBuffer(
                max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(self._stale_ring_size)
        ]
        self._copy_events = [
            torch.cuda.Event(blocking=True) for _ in range(self._stale_ring_size)
        ]
        self._slot_in_flight = [False] * self._stale_ring_size
        self._slot_pending_resets: list[list[int]] = [
            [] for _ in range(self._stale_ring_size)
        ]
        self._pending_resets: list[int] = []
        # The new requests' confidence rows, set to 1 together (apply_staged_writes).
        self._new_rows: list[int] = []
        self._stale_idx = 0
        self._last_write_idx: int | None = None
        self._pending_sync_idx: int | None = None
        self._pp_calibrated_override: bool | None = None
        init_stale = self._initial_stale_values()
        for slot in self._stale_confidences:
            slot.np[:] = init_stale

    def _ring_state(self) -> tuple[int, list[bool], list[list[int]]]:
        ring_len = len(self._stale_confidences)
        in_flight = getattr(self, "_slot_in_flight", None)
        if in_flight is None or len(in_flight) != ring_len:
            in_flight = [False] * ring_len
            self._slot_in_flight = in_flight
        slot_resets = getattr(self, "_slot_pending_resets", None)
        if slot_resets is None or len(slot_resets) != ring_len:
            slot_resets = [[] for _ in range(ring_len)]
            self._slot_pending_resets = slot_resets
        return ring_len, in_flight, slot_resets

    def _ensure_stale_synced(self) -> None:
        """Complete any deferred D2H copy for ``self._stale_idx`` before CPU
        budgeting reads it."""
        sync_idx = getattr(self, "_pending_sync_idx", None)
        if sync_idx is None:
            return
        self._pending_sync_idx = None
        ring_len, in_flight, slot_resets = self._ring_state()
        if sync_idx < ring_len:
            if in_flight[sync_idx]:
                with gpu_sync_allowed():
                    self._copy_events[sync_idx].synchronize()
                in_flight[sync_idx] = False
            resets = slot_resets[sync_idx]
            legacy_resets = getattr(self, "_pending_resets", None)
            if resets or legacy_resets:
                init_val = self._initial_stale_values()
                if resets:
                    self._stale_confidences[sync_idx].np[resets] = init_val
                    resets.clear()
                if legacy_resets:
                    self._stale_confidences[sync_idx].np[legacy_resets] = init_val
                    legacy_resets.clear()

    def _initial_stale_values(self) -> np.ndarray:
        if self._is_calibrated():
            priors = _CALIBRATED_INIT_PROBS
            return np.array(
                [
                    priors[min(i, len(priors) - 1)]
                    for i in range(self.num_speculative_steps)
                ],
                dtype=np.float32,
            )
        return np.ones(self.num_speculative_steps, dtype=np.float32)

    def add_request(self, req_idx: int) -> None:
        ring_len, in_flight, slot_resets = self._ring_state()
        init_val = self._initial_stale_values()
        for slot_i in range(ring_len):
            if in_flight[slot_i]:
                slot_resets[slot_i].append(req_idx)
            else:
                self._stale_confidences[slot_i].np[req_idx] = init_val
        self._pending_resets.append(req_idx)
        self._new_rows.append(req_idx)

    def apply_staged_writes(self) -> None:
        """Set the new requests' confidences to 1 in one launch."""
        if self._new_rows:
            rows = async_tensor_h2d(
                self._new_rows, dtype=torch.int64, device=self._confidence_probs.device
            )
            tilelang_inputs.fill_rows(rows, self._confidence_probs, 1.0)
            if self._confidence_buffer.shape[0] > 1:
                # Nothing of the slot's previous request reaches a later budget.
                tilelang_inputs.fill_rows(rows, self._planned_probs, 1.0)
            self._new_rows.clear()

    def warm_tail_shapes(
        self, run_dummy: Callable[..., object], capture_sizes: list[int]
    ) -> None:
        """Run each eager token count past the capture limit once, untimed, so its
        kernels compile before the first long prefill does."""
        max_num_tokens = self.req_states.max_num_batched_tokens
        for num_tokens in preparation_tail_sizes(capture_sizes, max_num_tokens):
            run_dummy(num_tokens=num_tokens)
            if torch.cuda.is_available():
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

    def warmup_budget_kernel(self) -> None:
        self.load_draft_budget_kernels()

    def load_draft_budget_kernels(self) -> None:
        """Run the draft-budget selection once at its smallest and largest shapes,
        so its kernels are loaded at startup rather than on the first step that
        trims a budget."""
        device = self._confidence_probs.device
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        probs = torch.ones_like(self._confidence_probs)
        max_reqs = probs.shape[0]
        for steps in dict.fromkeys((num_draft_steps, self.num_speculative_steps)):
            step_probs = probs[:, :steps]
            for num_reqs, draft_budget in ((1, 1), (max_reqs, max_reqs * steps - 1)):
                if not 0 < draft_budget < num_reqs * steps:
                    continue
                capacities = torch.full(
                    (num_reqs,),
                    steps,
                    dtype=self._batch_draft_capacity.dtype,
                    device=device,
                )
                idx_mapping = torch.arange(num_reqs, dtype=torch.int64, device=device)
                tilelang_inputs.assign_draft_budget(
                    step_probs, idx_mapping, capacities, draft_budget, steps
                )
        torch.cuda.synchronize(device)

    def record_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        planned: torch.Tensor | None = None,
    ) -> None:
        """Publish this step's raw confidences for the ranking kernel and start
        copying them to the CPU, where a later step's budget reads them; with
        copy drafts, ``planned`` holds what that budget reads instead."""
        ring_len, in_flight, slot_resets = self._ring_state()
        prev_write = getattr(self, "_last_write_idx", None)
        if prev_write is not None and prev_write < ring_len:
            # Promote the previous step's in-flight slot without stalling here;
            # get_num_tokens() will synchronize it after that step finishes.
            self._stale_idx = prev_write
            self._pending_sync_idx = prev_write
        write_idx = (self._stale_idx + 1) % ring_len
        if in_flight[write_idx]:
            # Only triggered if record_confidences() ran ring_len times without
            # an intervening get_num_tokens() (e.g. warmup or synthetic loops).
            with gpu_sync_allowed():
                self._copy_events[write_idx].synchronize()
            in_flight[write_idx] = False
        slot_resets[write_idx].clear()

        assert (planned is not None) == (self._confidence_buffer.shape[0] > 1)
        if planned is not None and confidence_probs.is_cuda:
            tilelang_inputs.scatter_rows_pair(
                input_batch.idx_mapping,
                confidence_probs,
                self._confidence_probs,
                planned,
                self._planned_probs,
            )
        else:
            tilelang_inputs.scatter_rows(
                input_batch.idx_mapping, confidence_probs, self._confidence_probs
            )
            if planned is not None:
                tilelang_inputs.scatter_rows(
                    input_batch.idx_mapping, planned, self._planned_probs
                )
        if getattr(input_batch, "has_prefill", False):
            # Requests still mid-prefill after this step have not reached the
            # end of their prompt; keep their confidences at 1 until their
            # final prefill chunk emits a real draft proposal.
            incomplete_prefill_np = (
                input_batch.num_computed_prefill_tokens_np
                + input_batch.num_scheduled_tokens
                < input_batch.prefill_len_np
            )
            if incomplete_prefill_np.any():
                mid_prefill_slots = input_batch.idx_mapping_np[
                    incomplete_prefill_np
                ].tolist()
                if in_flight[self._stale_idx] and self.req_states.device.type == "cuda":
                    slot_resets[self._stale_idx].extend(mid_prefill_slots)
                else:
                    self._stale_confidences[self._stale_idx].np[mid_prefill_slots] = (
                        self._initial_stale_values()
                    )
                    if in_flight[self._stale_idx]:
                        slot_resets[self._stale_idx].extend(mid_prefill_slots)
                self._pending_resets.extend(mid_prefill_slots)
                self._new_rows.extend(mid_prefill_slots)
                self.apply_staged_writes()
        # Replicated projections may differ through unordered floating-point
        # reductions unless both the TP group's reductions and the confidence
        # head are rank-invariant. Both CPU graph selection and GPU request
        # compaction must consume one TP-wide confidence snapshot.
        tp_group = get_tp_group()
        if tp_group.world_size > 1 and not (
            getattr(self, "tp_invariant_confidence", False)
            and getattr(
                getattr(tp_group, "device_communicator", None),
                "rank_order_reduce_scatter",
                False,
            )
        ):
            tp_group.broadcast(self._confidence_buffer, src=0)
        write_slot = self._stale_confidences[write_idx]
        write_cpu = getattr(write_slot, "cpu", None)
        current_stream = torch.cuda.current_stream(self.req_states.device)
        total_rows = int(self._planned_probs.shape[0])
        active_slots = getattr(self.req_states, "req_id_to_index", None)
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if active_slots and idx_np is not None and len(idx_np) > 0:
            copy_rows = min(
                max(max(active_slots.values()), int(idx_np.max())) + 1,
                total_rows,
            )
        else:
            copy_rows = total_rows
        # The next step can scatter into _planned_probs before the side
        # stream finishes reading it. Freeze this slot on the producer stream.
        write_slot.gpu[:copy_rows].copy_(self._planned_probs[:copy_rows])
        self._copy_stream.wait_stream(current_stream)
        with stream(self._copy_stream, current_stream):
            if write_cpu is not None:
                write_cpu[:copy_rows].copy_(
                    write_slot.gpu[:copy_rows], non_blocking=True
                )
            else:
                write_slot.copy_to_cpu()
            self._copy_events[write_idx].record()
        in_flight[write_idx] = True
        self._last_write_idx = write_idx

    def prepare_pp_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        planned: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, bool]:
        """Prepare TP-agreed per-batch confidence slice for lockstep PP broadcast."""
        planes = self._confidence_buffer.shape[0]
        assert (planned is not None) == (planes > 1)
        if planes > 1:
            assert planned is not None
            slice_buf = torch.stack(
                (confidence_probs.to(torch.float32), planned.to(torch.float32)), dim=0
            ).contiguous()
        else:
            slice_buf = confidence_probs.to(torch.float32).unsqueeze(0).contiguous()
        if getattr(input_batch, "has_prefill", False):
            incomplete_prefill_np = (
                input_batch.num_computed_prefill_tokens_np
                + input_batch.num_scheduled_tokens
                < input_batch.prefill_len_np
            )
            if incomplete_prefill_np.any():
                mid_idx = async_tensor_h2d(
                    np.flatnonzero(incomplete_prefill_np),
                    dtype=torch.int64,
                    device=slice_buf.device,
                )
                slice_buf[:, mid_idx, :] = 1.0
        tp_group = get_tp_group()
        if tp_group.world_size > 1 and not (
            getattr(self, "tp_invariant_confidence", False)
            and getattr(
                getattr(tp_group, "device_communicator", None),
                "rank_order_reduce_scatter",
                False,
            )
        ):
            tp_group.broadcast(slice_buf, src=0)
        calibrated = getattr(self, "calibrated_confidence", False)
        is_cal = bool(calibrated()) if callable(calibrated) else bool(calibrated)
        return slice_buf, is_cal

    def apply_pp_confidences(
        self,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        conf_slice: torch.Tensor,
        is_calibrated_tensor: torch.Tensor,
    ) -> None:
        """Apply broadcasted PP confidences identically on every PP stage."""
        if idx_mapping.is_cuda:
            tilelang_inputs.scatter_rows(
                idx_mapping, conf_slice[0], self._confidence_probs
            )
            if self._confidence_buffer.shape[0] > 1:
                tilelang_inputs.scatter_rows(
                    idx_mapping, conf_slice[-1], self._planned_probs
                )
        else:
            idx_long = idx_mapping.long()
            self._confidence_probs.index_copy_(0, idx_long, conf_slice[0])
            if self._confidence_buffer.shape[0] > 1:
                self._planned_probs.index_copy_(0, idx_long, conf_slice[-1])
        if getattr(self, "_pp_calibrated_override", None) is None:
            with gpu_sync_allowed():
                self._pp_calibrated_override = bool(int(is_calibrated_tensor.item()))
        if idx_mapping.is_cuda and getattr(self, "_copy_stream", None) is not None:
            ring_len, in_flight, slot_resets = self._ring_state()
            write_idx = (self._stale_idx + 1) % ring_len
            if in_flight[write_idx]:
                with gpu_sync_allowed():
                    self._copy_events[write_idx].synchronize()
            slot_resets[write_idx].clear()
            # PP consumes the current step, so pre-scatter resets are
            # already reflected in this snapshot. Only later resets apply.
            self._pending_resets.clear()
            slot = self._stale_confidences[write_idx]
            current_stream = torch.cuda.current_stream(self.req_states.device)
            slot.gpu.copy_(self._planned_probs)
            self._copy_stream.wait_stream(current_stream)
            with torch.cuda.stream(self._copy_stream):
                slot.cpu.copy_(slot.gpu, non_blocking=True)
                self._copy_events[write_idx].record(self._copy_stream)
            in_flight[write_idx] = True
            self._stale_idx = write_idx
            self._pending_sync_idx = write_idx
        else:
            with gpu_sync_allowed():
                planned_np = conf_slice[-1].detach().cpu().numpy()
            self._stale_confidences[self._stale_idx].np[idx_mapping_np] = planned_np

    def _is_calibrated(self) -> bool:
        override = getattr(self, "_pp_calibrated_override", None)
        if override is not None:
            return override
        calibrated = getattr(self, "calibrated_confidence", False)
        if callable(calibrated):
            return bool(calibrated())
        return bool(calibrated)

    def _calibrated_row_cost(self, *, num_reqs: int = 1) -> float:
        if not (self.row_cost > 0.0 and self._is_calibrated()):
            return self.row_cost
        online = getattr(self, "_online_cost", None)
        if online is not None:
            return online.row_cost(max(1, int(num_reqs)))
        if num_reqs <= 1:
            c1_scale = float(
                getattr(
                    self,
                    "single_req_calibrated_row_cost_scale",
                    SINGLE_REQ_CALIBRATED_ROW_COST_SCALE,
                )
            )
            return self.row_cost * c1_scale
        l2_bonus = float(
            getattr(
                self,
                "small_batch_l2_row_cost_bonus",
                SMALL_BATCH_L2_ROW_COST_BONUS,
            )
        )
        req_scale = (
            1.0 + l2_bonus / float(num_reqs)
            if num_reqs < SMALL_BATCH_COALESCE_REQS
            else 1.0
        )
        return self.row_cost * req_scale

    def _c1_calibrated_row_cost(self, *, num_reqs: int = 1, max_rows: int = 0) -> float:
        del max_rows
        return self._calibrated_row_cost(num_reqs=num_reqs)

    def _step_cost(
        self, rows: np.ndarray, *, num_sampling_requests: int = 1
    ) -> np.ndarray:
        """Relative verification step cost with Tensor Core MMA and MoE knees.

        With calibrated confidences, prices each base-block / post-knee region
        continuously without discontinuities across batch sizes or TP ranks.
        """
        knee = getattr(self, "high_row_cost_knee", HIGH_ROW_COST_KNEE)
        if self._is_calibrated() and self.row_cost > 0.0:
            if num_sampling_requests <= 1:
                base_block = int(
                    getattr(self, "num_bonus_tokens", 1)
                    + getattr(
                        self,
                        "num_draft_steps",
                        getattr(self, "num_speculative_steps", 5),
                    )
                )
                c1_rc = self._calibrated_row_cost(num_reqs=1)
                spill = float(
                    getattr(
                        self,
                        "single_req_tile_spill_scale",
                        SINGLE_REQ_TILE_SPILL_SCALE,
                    )
                )
                r1 = np.minimum(rows, base_block)
                if knee > base_block:
                    if getattr(self, "c1_concave", False):
                        hi_scale = float(
                            getattr(
                                self,
                                "calibrated_high_row_cost_scale",
                                CALIBRATED_HIGH_ROW_COST_SCALE,
                            )
                        )
                        wide_knee = int(
                            getattr(self, "wide_row_cost_knee", WIDE_ROW_COST_KNEE)
                        )
                        wide_scale = float(
                            getattr(
                                self,
                                "calibrated_wide_row_cost_scale",
                                CALIBRATED_WIDE_ROW_COST_SCALE,
                            )
                        )
                        r2 = np.maximum(np.minimum(rows, knee) - base_block, 0)
                        if wide_knee > knee:
                            r3 = np.maximum(np.minimum(rows, wide_knee) - knee, 0)
                            r4 = np.maximum(rows - wide_knee, 0)
                            return (
                                1.0
                                + c1_rc * r1
                                + self.row_cost * r2
                                + (self.row_cost * hi_scale) * r3
                                + (self.row_cost * wide_scale) * r4
                            )
                        r3 = np.maximum(rows - knee, 0)
                        return (
                            1.0
                            + c1_rc * r1
                            + self.row_cost * r2
                            + (self.row_cost * hi_scale) * r3
                        )
                    r2 = np.maximum(np.minimum(rows, knee) - base_block, 0)
                    r3 = np.maximum(rows - knee, 0)
                    return 1.0 + c1_rc * r1 + self.row_cost * r2 + (c1_rc * spill) * r3
                return (
                    1.0
                    + c1_rc * r1
                    + (c1_rc * spill) * np.maximum(rows - base_block, 0)
                )
            eff_rc = self._calibrated_row_cost(num_reqs=num_sampling_requests)
            custom_hi = getattr(self, "high_row_cost_scale", HIGH_ROW_COST_SCALE)
            if custom_hi != HIGH_ROW_COST_SCALE:
                hi_scale = float(custom_hi)
            else:
                hi_scale = float(
                    getattr(
                        self,
                        "calibrated_high_row_cost_scale",
                        CALIBRATED_HIGH_ROW_COST_SCALE,
                    )
                )
            wide_knee = int(getattr(self, "wide_row_cost_knee", WIDE_ROW_COST_KNEE))
            wide_scale = float(
                getattr(
                    self,
                    "calibrated_wide_row_cost_scale",
                    CALIBRATED_WIDE_ROW_COST_SCALE,
                )
            )
            tile_share = float(
                getattr(self, "calibrated_tile_cost_share", CALIBRATED_TILE_COST_SHARE)
            )
            if knee > 0:

                def _piecewise(x: np.ndarray) -> np.ndarray:
                    r1 = np.minimum(x, knee)
                    if wide_knee > knee:
                        r2 = np.maximum(np.minimum(x, wide_knee) - knee, 0)
                        r3 = np.maximum(x - wide_knee, 0)
                        return r1 + hi_scale * r2 + wide_scale * r3
                    return r1 + hi_scale * np.maximum(x - knee, 0)

                rows_f64 = np.asarray(rows, dtype=np.float64)
                effective_rows = (1.0 - tile_share) * _piecewise(rows_f64)
                if tile_share > 0.0:
                    effective_rows = effective_rows + tile_share * _piecewise(
                        _wave_padded_rows(rows, int(num_sampling_requests))
                    )
            else:
                effective_rows = rows
            return 1.0 + eff_rc * effective_rows

        if num_sampling_requests <= 1:
            scale = getattr(
                self,
                "single_req_tile_spill_scale",
                SINGLE_REQ_TILE_SPILL_SCALE,
            )
        else:
            scale = getattr(self, "high_row_cost_scale", HIGH_ROW_COST_SCALE)
        if knee > 0 and scale != 1.0:
            effective_rows = np.minimum(rows, knee) + scale * np.maximum(
                rows - knee, 0
            )
        else:
            effective_rows = rows
        return 1.0 + self.row_cost * effective_rows

    def effective_dead_rows_tau(self, num_reqs: int = 1) -> float:
        """Survival threshold for dead-row pruning on host and device."""
        tau = float(getattr(self, "dead_rows_tau", 0.0))
        if tau <= 0.0:
            return 0.0
        if self._is_calibrated() and self.row_cost > 0.0:
            eff_row_cost = self._calibrated_row_cost(num_reqs=num_reqs)
            return min(tau, 2.0 * eff_row_cost / (1.0 + 3.0 * eff_row_cost))
        return tau

    def _c1_dinkelbach_tau(self, stale_row: np.ndarray, base_tau: float) -> float:
        """Deterministic TP-invariant Dinkelbach survival cut for c1 DSpark steps.

        Computes tau = R_ema * rc_dk using only TP-broadcast stale confidences
        (zero wall-clock timing, bitwise identical on every TP rank). Adapts
        automatically across workloads (~0.22 on prose, ~0.32 on code) while
        staying strictly within [tau_floor, C1_DINKELBACH_TAU_MAX].
        """
        eff_rc = self._calibrated_row_cost(num_reqs=1)
        rc_dk = min(
            C1_DINKELBACH_RC_CAP,
            max(eff_rc, C1_DINKELBACH_RC_SCALE * float(self.row_cost)),
        )
        rate = getattr(self, "_c1_dinkelbach_rate", None)
        if rate is None:
            rate = 2.0 / (1.0 + 3.0 * rc_dk)
        tau_floor = min(base_tau, C1_DINKELBACH_TAU_FLOOR)
        tau_now = min(C1_DINKELBACH_TAU_MAX, max(tau_floor, rate * rc_dk))
        if stale_row.size > 0:
            surv = np.cumprod(stale_row.astype(np.float64, copy=False))
            live = int(np.count_nonzero(surv >= tau_now))
            exp_k = 1.0 + float(surv[:live].sum())
            exp_c = 1.0 + rc_dk * (live + 1.0)
            rate = (1.0 - C1_DINKELBACH_ALPHA) * rate + C1_DINKELBACH_ALPHA * (
                exp_k / exp_c
            )
            self._c1_dinkelbach_rate = float(rate)
        return float(tau_now)

    def get_num_tokens(
        self,
        num_tokens_per_req: dict[str, int],
        draft_tokens: dict[str, list[int]],
    ) -> int:
        """Token count once the draft budget is trimmed to fit.

        The budget maximises expected tokens per unit of step cost: the step's
        sampling requests plus the survival probabilities of the admitted draft
        slots (best first), over ``1 + row_cost * rows``, where ``rows`` counts
        the step's non-draft rows and admitted draft rows; within the one-chunk
        logits limit. Stashes it in ``_batch_budget`` for the compaction and
        reallocation that follow in the same step.
        """
        req_ids = list(num_tokens_per_req)
        num_reqs = len(req_ids)
        scheduled_tokens = np.fromiter(
            num_tokens_per_req.values(), dtype=np.int32, count=num_reqs
        )
        scheduled_drafts = np.fromiter(
            (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        slots = np.fromiter(
            (self.req_states.req_id_to_index[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=len(req_ids),
        )
        # The scheduler's drafts, not a rank's own view of the latest proposal:
        # the budget reads only what every rank holds alike (these and the
        # confidence snapshot), so every rank lays out the same step (#852).
        # When dynamic DSpark draft depth (5 <-> 7) is active, every TP rank
        # proposed the exact same depth on the previous step, so capping
        # DSpark requests to that TP-identical depth avoids running wider
        # target graphs on base-depth (5-draft) steps.
        eligible_drafts = scheduled_drafts
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        depth_provider = getattr(self, "_draft_depth_provider", None)
        if callable(depth_provider) and num_reqs > 0:
            slot_depths = np.asarray(depth_provider(slots), dtype=np.int32)
            if slot_depths.shape == (num_reqs,):
                dspark_sched = (scheduled_drafts > 0) & (
                    scheduled_drafts <= num_draft_steps
                )
                if np.any(dspark_sched):
                    eligible_drafts = scheduled_drafts.copy()
                    eligible_drafts[dspark_sched] = np.minimum(
                        scheduled_drafts[dspark_sched],
                        np.maximum(slot_depths[dspark_sched], 0),
                    )
        step_steps = (
            num_draft_steps
            if int(eligible_drafts.max(initial=0)) <= num_draft_steps
            else self.num_speculative_steps
        )
        max_draft_budget = min(
            int(eligible_drafts.sum()),
            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
        )
        max_cg = int(getattr(self, "max_cudagraph_tokens", 0))
        non_draft_total = int(num_non_draft_tokens.sum())
        max_non_draft = int(num_non_draft_tokens.max(initial=0))
        if (
            max_cg > 0
            and num_reqs > 0
            and max_non_draft <= self.num_bonus_tokens
            and non_draft_total <= max_cg
        ):
            # Keep pure-decode verification (e.g. concurrent CopyDrafter bursts)
            # within max_cudagraph_capture_size instead of spilling to eager.
            max_draft_budget = min(max_draft_budget, max_cg - non_draft_total)
        num_drafts_per_req = {
            req_id: int(num_drafts)
            for req_id, num_drafts in zip(req_ids, eligible_drafts, strict=True)
        }
        num_non_draft_tokens_per_req = {
            req_id: int(num_tokens)
            for req_id, num_tokens in zip(req_ids, num_non_draft_tokens, strict=True)
        }
        num_sampling_requests = np.count_nonzero(
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
            >= self.req_states.prefill_len.np[slots]
        )
        verifying_mask = eligible_drafts > 0
        num_verification_reqs = int(np.count_nonzero(verifying_mask))
        eff_reqs = num_verification_reqs if num_verification_reqs > 0 else num_reqs
        if getattr(self, "pp_size", 1) > 1:
            eff_reqs = max(eff_reqs, len(self.req_states.req_id_to_index))
        tau = self.effective_dead_rows_tau(num_reqs=eff_reqs)
        lite_ids = getattr(self, "_lite_req_ids", None)
        raw_lite_tau = getattr(self, "lite_dead_rows_tau", None)
        lite_tau = float(raw_lite_tau) if raw_lite_tau is not None else 0.0
        req_is_lite = (
            np.array([rid in lite_ids for rid in req_ids], dtype=bool)
            if (lite_ids and lite_tau > tau)
            else None
        )
        all_verifying_lite = bool(
            req_is_lite is not None
            and num_verification_reqs > 0
            and np.all(req_is_lite[verifying_mask])
        )
        step_base_tau = max(tau, lite_tau) if all_verifying_lite else tau
        idle = getattr(self, "_steps_without_drafts", 0)
        dspark_verifying = verifying_mask & (eligible_drafts <= num_draft_steps)
        self._ensure_stale_synced()
        stale_confidences = self._stale_confidences[self._stale_idx].np[
            slots, :step_steps
        ]
        if (
            num_reqs == 1
            and self._is_calibrated()
            and step_base_tau > 0.0
            and int(eligible_drafts.max(initial=0)) <= num_draft_steps
            and int(num_sampling_requests) > 0
        ):
            # All <=num_draft_steps DSpark slots fit in the single 16-row Tensor Core tile;
            # let device DeadRows prune on current-step confidences rather than
            # intersecting against 1-step-stale host confidences (p_k^2).
            draft_budget = max_draft_budget
            if (
                getattr(self, "utility_dead_rows", False)
                and self.row_cost > 0.0
                and not all_verifying_lite
            ):
                self._step_dead_rows_rc = float(self._calibrated_row_cost(num_reqs=1))
                self._step_dead_rows_tau = None
            else:
                self._step_dead_rows_rc = None
                self._step_dead_rows_tau = step_base_tau
                if (
                    getattr(self, "c1_dinkelbach", False)
                    and self.row_cost > 0.0
                    and not all_verifying_lite
                    and eligible_drafts[0] > 0
                ):
                    self._step_dead_rows_tau = self._c1_dinkelbach_tau(
                        stale_confidences[0, : int(eligible_drafts[0])], step_base_tau
                    )
        else:
            self._step_dead_rows_rc = None
            stale_f64 = stale_confidences.astype(np.float64, copy=True)
            if self._is_calibrated() and stale_f64.shape[1] > 0 and idle < 2:
                dspark_mask = eligible_drafts <= num_draft_steps
                shrink0 = float(
                    getattr(
                        self,
                        "calibrated_stale_first_draft_shrink",
                        CALIBRATED_STALE_FIRST_DRAFT_SHRINK,
                    )
                )
                prior0 = float(
                    getattr(
                        self,
                        "calibrated_stale_first_draft_prior",
                        CALIBRATED_STALE_FIRST_DRAFT_PRIOR,
                    )
                )
                if shrink0 > 0.0 and np.any(dspark_mask):
                    stale_f64[dspark_mask, 0] = (
                        1.0 - shrink0
                    ) * stale_f64[dspark_mask, 0] + shrink0 * prior0
            survival_probability = np.cumprod(stale_f64, axis=1)
            steps = np.arange(step_steps)
            valid = steps[None, :] < eligible_drafts[:, None]
            if req_is_lite is not None:
                per_req_tau = np.where(req_is_lite, max(tau, lite_tau), tau)
                valid &= survival_probability >= per_req_tau[:, None]
            elif tau > 0:
                # Never admit draft slots on the host that the device dead-row
                # threshold will immediately mask as padding.
                valid &= survival_probability >= tau
            scores = np.sort(survival_probability[valid])[::-1]
            scores = scores[:max_draft_budget]
            if 0 < num_verification_reqs < num_reqs:
                # Isolate decode-draft utility from sunk concurrent prefill rows.
                base_tokens = num_verification_reqs * self.num_bonus_tokens
                expected_tokens = np.concatenate(
                    ([base_tokens], base_tokens + np.cumsum(scores))
                )
                rows = int(num_non_draft_tokens[verifying_mask].sum()) + np.arange(
                    len(scores) + 1
                )
                costs = self._step_cost(
                    rows, num_sampling_requests=num_verification_reqs
                )
            else:
                expected_tokens = np.concatenate(
                    ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
                )
                rows = int(num_non_draft_tokens.sum()) + np.arange(len(scores) + 1)
                costs = self._step_cost(
                    rows, num_sampling_requests=int(num_sampling_requests)
                )
            utilities = expected_tokens / costs
            draft_budget = int(np.argmax(utilities))
            if (
                0 < num_verification_reqs < num_reqs
                and self._is_calibrated()
                and step_base_tau > 0.0
                and draft_budget > 0
                and len(scores) > 0
            ):
                k_ref = min(draft_budget, len(scores) - 1)
                marginal_s = float(
                    expected_tokens[k_ref]
                    * (costs[k_ref + 1] - costs[k_ref])
                    / costs[k_ref]
                )
                step_cap = float(
                    getattr(self, "calibrated_step_tau_cap", CALIBRATED_STEP_TAU_CAP)
                )
                self._step_dead_rows_tau = max(
                    step_base_tau, min(step_cap, marginal_s)
                )
            else:
                self._step_dead_rows_tau = step_base_tau
        # The confidences come from an estimator that learns only from admitted
        # live drafts, so a long run of empty budgets -- or of device DeadRows
        # pruning every DSpark draft to 0 -- would leave it without the evidence
        # to ever admit one again. Periodically verify with DeadRows disabled
        # to keep it grounded.
        step_rc = getattr(self, "_step_dead_rows_rc", None)
        step_tau = getattr(self, "_step_dead_rows_tau", None)
        if step_rc is not None and step_rc > 0.0:
            dead_cutoff = float(step_rc) / (1.0 + float(step_rc))
            dead_rows_strict_gt = True
        elif step_tau is not None and step_tau > 0.0:
            dead_cutoff = float(step_tau)
            dead_rows_strict_gt = False
        else:
            dead_cutoff = 0.0
            dead_rows_strict_gt = False

        has_dspark_verifying = bool(np.any(dspark_verifying))
        dead_rows_starved = False
        if (
            dead_cutoff > 0.0
            and has_dspark_verifying
            and stale_confidences.shape[1] > 0
        ):
            raw_p0 = stale_confidences[dspark_verifying, 0]
            if dead_rows_strict_gt:
                dead_rows_starved = bool(np.all(~(raw_p0 > dead_cutoff)))
            else:
                dead_rows_starved = bool(np.all(~(raw_p0 >= dead_cutoff)))

        if (draft_budget == 0 and max_draft_budget > 0) or dead_rows_starved:
            idle += 1
            if idle >= EXPLORE_AFTER_IDLE_STEPS:
                if draft_budget == 0:
                    draft_budget = min(num_reqs, max_draft_budget)
                elif dead_rows_starved and num_reqs > 1:
                    copy_drafts = int(eligible_drafts[~dspark_verifying].sum())
                    min_dspark_budget = min(
                        copy_drafts + int(np.count_nonzero(dspark_verifying)),
                        max_draft_budget,
                    )
                    draft_budget = max(draft_budget, min_dspark_budget)
                self._step_dead_rows_tau = 0.0
                self._step_dead_rows_rc = None
                idle = 0
        elif max_draft_budget > 0 and (dead_cutoff <= 0.0 or has_dspark_verifying):
            idle = 0
        self._steps_without_drafts = idle
        logger.debug(
            "DSpark adaptive verification selected %d/%d draft rows for %d "
            "requests at row cost %.3g",
            draft_budget,
            int(scheduled_drafts.sum()),
            num_reqs,
            self.row_cost,
        )
        self._batch_budget = (
            num_drafts_per_req,
            num_non_draft_tokens_per_req,
            draft_budget,
        )
        if num_reqs > 0:
            self._batch_max_query_len = int(
                np.max(
                    num_non_draft_tokens
                    + np.minimum(eligible_drafts, draft_budget)
                )
            )
        else:
            self._batch_max_query_len = None
        total_out_tokens = sum(num_non_draft_tokens_per_req.values()) + draft_budget
        online = getattr(self, "_online_cost", None)
        if online is not None:
            pending = getattr(self, "_pending_c1_obs", None)
            if (
                pending is not None
                and online._last_pure_decode
                and online._last_reqs == 1
            ):
                prev_non_draft, prev_budget, prev_slot, prev_param, prev_is_util = pending
                c_prev = self._stale_confidences[self._stale_idx].np[
                    prev_slot, :prev_budget
                ].astype(np.float64, copy=False)
                surv_prev = np.cumprod(c_prev)
                if prev_is_util:
                    k_vec = np.concatenate(([1.0], 1.0 + np.cumsum(surv_prev)))
                    c_vec = 1.0 + prev_param * (
                        1.0 + np.arange(len(c_prev) + 1, dtype=np.float64)
                    )
                    live_prev = int(np.argmax(k_vec / c_vec))
                else:
                    live_prev = int(np.count_nonzero(surv_prev >= prev_param))
                online._last_rows = prev_non_draft + live_prev

            pure_decode = (
                num_reqs > 0
                and max_non_draft <= self.num_bonus_tokens
                and int(num_sampling_requests) == num_reqs
            )
            obs_rows = total_out_tokens
            step_rc_now = getattr(self, "_step_dead_rows_rc", None)
            step_tau_now = getattr(self, "_step_dead_rows_tau", None)
            if (
                pure_decode
                and num_reqs == 1
                and draft_budget > 0
                and int(eligible_drafts.max(initial=0)) <= num_draft_steps
                and ((step_rc_now or 0.0) > 0.0 or (step_tau_now or 0.0) > 0.0)
            ):
                if (step_rc_now or 0.0) > 0.0:
                    self._pending_c1_obs = (
                        non_draft_total,
                        draft_budget,
                        int(slots[0]),
                        float(step_rc_now),
                        True,
                    )
                else:
                    self._pending_c1_obs = (
                        non_draft_total,
                        draft_budget,
                        int(slots[0]),
                        float(step_tau_now),
                        False,
                    )
            else:
                self._pending_c1_obs = None
            online.observe(
                now_s=time.perf_counter(),
                num_reqs=num_reqs,
                rows=obs_rows,
                pure_decode=pure_decode,
            )
        return total_out_tokens

    def compact_batch(
        self,
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        cu_num_logits_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact the CPU batch to the chosen draft budget.

        Returns the compacted per-request token counts and the CPU cu_num_logits_np.
        If the draft budget is 0, we can know cu_num_logits_np exactly, otherwise
        its unchanged/an-upper-bound.
        """
        batch_budget = self._batch_budget
        assert batch_budget is not None
        _, _, draft_budget = batch_budget
        num_drafts = int(num_draft_tokens_per_req.sum())
        if draft_budget == num_drafts:
            return num_scheduled_tokens, cu_num_logits_np

        num_non_draft_tokens = num_scheduled_tokens - num_draft_tokens_per_req
        if draft_budget == 0:
            # The draft budget is 0, so we can know cu_num_logits_np exactly. This helps
            # when we would exceed the sampler logit chunk size.
            num_reqs = num_scheduled_tokens.shape[0]
            cu_num_logits_np = (
                np.arange(num_reqs + 1, dtype=cu_num_logits_np.dtype)
                * self.num_bonus_tokens
            )
            return num_non_draft_tokens, cu_num_logits_np

        is_verification_request = num_draft_tokens_per_req > 0
        num_verification_reqs = int(is_verification_request.sum())
        # sort_batch_req_ids keeps verification requests at the front.
        assert np.all(is_verification_request[:num_verification_reqs])
        # for the CPU side buffer we distribute draft tokens evenly
        draft_lens_cpu = np.zeros_like(num_non_draft_tokens)
        draft_lens_cpu[:num_verification_reqs] = draft_budget // num_verification_reqs
        draft_lens_cpu[: draft_budget % num_verification_reqs] += 1
        return num_non_draft_tokens + draft_lens_cpu, cu_num_logits_np

    def dead_row_args(
        self,
        is_padding: torch.Tensor,
        num_reqs: int,
        *,
        padded_rows: int = 0,
    ) -> DeadRows | None:
        """Arguments for the fused dead-row marking, or None when disabled.

        The confidences are the current drafts', broadcast from rank 0, so
        every rank marks the same rows.
        """
        step_rc = getattr(self, "_step_dead_rows_rc", None)
        self._step_dead_rows_rc = None
        step_tau = getattr(self, "_step_dead_rows_tau", None)
        self._step_dead_rows_tau = None
        self._verified_clamped = False
        if not getattr(self, "_has_admitted_drafts", True):
            return None
        cap_arg = (
            self._batch_draft_capacity[:num_reqs] if padded_rows > 0 else None
        )
        if (
            step_rc is not None
            and step_rc > 0.0
            and float(getattr(self, "dead_rows_tau", 0.0)) > 0.0
        ):
            self._verified_clamped = cap_arg is not None
            return DeadRows(
                self._confidence_probs,
                is_padding,
                self._dead_row_cut[:num_reqs],
                float(step_rc),
                int(padded_rows),
                cap_arg,
            )
        tau = (
            self.effective_dead_rows_tau(num_reqs=num_reqs)
            if step_tau is None
            else float(step_tau)
        )
        if tau <= 0:
            return None
        self._verified_clamped = cap_arg is not None
        return DeadRows(
            self._confidence_probs,
            is_padding,
            self._dead_row_cut[:num_reqs],
            float(np.log(tau)),
            int(padded_rows),
            cap_arg,
        )

    def get_verified_draft_counts(
        self, num_reqs: int, dead_row_cut: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the device-selected live draft count for each request."""
        capacities = self._batch_draft_capacity[:num_reqs]
        clamped = getattr(self, "_verified_clamped", False)
        self._verified_clamped = False
        if dead_row_cut is not None and not clamped:
            torch.minimum(capacities, dead_row_cut[:num_reqs], out=capacities)
        return capacities

    def reallocate_drafts(
        self, req_ids: list[str], idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """The step's logits offsets, query starts and draft budget, and its
        expanded state indices and positions (``expand_idx_mapping``'s), all
        from the admitted drafts."""
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        num_drafts_per_req, num_non_draft_tokens_per_req, draft_budget = batch_budget
        num_reqs = idx_mapping.shape[0]
        scheduled_drafts = np.fromiter(
            (num_drafts_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_non_draft_tokens = np.fromiter(
            (num_non_draft_tokens_per_req[req_id] for req_id in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        num_tokens = int(num_non_draft_tokens.sum()) + draft_budget

        # Rank draft slots by survival probability and admit the best prefix.
        # capacities enters holding each request's valid draft count (the kernel
        # uses it to bound eligible slots) and leaves holding the admitted count.
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        step_steps = (
            num_draft_steps
            if int(scheduled_drafts.max(initial=0)) <= num_draft_steps
            else self.num_speculative_steps
        )
        self.step_steps = step_steps
        self._has_admitted_drafts = draft_budget > 0
        self._verified_clamped = False
        if draft_budget and num_reqs == 1:
            scheduled_drafts[0] = draft_budget
        ring_size = getattr(self, "_realloc_ring_size", 0)
        if ring_size > 0 and num_reqs <= self._realloc_host_np.shape[1] // 2:
            slot = (getattr(self, "_realloc_ring_idx", 0) + 1) % ring_size
            self._realloc_ring_idx = slot
            host_np = self._realloc_host_np[slot]
            host_np[:num_reqs] = scheduled_drafts
            host_np[num_reqs : 2 * num_reqs] = num_non_draft_tokens
            gpu_slot = self._realloc_gpu_ring[slot]
            if draft_budget:
                gpu_slot[: 2 * num_reqs].copy_(
                    self._realloc_host_ring[slot, : 2 * num_reqs],
                    non_blocking=True,
                )
            else:
                gpu_slot[num_reqs : 2 * num_reqs].copy_(
                    self._realloc_host_ring[slot, num_reqs : 2 * num_reqs],
                    non_blocking=True,
                )
            max_reqs = self._realloc_host_np.shape[1] // 2
            self._batch_draft_capacity = gpu_slot[:max_reqs]
            capacities = gpu_slot[:num_reqs]
            num_non_draft_tokens_gpu = gpu_slot[num_reqs : 2 * num_reqs]
            if draft_budget and draft_budget < int(scheduled_drafts.sum()):
                tilelang_inputs.assign_draft_budget(
                    self._confidence_probs[:, :step_steps],
                    idx_mapping,
                    capacities,
                    draft_budget,
                    step_steps,
                )
        else:
            capacities = self._batch_draft_capacity[:num_reqs]
            if draft_budget:
                async_tensor_h2d(scheduled_drafts, out=capacities)
                if draft_budget < int(scheduled_drafts.sum()):
                    tilelang_inputs.assign_draft_budget(
                        self._confidence_probs[:, :step_steps],
                        idx_mapping,
                        capacities,
                        draft_budget,
                        step_steps,
                    )
            num_non_draft_tokens_gpu = self._num_non_draft_tokens[:num_reqs]
            async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)
        # Both prefix sums, query_start_loc's tail and the expanded logits rows in
        # one kernel, which zeroes capacities on a step without drafts.
        expanded_idx_mapping, expanded_local_pos = tilelang_inputs.adaptive_offsets(
            capacities,
            num_non_draft_tokens_gpu,
            self._cu_num_logits,
            self.query_start_loc,
            idx_mapping,
            num_reqs * self.num_bonus_tokens + draft_budget,
            step_steps + self.num_bonus_tokens,
            self.num_bonus_tokens,
            num_tokens,
            drafted=draft_budget > 0,
        )
        admitted_drafts: AdmittedDraftCounts | None = None
        if self._copy_admitted_drafts_to_host and (
            0 < draft_budget < int(scheduled_drafts.sum())
        ):
            admitted_cpu = self._admitted_drafts_cpu[:num_reqs]
            if capacities.is_cuda:
                current_stream = torch.cuda.current_stream(self.req_states.device)
                self._copy_stream.wait_stream(current_stream)
                with stream(self._copy_stream, current_stream):
                    admitted_cpu.copy_(capacities, non_blocking=True)
                    self._admitted_drafts_event.record()
            else:
                admitted_cpu.copy_(capacities)
            admitted_drafts = AdmittedDraftCounts(
                admitted_cpu, self._admitted_drafts_event
            )
        self.step_admitted_draft_tokens = admitted_drafts
        return (
            self._cu_num_logits[: num_reqs + 1],
            self.query_start_loc,
            draft_budget,
            expanded_idx_mapping,
            expanded_local_pos,
        )


def maybe_create_adaptive_verification_manager(
    *,
    enable_adaptive_verification: bool,
    attn_groups: list[list["AttentionGroup"]],
    attn_cg_support: "AttentionCGSupportInfo | None" = None,
    req_states: "RequestState",
    query_start_loc: torch.Tensor,
    num_bonus_tokens: int,
    max_total_logits: int,
    vllm_config: "VllmConfig",
    adaptive_verification_row_cost: float = 0.02,
    adaptive_verification_single_req_row_cost_scale: float = SINGLE_REQ_CALIBRATED_ROW_COST_SCALE,
    adaptive_verification_high_row_cost_scale: float = CALIBRATED_HIGH_ROW_COST_SCALE,
    adaptive_verification_wide_row_cost_knee: int = WIDE_ROW_COST_KNEE,
    adaptive_verification_wide_row_cost_scale: float = CALIBRATED_WIDE_ROW_COST_SCALE,
    adaptive_verification_c1_concave: bool | None = None,
    target_layer_names: set[str] | None = None,
    additional_attn_cg_support: tuple[AttentionCGSupport, str | None] | None = None,
    planned_confidences: bool = False,
    tp_invariant_confidence: bool = False,
    calibrated_confidence: bool | Callable[[], bool] = False,
    copy_admitted_drafts_to_host: bool = False,
) -> AdaptiveVerificationManager | None:
    if not enable_adaptive_verification:
        return None

    # The selector rejects unsupported backends, but models that
    # hard-wire theirs (e.g. DeepSeek-V4) never go through it.
    backend = get_query_lens_mismatch_unsupported_backend(
        attn_groups,
        checked_layer_names=target_layer_names,
    )
    if backend is not None:
        raise ValueError(
            "Adaptive verification trims verification requests on device, which"
            f" the {backend} attention backend does not support. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    target_attn_cg_support = attn_cg_support
    if target_attn_cg_support is None or target_layer_names is not None:
        target_attn_cg_support = get_attn_cg_support(
            attn_groups,
            vllm_config,
            checked_layer_names=target_layer_names,
        )
        if additional_attn_cg_support is not None:
            target_attn_cg_support = target_attn_cg_support.narrow(
                *additional_attn_cg_support
            )
    varlen_unsupported = []
    groups_to_check = (
        attn_groups
        if target_attn_cg_support.min_cg_support != AttentionCGSupport.ALWAYS
        else []
    )
    for groups in groups_to_check:
        for group in groups:
            if target_layer_names is not None and target_layer_names.isdisjoint(
                group.layer_names
            ):
                continue
            builder = group.get_metadata_builder(0)
            support = builder.get_cudagraph_support(vllm_config, group.kv_cache_spec)
            if support != AttentionCGSupport.ALWAYS and not (
                support == AttentionCGSupport.UNIFORM_BATCH
                and getattr(builder, "supports_varlen_decode_cudagraph", False)
            ):
                varlen_unsupported.append(group.backend.__name__)
    if (
        additional_attn_cg_support is not None
        and additional_attn_cg_support[0] != AttentionCGSupport.ALWAYS
    ):
        varlen_unsupported.append(str(additional_attn_cg_support[1]))
    if varlen_unsupported:
        raise ValueError(
            "Adaptive verification requires variable-length decode CUDA graphs; "
            f"unsupported target backends: {', '.join(varlen_unsupported)}. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if adaptive_verification_c1_concave is None:
        c1_concave = bool(
            getattr(spec_cfg, "adaptive_verification_c1_concave", False)
        ) or (
            getattr(getattr(spec_cfg, "copy_drafts", None), "max_drafts", 0)
            > HIGH_ROW_COST_KNEE
        )
    else:
        c1_concave = bool(adaptive_verification_c1_concave)

    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1)
    pp_size = int(getattr(parallel_cfg, "pipeline_parallel_size", 1) or 1)
    expert_slots = get_expert_offload_config(vllm_config).slots
    online_row_cost = expert_slots > 0 and tp_size == 1 and pp_size == 1
    utility_dead_rows = expert_slots != 0
    tau = configure_from_vllm_config(vllm_config)
    from spark_ds41.lite import get_lite_config

    tcfg = get_lite_config(vllm_config)
    lite_tau = tcfg.speculative.dead_rows_tau if tcfg.enabled else None

    return AdaptiveVerificationManager(
        req_states,
        query_start_loc,
        num_bonus_tokens,
        max_total_logits=max_total_logits,
        row_cost=adaptive_verification_row_cost,
        planned_confidences=planned_confidences,
        num_draft_steps=getattr(
            spec_cfg,
            "num_speculative_tokens",
            None,
        )
        or None,
        tp_invariant_confidence=tp_invariant_confidence,
        calibrated_confidence=calibrated_confidence,
        single_req_calibrated_row_cost_scale=(
            adaptive_verification_single_req_row_cost_scale
        ),
        calibrated_high_row_cost_scale=(
            adaptive_verification_high_row_cost_scale
        ),
        wide_row_cost_knee=adaptive_verification_wide_row_cost_knee,
        calibrated_wide_row_cost_scale=(
            adaptive_verification_wide_row_cost_scale
        ),
        c1_concave=c1_concave,
        c1_dinkelbach=get_additional_config(vllm_config).get("c1_dinkelbach", False),
        online_row_cost=online_row_cost,
        utility_dead_rows=utility_dead_rows,
        max_cudagraph_tokens=int(
            getattr(
                getattr(vllm_config, "compilation_config", None),
                "max_cudagraph_capture_size",
                None,
            )
            or 0
        ),
        copy_admitted_drafts_to_host=copy_admitted_drafts_to_host,
        pp_size=pp_size,
        dead_rows_tau=tau,
        lite_dead_rows_tau=lite_tau,
    )
