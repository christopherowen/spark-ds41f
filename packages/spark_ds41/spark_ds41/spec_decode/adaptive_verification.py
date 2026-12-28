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
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdmittedDraftCounts
from spark_ds41.cluster_features import (
    get_additional_config,
    get_expert_offload_config,
)
from spark_ds41.sampling.tilelang_inputs import STOP_COLUMNS, DeadRows
from spark_ds41.scheduler.draft_depth import short_block
from spark_ds41.spec_decode.request_calibration import RequestCalibration

logger = init_logger(__name__)


if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.attn_utils import AttentionCGSupportInfo
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup


# Consecutive steps that may schedule drafts yet verify none before one step
# verifies a draft per request anyway (see ``get_num_tokens``).
EXPLORE_AFTER_IDLE_STEPS = 32

# Row prices, as fractions of a step's fixed cost (``_step_cost``). A step's first 16
# rows fill one Tensor Core tile; rows past it share the expert and dense weights
# already read, so they cost less, and past WIDE_ROW_COST_KNEE less again.
HIGH_ROW_COST_KNEE = 16
HIGH_ROW_COST_SCALE = 0.55
CALIBRATED_HIGH_ROW_COST_SCALE = 0.65
WIDE_ROW_COST_KNEE = 32
CALIBRATED_WIDE_ROW_COST_SCALE = 0.50
# The share of a row's cost that comes in whole waves of one row per request.
CALIBRATED_TILE_COST_SHARE = 0.30
# At one stream a live draft row routes to experts no other request reads (about 5.5
# more of them, 2.5-4.1 ms), so its price is a multiple of the shared one. The extra
# fades with the requests that share experts and is gone at SMALL_BATCH_COALESCE_REQS.
SINGLE_REQ_CALIBRATED_ROW_COST_SCALE = 2.5
SMALL_BATCH_L2_ROW_COST_BONUS = 0.76
SMALL_BATCH_COALESCE_REQS = 8
# Without ``c1_concave``, what a one-stream row costs past the first tile.
SINGLE_REQ_TILE_SPILL_SCALE = 2.0
# One-stream steps weigh a draft against the average of about this many steps' tokens
# per unit of cost (its reciprocal); several streams average within the step.
ONE_STREAM_RATE_ALPHA = 0.05
# The part of a row's price that a dead row saves: its routed experts. It still takes its
# place in the dense layers, the attention and the all-reduces. Estimates run from 0.75 to
# a little over 1 (experiments/2026-12-23-draft-controls-r2); this one loses least to that.
DEAD_ROW_SAVING = 0.9
# With several streams the cutoff stops at the highest value that has been measured.
BATCH_CUTOFF_CAP = 0.25
# The budget reads the previous step's confidences. A first draft's says little about
# the next one's, so it is drawn this far towards the average first draft.
CALIBRATED_STALE_FIRST_DRAFT_SHRINK = 0.25
CALIBRATED_STALE_FIRST_DRAFT_PRIOR = 0.60
# A new request's confidences until its first real ones arrive.
_CALIBRATED_INIT_PROBS: tuple[float, ...] = (0.68, 0.55, 0.50, 0.48, 0.46)
_ONLINE_COST_DECAY = 0.97
_ONLINE_COST_MIN_RC = 0.02
_ONLINE_COST_MAX_RC = 0.50
# What a step costs on one Spark until its own times say more: a row, a read, and the
# reads a row adds (experiments/2026-12-28-better-draft-choice).
_ONLINE_COST_ROW_S = 0.0075
_ONLINE_COST_READ_S = 0.0010
_ONLINE_COST_READS_PER_ROW = 15
# A wrong draft stands where a like token comes next, so its reads are lost less often than
# reads are in general: 0.74 to 0.85 times as often at one to eight requests (same record).
_ONLINE_COST_WRONG_DRAFT_LOSS = 0.77


def stop_token_row(sampling_params: Any) -> list[int]:
    """The tokens that end this request's answer wherever they come out, STOP_COLUMNS
    of them, -1 for none: what the scheduler's ``check_stop`` ends it on. There the end
    token is None under ``ignore_eos``. A request with ``min_tokens`` has none here, as
    how far it has come is not known on the device. Stop strings are matched on the
    text, after the step, so they cut nothing either."""
    ids: list[int] = []
    if sampling_params is not None and not sampling_params.min_tokens:
        if sampling_params.eos_token_id is not None:
            ids.append(int(sampling_params.eos_token_id))
        ids += sorted(int(i) for i in sampling_params.stop_token_ids_set if i not in ids)
    ids = ids[:STOP_COLUMNS]
    return ids + [-1] * (STOP_COLUMNS - len(ids))


class OnlineStepCostModel:
    """What a verified draft costs a single rank that reads its experts from a drive, as a
    fraction of a step's fixed cost, learned from the steps themselves.

    A least-squares fit of ``step_s = a + b * rows + c * reads``, forgotten exponentially,
    for each number of requests. A draft costs its row, ``b``, and the reads its row adds.
    But a read is only lost if the expert leaves memory before another row uses it: a draft
    that is right needs its experts in the next step anyway, and many experts of a wrong one
    are needed soon after. So the price is ``(b + lost * c * reads per row) / a``, where
    ``lost`` comes from the share of reads that the pool saw lost. In a step that a first
    token waits for every read counts, needed later or not.

    Two pseudo-steps to either side of the mean, at typical costs, hold the fit until rows
    and reads have varied enough.
    """

    def __init__(
        self,
        prior_row_cost: float,
        *,
        decay: float = _ONLINE_COST_DECAY,
        min_row_cost: float = _ONLINE_COST_MIN_RC,
        max_row_cost: float = _ONLINE_COST_MAX_RC,
    ) -> None:
        self.prior_row_cost = max(min_row_cost, min(max_row_cost, float(prior_row_cost)))
        self.decay = float(decay)
        self.min_row_cost = float(min_row_cost)
        self.max_row_cost = float(max_row_cost)
        # By number of requests: the decayed sum of outer products of (1, rows, reads, seconds).
        self._stats: dict[int, np.ndarray] = {}
        self._lost = 1.0
        self._reads = 0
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
        reads: int,
        lost: float,
    ) -> None:
        """A step of ``rows`` begins. ``reads`` counts the experts read since the start, and
        ``lost`` is the share of decode rows' reads that nothing used again."""
        if (
            self._last_t is not None
            and self._last_pure_decode
            and self._last_reqs > 0
            and self._last_rows > 0
        ):
            dt = float(now_s - self._last_t)
            if 0.005 <= dt <= 1.5:
                step = np.array([1.0, self._last_rows, reads - self._reads, dt])
                stats = self._stats.get(self._last_reqs, 0.0)
                self._stats[self._last_reqs] = self.decay * stats + np.outer(step, step)
        self._lost = _ONLINE_COST_WRONG_DRAFT_LOSS * float(lost)
        self._reads = int(reads)
        self._last_t = float(now_s)
        self._last_reqs = int(num_reqs)
        self._last_rows = int(rows)
        self._last_pure_decode = bool(pure_decode)

    def row_cost(self, num_reqs: int, *, every_read: bool = False) -> float:
        n = max(1, int(num_reqs))
        stats = self._stats.get(n)
        if stats is None:
            return self.prior_row_cost
        steps = stats[0, 0]
        mean = stats[0, 1:] / steps
        spread = stats[1:, 1:] - steps * np.outer(mean, mean)
        held = 2.0 * np.array([n, n * _ONLINE_COST_READS_PER_ROW], dtype=np.float64) ** 2
        typical = np.array([_ONLINE_COST_ROW_S, _ONLINE_COST_READ_S])
        row_s, read_s = np.maximum(
            np.linalg.solve(
                spread[:2, :2] + np.diag(held), spread[:2, 2] + held * typical
            ),
            0.0,
        )
        rows, reads, step_s = mean
        fixed_s = step_s - row_s * rows - read_s * reads
        if fixed_s <= 0.005:
            return self.prior_row_cost
        lost = 1.0 if every_read else self._lost
        price = (row_s + lost * read_s * reads / rows) / fixed_s
        return max(self.min_row_cost, min(self.max_row_cost, float(price)))


def _sloped(
    rows: np.ndarray, slope: float, *bends: tuple[int, float]
) -> np.ndarray:
    """The cost of ``rows`` at ``slope`` each, and past each bend at its slope."""
    cost = slope * rows
    for start, bent_slope in bends:
        cost = cost + (bent_slope - slope) * np.maximum(rows - start, 0)
        slope = bent_slope
    return cost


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
    # Row prices and options a shape's profile may set.
    high_row_cost_scale = HIGH_ROW_COST_SCALE
    single_req_calibrated_row_cost_scale = SINGLE_REQ_CALIBRATED_ROW_COST_SCALE
    calibrated_high_row_cost_scale = CALIBRATED_HIGH_ROW_COST_SCALE
    wide_row_cost_knee = WIDE_ROW_COST_KNEE
    calibrated_wide_row_cost_scale = CALIBRATED_WIDE_ROW_COST_SCALE
    c1_concave = False
    lite_dead_rows_tau: float | None = None
    _online_cost: OnlineStepCostModel | None = None
    _calibration: RequestCalibration | None = None
    # Each slot's stop tokens (``stop_token_row``).
    _stops: StagedWriteTensor | None = None
    # Tokens per unit of step cost, averaged over one-stream steps since a request joined.
    _one_stream_rate: float | None = None
    # Whether an answer's first token waits for this step, which checks it before it is sent.
    _first_token_waits: bool = False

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
        online_row_cost: bool = False,
        max_cudagraph_tokens: int = 0,
        copy_admitted_drafts_to_host: bool = False,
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
        if online_row_cost and row_cost > 0.0:
            self._online_cost = OnlineStepCostModel(row_cost)
        self._pending_live_rows: tuple[int, int, np.ndarray, np.ndarray, float] | None = None
        self.max_cudagraph_tokens = int(max_cudagraph_tokens)
        self.lite_dead_rows_tau = (
            None if lite_dead_rows_tau is None else float(lite_dead_rows_tau)
        )
        self._lite_req_ids: set[str] | None = None
        self._has_admitted_drafts = False
        self._step_cutoff: float | None = None
        self._batch_max_query_len: int | None = None
        self._dead_row_cut = torch.empty(
            req_states.max_num_reqs, dtype=torch.int32, device=device
        )
        self._stops = StagedWriteTensor(
            (req_states.max_num_reqs, STOP_COLUMNS), dtype=torch.int32, device=device
        )
        self._stops.gpu.fill_(-1)
        self.query_start_loc = query_start_loc
        self._batch_budget: tuple[dict[str, int], dict[str, int], int] | None = None
        max_num_reqs = req_states.max_num_reqs
        self._calibration = RequestCalibration(max_num_reqs)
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
        # Ranks warm up differently and must cut alike.
        self._one_stream_rate = None
        if self._calibration is not None:
            self._calibration.reset(req_idx)

    def set_stop_tokens(self, req_idx: int, sampling_params: Any) -> None:
        if self._stops is not None:
            self._stops.stage_write(req_idx, 0, stop_token_row(sampling_params))

    def apply_staged_writes(self) -> None:
        """Set the new requests' confidences to 1 in one launch, and their stop tokens."""
        if self._stops is not None:
            self._stops.apply_write()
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
        trained_steps = short_block(num_draft_steps)
        probs = torch.ones_like(self._confidence_probs)
        max_reqs = probs.shape[0]
        for steps in dict.fromkeys(
            (trained_steps, num_draft_steps, self.num_speculative_steps)
        ):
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

    def correct_confidences(self, probs: torch.Tensor, slots: np.ndarray) -> None:
        """Shift the drafter's new confidences, one row a request, by what each
        request's drafts have shown (``RequestCalibration``), in place. Everything that
        reads confidences comes after: copied drafts, the budget and the cutoff."""
        calibration = self._calibration
        if calibration is None or not calibration.shift[slots].any():
            return
        ends = np.ones((2, len(slots), 1), dtype=np.float32)
        ends[0, :, 0] = np.exp(-calibration.shift[slots])
        inverse, one = async_tensor_h2d(ends, dtype=torch.float32, device=probs.device)
        # p / (p + (1 - p) / odds), which scales p / (1 - p) by the odds. A draft that was
        # not made stays at 0, a certain one at 1.
        probs.div_(torch.lerp(inverse, one, probs))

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

    def _is_calibrated(self) -> bool:
        calibrated = getattr(self, "calibrated_confidence", False)
        if callable(calibrated):
            return bool(calibrated())
        return bool(calibrated)

    def _calibrated_row_cost(self, *, num_reqs: int = 1) -> float:
        """The price of one of the step's first rows with ``num_reqs`` requests."""
        if not (self.row_cost > 0.0 and self._is_calibrated()):
            return self.row_cost
        if self._online_cost is not None:
            return self._online_cost.row_cost(
                max(1, int(num_reqs)), every_read=self._first_token_waits
            )
        if num_reqs <= 1:
            return self.row_cost * self.single_req_calibrated_row_cost_scale
        if num_reqs < SMALL_BATCH_COALESCE_REQS:
            return self.row_cost * (1.0 + SMALL_BATCH_L2_ROW_COST_BONUS / num_reqs)
        return self.row_cost

    def _step_cost(
        self,
        rows: np.ndarray,
        *,
        num_sampling_requests: int = 1,
        whole_waves: bool = True,
    ) -> np.ndarray:
        """The cost of a step of ``rows`` verification rows, its fixed cost being 1.

        A rule of the recipe's prices and the batch, so every TP rank computes the
        same. ``whole_waves`` rounds part of it up to one row per request.
        """
        rows = np.asarray(rows, dtype=np.float64)
        knee = HIGH_ROW_COST_KNEE
        one_stream = num_sampling_requests <= 1
        if not (self._is_calibrated() and self.row_cost > 0.0):
            scale = SINGLE_REQ_TILE_SPILL_SCALE if one_stream else self.high_row_cost_scale
            return 1.0 + self.row_cost * _sloped(rows, 1.0, (knee, scale))

        price = self._calibrated_row_cost(num_reqs=num_sampling_requests)
        if self._online_cost is not None:
            # Reads from the drive set the price, and a row reads experts of its own
            # wherever it lies in the step.
            return 1.0 + price * rows
        shared_bends = [(knee, self.calibrated_high_row_cost_scale)]
        if self.wide_row_cost_knee > knee:
            shared_bends.append(
                (self.wide_row_cost_knee, self.calibrated_wide_row_cost_scale)
            )
        if one_stream:
            base_block = self.num_bonus_tokens + getattr(
                self, "num_draft_steps", self.num_speculative_steps
            )
            spill = price * SINGLE_REQ_TILE_SPILL_SCALE
            if knee <= base_block:
                return 1.0 + _sloped(rows, price, (base_block, spill))
            # Only a copy's rows go past the drafter's own block.
            tail = (
                [(start, self.row_cost * scale) for start, scale in shared_bends]
                if self.c1_concave
                else [(knee, spill)]
            )
            return 1.0 + _sloped(rows, price, (base_block, self.row_cost), *tail)
        cost = _sloped(rows, 1.0, *shared_bends)
        if whole_waves:
            waves = _wave_padded_rows(rows, int(num_sampling_requests))
            cost += CALIBRATED_TILE_COST_SHARE * (
                _sloped(waves, 1.0, *shared_bends) - cost
            )
        return 1.0 + price * cost

    def _break_even_cutoff(
        self, tokens_per_cost: float, rows: int, *, num_requests: int, one_stream: bool
    ) -> float:
        """The survival at which the step's last live row just pays for itself.

        A row is worth its draft's survival in tokens and costs its price, and time
        spent on it could instead go to more steps, which return ``tokens_per_cost``.
        So it pays while ``survival >= tokens_per_cost * price``. A dead row keeps its
        place in the graph, so the price leaves out the rounding to whole waves and what
        the other layers cost. A price fitted while serving is a live row's already.

        One stream averages the rate over recent steps: cutting each step by its own
        ratio keeps too much of a weak step and too little of a strong one.
        """
        if one_stream:
            rate = self._one_stream_rate
            if rate is None:
                rate = tokens_per_cost
            rate += ONE_STREAM_RATE_ALPHA * (tokens_per_cost - rate)
            self._one_stream_rate = tokens_per_cost = rate
        fewer, last = self._step_cost(
            np.array([rows - 1, rows]),
            num_sampling_requests=num_requests,
            whole_waves=False,
        )
        cutoff = tokens_per_cost * float(last - fewer)
        if self._online_cost is None:
            cutoff *= DEAD_ROW_SAVING
        if one_stream or self._online_cost is not None:
            return cutoff
        return min(cutoff, BATCH_CUTOFF_CAP)

    def _live_rows(
        self,
        non_draft_rows: int,
        draft_budget: int,
        slots: np.ndarray,
        drafts: np.ndarray,
        cutoff: float,
    ) -> int:
        """The rows of the last step that were not dead: those are what it paid for.

        The device verified the best ``draft_budget`` drafts by that step's confidences,
        which are the snapshot now, and marked those below ``cutoff`` dead."""
        width = int(drafts.max(initial=0))
        confidences = self._stale_confidences[self._stale_idx].np[slots, :width]
        survival = np.cumprod(confidences.astype(np.float64), axis=1)
        survival = survival[np.arange(survival.shape[1])[None, :] < drafts[:, None]]
        live = int(np.count_nonzero(survival >= cutoff))
        return non_draft_rows + min(live, draft_budget)

    def get_num_tokens(
        self,
        num_tokens_per_req: dict[str, int] | np.ndarray,
        draft_tokens: dict[str, list[int]] | np.ndarray,
        slots: np.ndarray | None = None,
    ) -> int:
        """Token count once the draft budget is trimmed to fit.

        The budget maximises expected tokens per unit of step cost: the step's
        sampling requests plus the survival probabilities of the admitted draft
        slots (best first), over ``_step_cost`` of the step's non-draft rows and
        admitted draft rows; within the one-chunk logits limit. Stashes it in
        ``_batch_budget`` for the compaction and reallocation that follow in the
        same step, and in ``_step_cutoff`` the survival below which the device
        then marks a draft's row dead (``dead_row_args``).
        """
        if isinstance(num_tokens_per_req, dict):
            assert isinstance(draft_tokens, dict)
            req_ids: list[str] | None = list(num_tokens_per_req)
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
            slots_arr = np.fromiter(
                (self.req_states.req_id_to_index[req_id] for req_id in req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
        else:
            req_ids = None
            scheduled_tokens = np.asarray(num_tokens_per_req, dtype=np.int32)
            scheduled_drafts = np.asarray(draft_tokens, dtype=np.int32)
            assert slots is not None
            slots_arr = np.asarray(slots, dtype=np.int32)
            num_reqs = int(scheduled_tokens.shape[0])
            num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        slots = slots_arr
        # The scheduler's drafts, not a rank's own view of the latest proposal:
        # the budget reads only what every rank holds alike (these and the
        # confidence snapshot), so every rank lays out the same step (#852).
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        trained_steps = short_block(num_draft_steps)
        max_scheduled_drafts = int(scheduled_drafts.max(initial=0))
        if max_scheduled_drafts <= trained_steps:
            step_steps = trained_steps
        elif max_scheduled_drafts <= num_draft_steps:
            step_steps = num_draft_steps
        else:
            step_steps = self.num_speculative_steps
        max_draft_budget = min(
            int(scheduled_drafts.sum()),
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
        num_sampling_requests = np.count_nonzero(
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
            >= self.req_states.prefill_len.np[slots]
        )
        verifying_mask = scheduled_drafts > 0
        self._first_token_waits = bool(
            np.any(
                verifying_mask
                & (
                    self.req_states.num_computed_tokens_np[slots]
                    == self.req_states.prefill_len.np[slots]
                )
            )
        )
        num_verification_reqs = int(np.count_nonzero(verifying_mask))
        lite_ids = getattr(self, "_lite_req_ids", None)
        lite_tau = float(self.lite_dead_rows_tau or 0.0)
        if lite_ids and lite_tau > 0.0:
            if req_ids is not None:
                req_is_lite: np.ndarray | None = np.array(
                    [rid in lite_ids for rid in req_ids], dtype=bool
                )
            else:
                req_id_to_idx = self.req_states.req_id_to_index
                lite_slots = {
                    req_id_to_idx[rid] for rid in lite_ids if rid in req_id_to_idx
                }
                req_is_lite = np.array(
                    [int(s) in lite_slots for s in slots], dtype=bool
                )
        else:
            req_is_lite = None
        idle = getattr(self, "_steps_without_drafts", 0)
        dspark_verifying = verifying_mask & (scheduled_drafts <= num_draft_steps)
        self._ensure_stale_synced()
        stale_confidences = self._stale_confidences[self._stale_idx].np[
            slots, :step_steps
        ]
        calibrated = self._is_calibrated() and self.row_cost > 0.0
        calibration = self._calibration if calibrated else None
        if calibration is not None:
            computed_tokens = self.req_states.num_computed_tokens_np[slots]
            calibration.observe(
                slots,
                computed_tokens,
                scheduled_tokens,
                dspark_verifying
                & (num_non_draft_tokens == self.num_bonus_tokens)
                & (computed_tokens >= self.req_states.prefill_len.np[slots]),
                stale_confidences[:, :num_draft_steps],
            )
        # One stream's drafts fit the tile its step fills anyway. Admit them all and
        # leave the cut to the device, which has this step's confidences: cutting here
        # as well, on the previous step's, would count a weak position twice.
        one_stream = (
            calibrated
            and num_reqs == 1
            and int(scheduled_drafts.max(initial=0)) <= num_draft_steps
            and int(num_sampling_requests) > 0
        )
        stale_f64 = stale_confidences.astype(np.float64, copy=True)
        if calibrated and not one_stream and stale_f64.shape[1] > 0 and idle < 2:
            dspark_mask = scheduled_drafts <= num_draft_steps
            stale_f64[dspark_mask, 0] += CALIBRATED_STALE_FIRST_DRAFT_SHRINK * (
                CALIBRATED_STALE_FIRST_DRAFT_PRIOR - stale_f64[dspark_mask, 0]
            )
        survival_probability = np.cumprod(stale_f64, axis=1)
        valid = np.arange(step_steps)[None, :] < scheduled_drafts[:, None]
        if req_is_lite is not None:
            valid &= ~req_is_lite[:, None] | (survival_probability >= lite_tau)
        scores = np.sort(survival_probability[valid])[::-1]
        scores = scores[:max_draft_budget]
        if 0 < num_verification_reqs < num_reqs:
            # Isolate decode-draft utility from sunk concurrent prefill rows.
            cost_reqs = num_verification_reqs
            base_tokens = num_verification_reqs * self.num_bonus_tokens
            base_rows = int(num_non_draft_tokens[verifying_mask].sum())
        else:
            cost_reqs = base_tokens = int(num_sampling_requests)
            base_rows = int(num_non_draft_tokens.sum())
        expected_tokens = base_tokens + np.concatenate(([0.0], np.cumsum(scores)))
        rows = base_rows + np.arange(len(scores) + 1)
        utilities = expected_tokens / self._step_cost(
            rows, num_sampling_requests=cost_reqs
        )
        best = int(np.argmax(utilities))
        draft_budget = max_draft_budget if one_stream else best
        cutoff = 0.0
        if num_verification_reqs > 0:
            if calibrated:
                cutoff = self._break_even_cutoff(
                    float(utilities[best]),
                    int(rows[best]),
                    num_requests=cost_reqs,
                    one_stream=one_stream,
                )
            if req_is_lite is not None and np.all(req_is_lite[verifying_mask]):
                # The device has one cutoff a step: lite's own needs a lite-only step.
                cutoff = max(cutoff, lite_tau)
        self._step_cutoff = cutoff
        # The confidences come from an estimator that learns only from admitted
        # live drafts, so a long run of empty budgets -- or of device DeadRows
        # pruning every DSpark draft to 0 -- would leave it without the evidence
        # to ever admit one again. Periodically verify with DeadRows disabled
        # to keep it grounded.
        has_dspark_verifying = bool(np.any(dspark_verifying))
        dead_rows_starved = False
        if (
            cutoff > 0.0
            and has_dspark_verifying
            and stale_confidences.shape[1] > 0
        ):
            raw_p0 = stale_confidences[dspark_verifying, 0]
            dead_rows_starved = bool(np.all(~(raw_p0 >= cutoff)))

        if (draft_budget == 0 and max_draft_budget > 0) or dead_rows_starved:
            idle += 1
            if idle >= EXPLORE_AFTER_IDLE_STEPS:
                if draft_budget == 0:
                    draft_budget = min(num_reqs, max_draft_budget)
                elif dead_rows_starved and num_reqs > 1:
                    copy_drafts = int(scheduled_drafts[~dspark_verifying].sum())
                    min_dspark_budget = min(
                        copy_drafts + int(np.count_nonzero(dspark_verifying)),
                        max_draft_budget,
                    )
                    draft_budget = max(draft_budget, min_dspark_budget)
                self._step_cutoff = 0.0
                idle = 0
        elif max_draft_budget > 0 and (cutoff <= 0.0 or has_dspark_verifying):
            idle = 0
        self._steps_without_drafts = idle
        if calibration is not None:
            # The device verifies the best ``draft_budget`` drafts above the cutoff.
            calibration.floor[slots] = (
                np.inf
                if draft_budget == 0
                else max(
                    self._step_cutoff,
                    float(scores[draft_budget - 1]) if draft_budget < len(scores) else 0.0,
                )
            )
        logger.debug(
            "DSpark adaptive verification selected %d/%d draft rows for %d "
            "requests at row cost %.3g",
            draft_budget,
            int(scheduled_drafts.sum()),
            num_reqs,
            self.row_cost,
        )
        if req_ids is not None:
            num_drafts_per_req = {
                req_id: int(num_drafts)
                for req_id, num_drafts in zip(req_ids, scheduled_drafts, strict=True)
            }
            num_non_draft_tokens_per_req = {
                req_id: int(num_tokens)
                for req_id, num_tokens in zip(
                    req_ids, num_non_draft_tokens, strict=True
                )
            }
            self._batch_budget = (
                num_drafts_per_req,
                num_non_draft_tokens_per_req,
                draft_budget,
            )
        else:
            self._batch_budget = (
                scheduled_drafts,
                num_non_draft_tokens,
                draft_budget,
            )
        if num_reqs > 0:
            self._batch_max_query_len = int(
                np.max(
                    num_non_draft_tokens
                    + np.minimum(scheduled_drafts, draft_budget)
                )
            )
        else:
            self._batch_max_query_len = None
        total_out_tokens = non_draft_total + draft_budget
        online = self._online_cost
        if online is not None:
            pending = getattr(self, "_pending_live_rows", None)
            if pending is not None and online._last_pure_decode:
                online._last_rows = self._live_rows(*pending)

            pure_decode = (
                num_reqs > 0
                and max_non_draft <= self.num_bonus_tokens
                and int(num_sampling_requests) == num_reqs
            )
            if pure_decode and draft_budget > 0 and self._step_cutoff > 0.0:
                self._pending_live_rows = (
                    non_draft_total,
                    draft_budget,
                    slots.copy(),
                    scheduled_drafts.copy(),
                    self._step_cutoff,
                )
            else:
                self._pending_live_rows = None
            from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

            pool = GlobalExpertSlotPool.get_active_pool()
            reads, lost = (0, 1.0) if pool is None else pool.decode_reads()
            online.observe(
                now_s=time.perf_counter(),
                num_reqs=num_reqs,
                rows=total_out_tokens,
                pure_decode=pure_decode,
                reads=reads,
                lost=lost,
            )
        return total_out_tokens

    def refill_draft_budget(
        self,
        batch_desc: Any,
        dp_sync_state: Any,
        num_tokens: int,
        *,
        decode_graph_eligible: bool,
    ) -> int:
        """Admit more scheduled drafts within a DP-synced varlen decode graph."""
        batch_budget = self._batch_budget
        if (
            batch_budget is None
            or dp_sync_state is None
            or not decode_graph_eligible
            or batch_desc.cg_mode != CUDAGraphMode.FULL
            or batch_desc.max_query_len is None
            or num_tokens >= batch_desc.num_tokens
        ):
            return num_tokens
        drafts, non_drafts, budget = batch_budget
        if isinstance(drafts, dict):
            num_non_draft_tokens = int(sum(non_drafts.values()))
            total_drafts = int(sum(drafts.values()))
        else:
            num_non_draft_tokens = int(non_drafts.sum())
            total_drafts = int(drafts.sum())
        budget_limit = min(
            total_drafts,
            self._max_total_logits - len(drafts) * self.num_bonus_tokens,
            batch_desc.num_tokens - num_non_draft_tokens,
        )
        if budget_limit > budget:
            self._batch_budget = (drafts, non_drafts, budget_limit)
            budget = budget_limit
        return num_non_draft_tokens + budget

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
        """The step's cutoff for the draft combine, or None when no row can be dead.

        Drafts whose survival, the running product of this step's confidences, is
        below the cutoff are marked as padding, so routed MoE skips their rows, and
        the request commits at most one token past its last live row. The batch shape
        is unchanged. The confidences are the current drafts', broadcast from rank 0,
        so every rank marks the same rows.

        A draft that would end the answer is dead too, with all after it, and so is
        every draft of a step that was under way when the answer ended
        (``stop_token_row``).
        """
        cutoff, self._step_cutoff = self._step_cutoff, None
        self._verified_clamped = False
        if not getattr(self, "_has_admitted_drafts", True):
            return None
        if cutoff is None:
            # Outside a step: the warm-up launches the kernel, at any cutoff.
            cutoff = BATCH_CUTOFF_CAP
        stops = None if self._stops is None else self._stops.gpu
        if cutoff <= 0.0 and stops is None:
            return None
        capacities = self._batch_draft_capacity[:num_reqs] if padded_rows > 0 else None
        self._verified_clamped = capacities is not None
        return DeadRows(
            self._confidence_probs,
            is_padding,
            self._dead_row_cut[:num_reqs],
            float(np.log(cutoff)) if cutoff > 0.0 else -float("inf"),
            int(padded_rows),
            capacities,
            stops,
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
        self,
        req_ids_or_idx_mapping: list[str] | torch.Tensor,
        idx_mapping: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """The step's logits offsets, query starts and draft budget, and its
        expanded state indices and positions (``expand_idx_mapping``'s), all
        from the admitted drafts."""
        if idx_mapping is None:
            assert isinstance(req_ids_or_idx_mapping, torch.Tensor)
            idx_mapping = req_ids_or_idx_mapping
            req_ids: list[str] | None = None
        else:
            assert isinstance(req_ids_or_idx_mapping, list)
            req_ids = req_ids_or_idx_mapping
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        drafts_entry, non_drafts_entry, draft_budget = batch_budget
        num_reqs = idx_mapping.shape[0]
        if isinstance(drafts_entry, dict):
            assert isinstance(non_drafts_entry, dict)
            ordered_req_ids = (
                req_ids if req_ids is not None else list(drafts_entry.keys())
            )
            scheduled_drafts = np.fromiter(
                (drafts_entry[req_id] for req_id in ordered_req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
            num_non_draft_tokens = np.fromiter(
                (non_drafts_entry[req_id] for req_id in ordered_req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
        else:
            scheduled_drafts = np.array(drafts_entry[:num_reqs], dtype=np.int32, copy=True)
            num_non_draft_tokens = np.asarray(non_drafts_entry[:num_reqs], dtype=np.int32)
        num_tokens = int(num_non_draft_tokens.sum()) + draft_budget

        # Rank draft slots by survival probability and admit the best prefix.
        # capacities enters holding each request's valid draft count (the kernel
        # uses it to bound eligible slots) and leaves holding the admitted count.
        num_draft_steps = getattr(self, "num_draft_steps", self.num_speculative_steps)
        trained_steps = short_block(num_draft_steps)
        max_scheduled_drafts = int(scheduled_drafts.max(initial=0))
        if max_scheduled_drafts <= trained_steps:
            step_steps = trained_steps
        elif max_scheduled_drafts <= num_draft_steps:
            step_steps = num_draft_steps
        else:
            step_steps = self.num_speculative_steps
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
    expert_slots = get_expert_offload_config(vllm_config).slots
    online_row_cost = expert_slots > 0 and tp_size == 1
    additional_config = get_additional_config(vllm_config)
    for unused in ("dead_rows_tau", "c1_dinkelbach"):
        if additional_config.get(unused) is not None:
            logger.info(
                "%s is no longer used: each step cuts its drafts where a row stops "
                "paying for itself",
                unused,
            )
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
        online_row_cost=online_row_cost,
        max_cudagraph_tokens=int(
            getattr(
                getattr(vllm_config, "compilation_config", None),
                "max_cudagraph_capture_size",
                None,
            )
            or 0
        ),
        copy_admitted_drafts_to_host=copy_admitted_drafts_to_host,
        lite_dead_rows_tau=lite_tau,
    )
