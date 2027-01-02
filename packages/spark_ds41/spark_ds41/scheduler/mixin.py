"""Spark scheduler helpers: prefill_yield=short (deep-context chunk stepping,
elapsed-stall K=2 decode interleave, short-probe admission, first-decode-due),
max_parallel_prefills, continues_prefill for late admission, copy-draft
placeholder widening, and attention-sink provisional draft-zero helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace
import bisect
import itertools
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from spark_ds41.scheduler.draft_depth import (
    MAX_LONG_REQUESTS,
    DraftDepth,
    decode_rows,
)
from spark_ds41.scheduler.long_chunks import LongChunks

if TYPE_CHECKING:
    from collections.abc import Iterator

    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.metrics.stats import SinkStats
    from vllm.v1.outputs import LogprobsLists
    from vllm.v1.request import Request


@dataclass(slots=True)
class _PausedPrefill:
    req_id: str
    chunk_tokens: int
    num_computed_at_start: int
    is_encoder_only: bool
    segments: tuple[tuple[int, int], ...]
    next_segment_idx: int = 1
    interleaved_steps: int = 0


def concat_logprobs(first: "LogprobsLists", second: "LogprobsLists") -> "LogprobsLists":
    """Rows of two steps, whose widths follow each step's largest logprobs
    request; the narrower rows are padded past every request's own columns."""
    from vllm.v1.outputs import LogprobsLists

    width = max(first.logprobs.shape[1], second.logprobs.shape[1])

    def pad(array: np.ndarray, value: float) -> np.ndarray:
        return np.pad(
            array, ((0, 0), (0, width - array.shape[1])), constant_values=value
        )

    return LogprobsLists(
        np.concatenate(
            [pad(first.logprob_token_ids, 0), pad(second.logprob_token_ids, 0)]
        ),
        np.concatenate(
            [pad(first.logprobs, float("-inf")), pad(second.logprobs, float("-inf"))]
        ),
        np.concatenate([first.sampled_token_ranks, second.sampled_token_ranks]),
        None,
    )


class SparkSchedulerMixin:
    # The rule for the drafter's depth, where it has more than one (Scheduler.__init__).
    _draft_depth: DraftDepth | None = None
    # When a chunk is longer than the usual ones, where the step budget has room for that.
    _long_chunks: LongChunks | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        orig_schedule = cls.__dict__.get("schedule")
        if callable(orig_schedule) and not getattr(
            orig_schedule, "_spark_long_chunks_wrapped", False
        ):

            def _wrapped_schedule(self, *args: Any, **kwargs: Any) -> "SchedulerOutput":
                if self._long_chunks is not None:
                    self.max_num_scheduled_tokens = self._long_chunks.begin_step(self)
                if self._saved_ends is not None:
                    self._saved_ends.begin_step(
                        ()
                        if self.running
                        else self._spark_waiting_to_prefill(self.max_num_running_reqs)
                    )
                return orig_schedule(self, *args, **kwargs)

            _wrapped_schedule._spark_long_chunks_wrapped = True  # type: ignore[attr-defined]
            cls.schedule = _wrapped_schedule  # type: ignore[assignment]

        orig_update = cls.__dict__.get("update_from_output")
        if callable(orig_update) and not getattr(
            orig_update, "_spark_corrupt_wrapped", False
        ):

            def _wrapped_update_from_output(
                self,
                scheduler_output: "SchedulerOutput",
                model_runner_output: Any,
            ) -> Any:
                self._quarantine_corrupted_sink_outputs(
                    scheduler_output, model_runner_output
                )
                self._observe_runaway_copy_drafts(
                    scheduler_output, model_runner_output
                )
                self._observe_draft_depth(scheduler_output, model_runner_output)
                return orig_update(self, scheduler_output, model_runner_output)

            _wrapped_update_from_output._spark_corrupt_wrapped = True  # type: ignore[attr-defined]
            cls.update_from_output = _wrapped_update_from_output  # type: ignore[assignment]

        orig_update_req = cls.__dict__.get("_update_request_with_output")
        if callable(orig_update_req) and not getattr(
            orig_update_req, "_spark_runaway_wrapped", False
        ):

            def _wrapped_update_request_with_output(
                self,
                request: "Request",
                new_token_ids: list[int],
                is_stale: bool = False,
                count_placeholders: bool = True,
            ) -> tuple[list[int], bool]:
                new_token_ids, stopped = orig_update_req(
                    self,
                    request,
                    new_token_ids,
                    is_stale=is_stale,
                    count_placeholders=count_placeholders,
                )
                if not stopped and not is_stale:
                    stopped = self._check_runaway_guard(request, new_token_ids)
                return new_token_ids, stopped

            _wrapped_update_request_with_output._spark_runaway_wrapped = True  # type: ignore[attr-defined]
            cls._update_request_with_output = _wrapped_update_request_with_output  # type: ignore[assignment]

    _DEEP_CONTEXT_THRESHOLD_TOKENS: int = 262144
    _ULTRA_DEEP_CONTEXT_THRESHOLD_TOKENS: int = 524288
    _DEEP_CONTEXT_CHUNK_GRID: int = 2048
    _DEEP_CONTEXT_CHUNK_TIER: int = 4096
    _ULTRA_DEEP_CONTEXT_CHUNK_TIER: int = 2048
    _PREFILL_DECODE_INTERLEAVE_STEPS: int = 2
    _PREFILL_DECODE_STALL_THRESHOLD_S: float = 1.0
    _PREFILL_STEP_FIXED_S: float = 0.1517
    _PREFILL_STEP_MARGINAL_S_PER_TOK: float = 1.969e-4
    _PREFILL_STEP_ATTN_S_PER_TOK2: float = 2.044e-9
    _PREFILL_WALL_CLOCK_MIN_S: float = 0.05
    # A round figure, about 60% of tp4-ring's rate at 131K tokens. Lower lets a long
    # prompt be passed for longer after it arrives.
    _SHORTEST_FIRST_TOKENS_PER_S: float = 10_000.0
    # By Sparks, where experts come from the drive: (tokens to prefill, seconds alone), measured
    # 2027-01-02. The first few hundred tokens need most of the experts, so they cost the most.
    _PROMPT_ALONE_S: dict[int, tuple[tuple[int, float], ...]] = {
        1: ((0, 0.3), (55, 0.8), (300, 4.1), (1_150, 6.8), (4_000, 8.1), (40_000, 13.0), (145_000, 34.3)),
        2: ((0, 0.1), (55, 0.15), (300, 0.7), (1_400, 1.2), (4_000, 1.9), (40_000, 6.8), (110_000, 16.6)),
    }
    # A prompt of several chunks passes the long one being prefilled when it has at
    # most this fraction of that one's tokens left.
    _PASS_LENGTH_RATIO: int = 4
    # Tokens other prompts prefilled ahead of one long prompt: (its ID, tokens).
    _spark_passed: tuple[str, int] = ("", 0)
    _spark_pass_open: bool = True
    # The long prompt gave a step away and no prefill has started since.
    _spark_gave_way: bool = False
    _PREFILL_SEGMENT_SHORT_DEFER_MULTIPLIER: int = 2
    # Steps other requests get between two pieces of a paused prefill.
    _PREFILL_INTERLEAVE_STEPS: int = 1
    # Waiting requests a step looks at: at least 64, and two full sets of seats.
    _WAITING_SCAN: int = 64
    # With more prompt tokens than this many step budgets waiting behind it, a chunk
    # keeps every second of its pauses; with twice as many, every fourth.
    _PREFILL_BACKLOG_BUDGETS: int = 2
    # Beside this many decodes a chunk of at most half the usual tokens keeps every
    # second of its pauses. Beside fewer a step is short, and a pause costs it little.
    _SMALL_CHUNK_DECODES: int = 8
    _prefill_segments_cfg: Any = None
    _paused_prefill: _PausedPrefill | None = None
    _prefill_segment_defer_steps: int = 0
    # Where cached prompts and answers ended (model/saved_ends.py).
    _saved_ends: Any = None

    def _spark_init_scheduler(self) -> None:
        from spark_ds41 import install_sparse_grammar_output_wire
        from spark_ds41.cluster_features import (
            configure_cluster_features,
            get_prefill_layer_segments_config,
        )
        from spark_ds41.model.ced_cache import install_prefix_restore
        from spark_ds41.model.shared_window import install_shared_windows
        from spark_ds41.sampling.sink import SinkConfig

        configure_cluster_features(getattr(self, "vllm_config", None))
        install_sparse_grammar_output_wire()
        install_shared_windows(self)
        install_prefix_restore(self)
        spec_cfg = getattr(self.vllm_config, "speculative_config", None)
        self.sink_config = SinkConfig.for_model(self.vllm_config)
        self.sink_rejection: bool = self.sink_config is not None
        if self.sink_rejection and self.num_sampled_tokens_per_step != 1:
            raise ValueError(
                "Sink rejection holds back the token each step samples; "
                "diffusion models sample none."
            )
        self.enable_adaptive_verification: bool = bool(
            spec_cfg is not None
            and (
                getattr(spec_cfg, "enable_adaptive_verification", False)
                or getattr(self, "copy_drafts", False)
            )
        )
        self.prefill_yield: bool = (
            getattr(self.scheduler_config, "prefill_yield", "off") == "short"
        )
        self.prefill_yield_limit_s: float = float(
            getattr(self.scheduler_config, "prefill_yield_limit_s", 10.0)
        )
        raw_max_par = getattr(self.scheduler_config, "max_parallel_prefills", None)
        self.max_parallel_prefills: int = (
            int(raw_max_par) if isinstance(raw_max_par, int) else 0
        )
        self._prefill_yield_since: dict[str, float] = {}
        self._yielding_since = self._prefill_yield_since
        self._first_decode_due: set[str] = set()
        self._last_prefill_step_at: float | None = None
        self._last_prefill_step_est_s: float = 0.0
        self._last_prefill_output_id: int | None = None
        self._prefill_stall_accum_s: float = 0.0
        self._prefill_decode_interleave_remaining: int = 0
        # Only this model can stop a prefill between layers.
        self._prefill_segments_cfg: Any = (
            get_prefill_layer_segments_config(getattr(self, "vllm_config", None))
            if self._prefill_segment_layer_info()[1] is not None
            else None
        )
        self._paused_prefill: _PausedPrefill | None = None
        self._prefill_segment_defer_steps: int = 0
        self._long_chunks = (
            LongChunks.for_engine(self.vllm_config)
            if self._prefill_segments_enabled()
            else None
        )
        from spark_ds41.scheduler.runaway_guard import RunawayGuard

        self._runaway_guard = RunawayGuard()

    def _prefill_segments_enabled(self) -> bool:
        cfg = getattr(self, "_prefill_segments_cfg", None)
        if cfg is None or getattr(cfg, "enabled", True) is False:
            return False
        if getattr(self, "is_encoder_decoder", False) or getattr(
            self, "is_mm_encoder_only", False
        ):
            return False
        return True

    def _prefill_segment_layer_info(self) -> tuple[int, int | None]:
        """Return ``(num_hidden_layers, ced_decoder_start)`` for the model."""
        model_cfg = getattr(self, "model_config", None) or getattr(
            getattr(self, "vllm_config", None), "model_config", None
        )
        if model_cfg is None:
            return 0, None
        hf_cfg = getattr(model_cfg, "hf_config", None)
        text_cfg = (
            getattr(model_cfg, "hf_text_config", None)
            or (getattr(hf_cfg, "text_config", None) if hf_cfg is not None else None)
            or hf_cfg
        )
        if text_cfg is None:
            return 0, None
        num_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
        from spark_ds41.model.ced import ced_decoder_start

        ced_start = ced_decoder_start(text_cfg)
        if ced_start is None and hf_cfg is not None and hf_cfg is not text_cfg:
            ced_start = ced_decoder_start(hf_cfg)
        return num_layers, ced_start

    def _compute_prefill_segments(
        self,
        request: "Request",
        num_computed_at_start: int,
        chunk_tokens: int,
    ) -> tuple[bool, tuple[tuple[int, int], ...]]:
        """Build half-open layer segments ``((0, b0), ..., (b_last, final_end))``."""
        cfg = getattr(self, "_prefill_segments_cfg", None)
        num_layers, ced_start = self._prefill_segment_layer_info()
        if num_layers <= 0 or cfg is None:
            return False, ()

        is_encoder_only = False
        if (
            ced_start is not None
            and num_computed_at_start + chunk_tokens < request.num_prompt_tokens
        ):
            has_prompt_logprobs = (
                getattr(
                    getattr(request, "sampling_params", None),
                    "prompt_logprobs",
                    None,
                )
                is not None
            )
            if not has_prompt_logprobs:
                from spark_ds41.model.ced import PromptReplay

                replay_win = PromptReplay.from_vllm_config(
                    getattr(self, "vllm_config", None)
                ).standard_tokens
                if (
                    num_computed_at_start + chunk_tokens
                    <= request.num_prompt_tokens - replay_win
                ):
                    is_encoder_only = True

        final_end = (
            ced_start + 1
            if (is_encoder_only and ced_start is not None)
            else num_layers
        )
        # Drop any boundary leaving a 1-layer trailing tail (e.g. [20, 21) on
        # encoder_only chunks, coalescing it into [14, 21)).
        boundaries = sorted(
            {
                int(b)
                for b in getattr(cfg, "boundaries", ())
                if 0 < int(b) < final_end and (final_end - int(b)) > 1
            }
        )
        if not boundaries:
            return is_encoder_only, ()
        stride = max(
            self._spark_prefill_pause_stride(request),
            self._spark_small_chunk_pause_stride(request, chunk_tokens),
        )
        if stride > 1:
            # Pieces of even size, and never fewer than one pause.
            boundaries = (
                boundaries[stride - 1 :: stride]
                or boundaries[len(boundaries) // 2 :][:1]
            )
        points = [0, *boundaries, final_end]
        segments = tuple(
            (points[i], points[i + 1]) for i in range(len(points) - 1)
        )
        return is_encoder_only, segments

    def _spark_waiting_scan(self) -> int:
        return max(
            self._WAITING_SCAN,
            2 * int(getattr(self, "max_num_running_reqs", 0) or 0),
        )

    def _spark_waiting_to_prefill(
        self, scan: int | None = None
    ) -> Iterator[Request]:
        """Those of the first ``scan`` waiting requests that could be admitted now:
        not blocked on a transfer or a grammar, say, or on output still to be dropped."""
        from vllm.v1.request import RequestStatus

        if scan is None:
            scan = self._spark_waiting_scan()

        queues = itertools.chain(
            getattr(self, "kv_holding_waiting", ()),
            getattr(self, "skipped_waiting", ()),
            self.waiting,
        )
        for req in itertools.islice(queues, scan):
            if req.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                continue
            if getattr(req, "num_stale_output_tokens", 0) and not getattr(
                req, "drop_stale_output", False
            ):
                continue
            yield req

    def _spark_prefill_pause_stride(self, request: "Request") -> int:
        """Which of a chunk's configured pauses ``request`` keeps: every one, every
        second or every fourth, by the prompt tokens waiting behind it.

        Each pause gives the decodes a step and holds up every prompt in the queue.
        Beside a short queue that is what keeps the streams smooth. Beside a long one,
        seven pauses a chunk cost the queue more time than they give the streams.
        """
        limit = self._PREFILL_BACKLOG_BUDGETS * int(
            self._long_chunks.sizes.usual_rows
            if self._long_chunks is not None
            else self.scheduler_config.max_num_batched_tokens
        )
        backlog = 0
        for other in self._spark_waiting_to_prefill():
            if other.request_id == request.request_id:
                continue
            backlog += max(
                0, other.num_tokens - self._spark_waiting_computed_tokens(other)
            )
            if backlog > 2 * limit:
                return 4
        return 2 if backlog > limit else 1

    def _spark_small_chunk_pause_stride(
        self, request: "Request", chunk_tokens: int
    ) -> int:
        """Which pauses a chunk of ``request`` keeps by its size: every second one if it
        has at most half the usual tokens and enough decodes run beside it.

        Six of its layers then have no more tokens to compute than three of a usual
        chunk. Where experts are read from the drive, a layer's time does not go by its
        tokens, and every pause stays.
        """
        from spark_ds41.cluster_features import get_expert_offload_config

        usual = int(self.scheduler_config.long_prefill_token_threshold or 0)
        if 2 * chunk_tokens > usual or get_expert_offload_config(self.vllm_config).enabled:
            return 1
        decodes = sum(
            not other.is_prefill_chunk and not self._needs_no_more_steps(other)
            for other in self.running
            if other.request_id != request.request_id
        )
        return 2 if decodes >= self._SMALL_CHUNK_DECODES else 1

    def _spark_waiting_computed_tokens(self, req: Request) -> int:
        """The prompt tokens a waiting request will not prefill: those it has
        computed, or its prefix-cache hit on this node's GPU.

        A KV connector can only lengthen the hit, so the local one is a safe
        lower bound beside it. The probe takes no blocks, and each request is
        looked up once a step.
        """
        if req.num_computed_tokens:
            return req.num_computed_tokens
        manager = getattr(self, "kv_cache_manager", None)
        if manager is None or getattr(manager, "boundary_checkpoints", None) is not None:
            return 0
        step = getattr(self, "current_step", None)
        memo_step, memo = getattr(self, "_spark_waiting_hits", (None, None))
        if memo is None or step is None or memo_step != step:
            memo = {}
            self._spark_waiting_hits = (step, memo)
        hit = memo.get(req.request_id)
        if hit is None:
            if hasattr(manager, "get_num_cached_tokens"):
                hit = manager.get_num_cached_tokens(req)
            elif getattr(self, "connector", None) is None and hasattr(
                manager, "get_computed_blocks"
            ):
                hit = manager.get_computed_blocks(req)[1]
            else:
                return 0
            # Tokens admission replays that the coordinator has not taken off.
            replay = getattr(self, "prefix_replay_tokens", 0) - getattr(
                getattr(manager, "coordinator", None), "prefix_replay_tokens", 0
            )
            hit = memo[req.request_id] = max(0, hit - max(0, replay))
        return hit

    def _spark_has_runnable_non_paused(self, paused: _PausedPrefill) -> bool:
        """Whether a decode or short (``< min_tokens``) prefill can run while
        ``paused`` stays parked on GPU."""
        cfg = self._prefill_segments_cfg
        min_tokens = int(getattr(cfg, "min_tokens", 0) or 0)
        # A long chunk pauses for every prompt that may pass the one it belongs to.
        passing = self._spark_is_long_chunk(paused.chunk_tokens)
        for req in self.running:
            if req.request_id == paused.req_id:
                continue
            if self._needs_no_more_steps(req):
                continue
            if self.current_step < getattr(req, "next_decode_eligible_step", 0):
                continue
            if self._ec_transfer_pending(
                req, req.num_computed_tokens - req.num_output_placeholders
            ):
                continue
            if not req.is_prefill_chunk:
                return True
            remaining = req.num_tokens - req.num_computed_tokens
            if 0 < remaining < min_tokens or (
                passing
                and self._prefill_finishes_in_chunk(req.num_computed_tokens, req.num_tokens)
            ):
                return True

        unpaused = getattr(self._pause_state, "name", "UNPAUSED") == "UNPAUSED"
        max_active = getattr(self, "max_num_active_reqs", self.max_num_running_reqs)
        num_active = len(self.running) + getattr(
            self, "num_waiting_for_streaming_input", 0
        )
        if not unpaused or num_active >= max_active:
            return False

        return self._spark_has_queued_short_prefill(min_tokens) or (
            passing and self._short_prefill_waiting(time.monotonic())
        )

    def _spark_has_queued_short_prefill(self, min_tokens: int) -> bool:
        """Whether a waiting request has fewer than ``min_tokens`` left to prefill."""
        return any(
            0 < req.num_tokens - self._spark_waiting_computed_tokens(req) < min_tokens
            for req in self._spark_waiting_to_prefill()
        )

    def _spark_prefill_segment_min_tokens(self) -> int:
        return int(
            getattr(getattr(self, "_prefill_segments_cfg", None), "min_tokens", 0)
            or 0
        )

    def _spark_has_queued_long_prefill(
        self, min_tokens: int, scan: int | None = None
    ) -> bool:
        """Whether any waiting/preempted request in the first ``scan`` entries
        still needs ``>= min_tokens`` prefill tokens."""
        return any(
            # A prompt this short needs no cache lookup.
            req.num_tokens >= min_tokens
            and req.num_tokens - self._spark_waiting_computed_tokens(req) >= min_tokens
            for req in self._spark_waiting_to_prefill(scan)
        )

    def _spark_has_long_prefill_candidate(self) -> bool:
        """Whether a running or waiting request has a long prefill chunk
        (``>= min_tokens``) ready to start segment 0."""
        min_tokens = self._spark_prefill_segment_min_tokens()
        for req in self.running:
            if not req.is_prefill_chunk:
                continue
            if self._needs_no_more_steps(req):
                continue
            if req.num_tokens - req.num_computed_tokens >= min_tokens:
                return True
        unpaused = getattr(self._pause_state, "name", "UNPAUSED") == "UNPAUSED"
        max_active = getattr(self, "max_num_active_reqs", self.max_num_running_reqs)
        num_active = len(self.running) + getattr(
            self, "num_waiting_for_streaming_input", 0
        )
        if not unpaused or num_active >= max_active:
            return False
        return self._spark_has_queued_long_prefill(min_tokens, scan=64)

    def _spark_has_any_long_prefill(self, scan: int = 64) -> bool:
        """Whether any running or waiting request still needs a long prefill
        (>= min_tokens), regardless of temporary max_active saturation."""
        min_tokens = self._spark_prefill_segment_min_tokens()
        if min_tokens <= 0:
            return False
        for req in self.running:
            if not req.is_prefill_chunk:
                continue
            if self._needs_no_more_steps(req):
                continue
            if req.num_tokens - req.num_computed_tokens >= min_tokens:
                return True
        return self._spark_has_queued_long_prefill(min_tokens, scan=scan)

    def _spark_should_defer_short_for_force_start(
        self, num_tokens_to_schedule: int
    ) -> bool:
        """When forcing segment 0 of a long prefill, avoid admitting short
        prompts ahead of it in the same step so has_other_scheduled stays False."""
        min_tokens = self._spark_prefill_segment_min_tokens()
        if not self._prefill_segments_enabled() or min_tokens <= 0:
            return False
        return (
            num_tokens_to_schedule < min_tokens
            and self._spark_has_long_prefill_candidate()
        )

    def _spark_begin_prefill_segment_step(self, token_budget: int) -> str:
        """Decide layer-boundary prefill preemption mode for this step."""
        if not self._prefill_segments_enabled() or token_budget <= 0:
            return "disabled"
        paused = getattr(self, "_paused_prefill", None)
        if paused is None:
            return "normal"
        req = self.requests.get(paused.req_id)
        if req is None or req not in self.running:
            self._paused_prefill = None
            return "normal"
        raw_interleave = getattr(
            self._prefill_segments_cfg,
            "max_interleave_steps",
            self._PREFILL_INTERLEAVE_STEPS,
        )
        max_interleave = int(raw_interleave or 0)
        if (
            paused.interleaved_steps < max_interleave
            and self._spark_has_runnable_non_paused(paused)
        ):
            return "interleave"
        if (
            paused.interleaved_steps == max_interleave
            and self._spark_has_waiting_short_for_segments()
        ):
            return "interleave"
        return "resume"

    def _spark_has_waiting_short_for_segments(self) -> bool:
        """Whether a waiting request is strictly shorter than ``min_tokens``
        (a genuinely short prompt that should run ahead of starting a new
        layer-segmented long prefill)."""
        cfg = self._prefill_segments_cfg
        min_tokens = int(getattr(cfg, "min_tokens", 0) or 0)
        unpaused = getattr(self._pause_state, "name", "UNPAUSED") == "UNPAUSED"
        max_active = getattr(self, "max_num_active_reqs", self.max_num_running_reqs)
        num_active = len(self.running) + getattr(
            self, "num_waiting_for_streaming_input", 0
        )
        if not unpaused or num_active >= max_active:
            return False
        return self._spark_has_queued_short_prefill(min_tokens)

    def _spark_should_force_start_prefill_segment(self, seg_mode: str) -> bool:
        if seg_mode != "normal":
            return False
        if not self._spark_has_long_prefill_candidate():
            return False
        raw_interleave = getattr(
            self._prefill_segments_cfg,
            "max_interleave_steps",
            self._PREFILL_INTERLEAVE_STEPS,
        )
        max_interleave = int(raw_interleave or 0)
        if self._spark_has_waiting_short_for_segments():
            max_short_defer = (
                max(
                    max_interleave
                    * self._PREFILL_SEGMENT_SHORT_DEFER_MULTIPLIER,
                    max_interleave + 4,
                )
                if max_interleave > 0
                else 0
            )
            return self._prefill_segment_defer_steps >= max_short_defer
        return self._prefill_segment_defer_steps >= max_interleave

    def _spark_has_concurrent_work_for_segments(
        self,
        request: "Request",
        *,
        has_other_scheduled: bool = False,
        num_runnable_decodes: int = 0,
    ) -> bool:
        """Whether a request other than ``request`` could use a pause in its
        chunk: a decode, or a prompt with fewer than ``min_tokens`` left.

        Another long prompt cannot run in a pause, so it is no reason to make
        one. A decode that is only between steps counts: it can run by the next
        layer boundary.
        """
        if has_other_scheduled or num_runnable_decodes > 0:
            return True
        cfg = self._prefill_segments_cfg
        min_tokens = int(getattr(cfg, "min_tokens", 0) or 0)
        for other in self.running:
            if other.request_id == request.request_id:
                continue
            if self._needs_no_more_steps(other):
                continue
            if not other.is_prefill_chunk:
                return True
            if 0 < other.num_tokens - other.num_computed_tokens < min_tokens:
                return True
        return self._spark_has_waiting_short_for_segments()

    def _spark_next_prefill_segment(
        self, paused: _PausedPrefill, request: "Request"
    ) -> tuple[tuple[int, int], bool]:
        """The layers ``paused`` runs next, and whether they finish its chunk.

        When no other request could use the pauses that are left, the rest of the
        chunk runs in one piece. A long chunk keeps them for requests that arrive, and
        while there is one it pauses after every layer: one of its layers takes about as
        long as the three between two pauses of a chunk that runs beside others.
        """
        index = paused.next_segment_idx
        last = len(paused.segments) - 1
        start, end = paused.segments[index]
        if index == last:
            return (start, end), True
        others = self._spark_has_concurrent_work_for_segments(request)
        if not self._spark_is_long_chunk(paused.chunk_tokens):
            if not others:
                paused.next_segment_idx = last
                end = paused.segments[last][1]
        elif others and end - start > 1:
            pieces = ((start, start + 1), (start + 1, end))
            paused.segments = (
                *paused.segments[:index], *pieces, *paused.segments[index + 1 :]
            )
            end = start + 1
        return (start, end), paused.next_segment_idx == last

    def _spark_plan_prefill_segment(
        self,
        request: "Request",
        num_computed_tokens: int,
        num_new_tokens: int,
        *,
        is_prefill: bool,
        has_other_scheduled: bool,
        num_runnable_decodes: int,
        force_start: bool,
        seg_mode: str,
    ) -> tuple[str, bool, tuple[tuple[int, int], ...]]:
        """Decide whether a candidate prefill chunk runs normally, defers to
        keep a decode step pure, or starts segment 0 of a segmented prefill."""
        if seg_mode == "disabled" or not is_prefill:
            return "normal", False, ()
        # Before the length test: a deep prompt's small chunks run whole, and would keep
        # both the decodes and the waiting prompt out of every forced step.
        if force_start and self._spark_gives_way(request):
            return "defer", False, ()
        cfg = self._prefill_segments_cfg
        min_tokens = int(getattr(cfg, "min_tokens", 0) or 0)
        if num_new_tokens < min_tokens:
            return "normal", False, ()
        if self._spark_is_long_chunk(num_new_tokens):
            is_encoder_only, segments = self._compute_prefill_segments(
                request, num_computed_tokens, num_new_tokens
            )
            return "start" if len(segments) > 1 else "normal", is_encoder_only, segments
        paused = self._paused_prefill
        if (
            seg_mode == "interleave"
            and paused is not None
            and self._spark_is_long_chunk(paused.chunk_tokens)
        ):  # a whole chunk of a prompt that passes the paused one, or none
            passes = self._prefill_finishes_in_chunk(
                num_computed_tokens, request.num_tokens, num_runnable_decodes
            )
            return "normal" if passes else "defer", False, ()
        # Longer chunks start only without decodes: a prompt that arrives waits for one.
        if 0 < self._max_paused_tokens() < num_new_tokens:
            return "normal", False, ()
        if seg_mode == "normal" and not self._spark_has_concurrent_work_for_segments(
            request,
            has_other_scheduled=has_other_scheduled,
            num_runnable_decodes=num_runnable_decodes,
        ):
            return "normal", False, ()
        is_encoder_only, segments = self._compute_prefill_segments(
            request, num_computed_tokens, num_new_tokens
        )
        if len(segments) < 2:
            return "normal", False, ()
        if seg_mode == "interleave":
            return "defer", is_encoder_only, segments
        if has_other_scheduled or (
            not force_start
            and num_runnable_decodes > 0
            and self._prefill_segment_defer_steps < self._PREFILL_INTERLEAVE_STEPS
        ):
            return "defer", is_encoder_only, segments
        return "start", is_encoder_only, segments

    def _spark_start_paused_prefill(
        self,
        request: "Request",
        num_computed_at_start: int,
        chunk_tokens: int,
        is_encoder_only: bool,
        segments: tuple[tuple[int, int], ...],
    ) -> tuple[int, int]:
        """Record a newly started layer-segmented prefill and return segment 0."""
        self._paused_prefill = _PausedPrefill(
            req_id=request.request_id,
            chunk_tokens=chunk_tokens,
            num_computed_at_start=num_computed_at_start,
            is_encoder_only=is_encoder_only,
            segments=segments,
            next_segment_idx=1,
            interleaved_steps=0,
        )
        self._prefill_segment_defer_steps = 0
        self._spark_gave_way = False
        if self._long_chunks is not None and self._spark_is_long_chunk(chunk_tokens):
            self._long_chunks.running = request
        request.is_prefill_chunk = True
        self._inflight_prefills.add(request)
        return segments[0]

    def _spark_select_preemption_victim(self, current_request: "Request") -> "Request":
        """Pick the preemption victim, preferring non-paused requests over
        ``self._paused_prefill`` to preserve its GPU carry when possible."""
        from vllm.v1.core.sched.request_queue import SchedulingPolicy

        paused = getattr(self, "_paused_prefill", None)
        if paused is not None:
            paused_id = paused.req_id
            non_paused_others = [
                r
                for r in self.running
                if r.request_id != paused_id and r is not current_request
            ]
            if non_paused_others:
                if self.policy == SchedulingPolicy.PRIORITY:
                    return max(
                        non_paused_others,
                        key=lambda r: (r.priority, r.arrival_time),
                    )
                return non_paused_others[-1]
            for r in self.running:
                if r.request_id == paused_id and r is not current_request:
                    return r
        if self.policy == SchedulingPolicy.PRIORITY:
            return max(
                self.running,
                key=lambda r: (r.priority, r.arrival_time),
            )
        return self.running[-1]

    def _spark_schedule_paused_prefill_segment(
        self,
        iteration_details: Any,
        hold: Any,
    ) -> "SchedulerOutput":
        """Emit the next (or final) layer segment for ``self._paused_prefill``."""
        from vllm.v1.core.sched.output import (
            KVConnectorBlockState,
            SchedulerOutput,
        )
        from vllm.v1.metrics.iteration_workload import make_scheduled_workload

        paused = self._paused_prefill
        assert paused is not None
        req = self.requests[paused.req_id]
        req_id = paused.req_id
        seg, is_final = self._spark_next_prefill_segment(paused, req)
        paused.interleaved_steps = 0

        num_scheduled_tokens = {req_id: paused.chunk_tokens}
        total_num_scheduled_tokens = paused.chunk_tokens
        req_to_new_blocks = {req_id: self.kv_cache_manager.empty_kv_cache_blocks}

        cached_reqs_data = self._make_cached_request_data(
            [req],
            num_scheduled_tokens,
            {},
            req_to_new_blocks,
            iteration_details=iteration_details,
        )
        if iteration_details is not None:
            iteration_details.num_prefill_requests = (
                len(num_scheduled_tokens) - iteration_details.num_decode_requests
            )
            iteration_details.num_prefill_tokens = (
                total_num_scheduled_tokens - iteration_details.num_decode_tokens
            )
            if self.observability_config.enable_logging_iteration_details:
                iteration_details.scheduled_workload = make_scheduled_workload(
                    [], [req], num_scheduled_tokens
                )

        boundary_state_offloads = (
            self.kv_cache_manager.take_boundary_state_offloads()
        )
        kv_connector_block_state = None
        if self.connector is not None and is_final:
            block_state_req_ids = set(num_scheduled_tokens)
            block_state_req_ids.update(
                rid for rid in boundary_state_offloads if rid in self.requests
            )
            kv_connector_block_state = KVConnectorBlockState(
                req_ids=block_state_req_ids,
                resolve_block_ids=self.kv_cache_manager.get_block_ids,
                boundary_state_offloads=boundary_state_offloads,
            )

        kv_cache_block_copies, cow_retained_blocks = (
            self.kv_cache_manager.take_kv_cache_block_copies()
        )
        mamba_prefill_checkpoints, checkpoint_retained_blocks = (
            self.kv_cache_manager.take_mamba_prefill_checkpoints()
        )
        step_retained_blocks = cow_retained_blocks + checkpoint_retained_blocks
        if step_retained_blocks:
            self._free_cow_retained_blocks(
                step_retained_blocks, self.sched_step_seq + 1
            )

        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[1]
        elif self._draft_depth is not None:
            num_spec_tokens_to_schedule = self._draft_depth.choose(num_scheduled_tokens)

        drafts_needed = is_final and (
            not self.can_skip_drafts
            or not self._drafts_unused(
                req, paused.num_computed_at_start, paused.chunk_tokens
            )
        )

        if is_final:
            self.kv_cache_manager.cache_allocated_blocks(
                req, paused.num_computed_at_start + paused.chunk_tokens
            )
            self._paused_prefill = None
        else:
            paused.next_segment_idx += 1

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            iteration_details=iteration_details,
            preempted_req_ids=self.reset_preempted_req_ids,
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_cache_events=self.encoder_cache_manager.take_events() or None,
            encoder_cache_epoch=self._encoder_cache_epoch,
            encoder_input_updates={},
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            has_sync_kv_loads=False,
            has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
            kv_cache_block_copies=kv_cache_block_copies or None,
            mamba_prefill_checkpoints=mamba_prefill_checkpoints or None,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
            sink_draft_zero_req_ids=set() if self.sink_rejection else None,
            prefill_layer_segment=seg,
            prefill_segment_final=is_final,
        )

        if self.connector is not None and is_final:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta
        elif self.connector is not None and (
            scheduler_output.finished_req_ids
            or scheduler_output.preempted_req_ids
            or kv_cache_block_copies
        ):
            # Each request is reported finished or preempted once, on the next step,
            # and that step can be this one: the connector must hear of it here to save
            # its last blocks and let its state go. As on segment 0, offer it none of
            # the paused prompt's tokens, whose KV has only some of its layers.
            scheduler_output.kv_connector_metadata = self._build_kv_connector_meta(
                self.connector,
                replace(
                    scheduler_output,
                    num_scheduled_tokens={},
                    total_num_scheduled_tokens=0,
                ),
            )
        if self.aux_output_connector is not None and is_final:
            scheduler_output.aux_output_connector_metadata = (
                self.aux_output_connector.build_connector_meta(
                    scheduler_output, self.requests
                )
            )
        if self.ec_connector is not None and is_final:
            scheduler_output.ec_connector_metadata = (
                self.ec_connector.build_connector_meta(scheduler_output)
            )
        scheduler_output.kv_connector_block_state = None

        if self.defer_block_free and is_final:
            self.sched_step_seq += 1
        if hold is not None and is_final:
            hold.on_scheduled(scheduler_output, self.requests)
        self._update_after_schedule(scheduler_output)
        return scheduler_output

    @property
    def late_admission_on_continuing_prefill(self) -> bool:
        """When prefill_yield or layer-segmented prefill is active, wait for
        VLLM_LATE_ADMISSION_LAYER on continuing prompt chunks too so newly
        arrived short prompts preempt the next chunk instead of sitting behind
        two locked-in chunks."""
        return bool(
            getattr(self, "prefill_yield", False)
            or self._prefill_segments_enabled()
        )

    def continues_prefill(self, scheduler_output: SchedulerOutput) -> bool:
        """Whether a scheduled step carries a prompt chunk that is not its
        request's last, so late admission decides the next step immediately."""
        for req_id in scheduler_output.num_scheduled_tokens:
            req = self.requests.get(req_id)
            if req is not None and req.is_prefill_chunk:
                return True
        return False

    def _context_aware_chunk_threshold(
        self,
        num_computed_tokens: int,
        num_runnable_decodes: int = 0,
    ) -> int:
        return SparkSchedulerMixin._deep_chunk_threshold(
            self,
            int(getattr(self.scheduler_config, "long_prefill_token_threshold", 0) or 0),
            num_computed_tokens,
            num_runnable_decodes,
        )

    def _spark_is_long_chunk(self, chunk_tokens: int) -> bool:
        return self._long_chunks is not None and self._long_chunks.is_long(chunk_tokens)

    def _max_paused_tokens(self) -> int:
        """The longest chunk that may pause between layers, or 0 for no limit."""
        return int(getattr(getattr(self, "_prefill_segments_cfg", None), "max_tokens", 0) or 0)

    def _deep_chunk_threshold(
        self,
        base_threshold: int,
        num_computed_tokens: int,
        num_runnable_decodes: int,
    ) -> int:
        """``base_threshold``, lowered for a deep prompt beside running decodes.

        Chunks shrink past 256K and 512K tokens only where they cannot pause between
        layers (pipeline shapes). Elsewhere the pauses already bound a decode's wait,
        and a smaller chunk has as many of them, so shrinking only slows the prompt.

        ``prefill_layer_segments.max_tokens`` limits the chunks beside decodes: a paused
        chunk holds its hidden states in GPU memory.
        """
        long_chunks = getattr(self, "_long_chunks", None)
        if long_chunks is not None and long_chunks.longest:
            return long_chunks.threshold
        if num_runnable_decodes > 0 and base_threshold > 0:
            cap = SparkSchedulerMixin._max_paused_tokens(self)
            if 0 < cap < base_threshold:
                base_threshold = cap
        if (
            base_threshold <= SparkSchedulerMixin._DEEP_CONTEXT_CHUNK_GRID
            or num_runnable_decodes <= 0
            or not getattr(self, "prefill_yield", False)
            or num_computed_tokens < SparkSchedulerMixin._DEEP_CONTEXT_THRESHOLD_TOKENS
            or SparkSchedulerMixin._prefill_segments_enabled(self)
        ):
            return base_threshold
        if (
            num_computed_tokens
            >= SparkSchedulerMixin._ULTRA_DEEP_CONTEXT_THRESHOLD_TOKENS
        ):
            return min(base_threshold, SparkSchedulerMixin._ULTRA_DEEP_CONTEXT_CHUNK_TIER)
        return min(base_threshold, SparkSchedulerMixin._DEEP_CONTEXT_CHUNK_TIER)

    def _check_aligned_prefill_chunks(self) -> None:
        """A whole aligned chunk must fit beside every decoding request's rows, or
        a long prompt would wait for the decodes to end."""
        threshold = self.scheduler_config.long_prefill_token_threshold
        decode_rows = self.max_decode_rows
        if threshold <= 0 or threshold + decode_rows > self.max_num_scheduled_tokens:
            raise ValueError(
                "aligned prefill chunks need long_prefill_token_threshold "
                f"({threshold}) plus {decode_rows} decode rows within the "
                f"{self.max_num_scheduled_tokens}-token step budget"
            )

    def _aligned_prefill_chunk(
        self,
        num_computed_tokens: int,
        num_new_tokens: int,
        num_runnable_decodes: int = 0,
    ) -> int:
        """The prefill chunk that ends at the next multiple of the active
        long-prefill threshold, or at the prompt end."""
        threshold = SparkSchedulerMixin._context_aware_chunk_threshold(
            self, num_computed_tokens, num_runnable_decodes
        )
        long_chunks = getattr(self, "_long_chunks", None)
        if long_chunks is not None:
            chunk = long_chunks.chunk(num_computed_tokens, num_new_tokens, threshold)
            if chunk is not None:
                return chunk
        if threshold <= 0:
            return num_new_tokens
        return min(num_new_tokens, threshold - num_computed_tokens % threshold)

    def _spark_context_aware_chunk_threshold(
        self,
        request: Request,
        base_threshold: int,
        num_runnable_decodes: int,
    ) -> int:
        return self._deep_chunk_threshold(
            base_threshold, request.num_computed_tokens, num_runnable_decodes
        )

    def _spark_estimate_prefill_step_s(
        self, chunk_tokens: int, computed_tokens: int
    ) -> float:
        if chunk_tokens <= 0:
            return 0.0
        threshold = self.scheduler_config.long_prefill_token_threshold
        if 0 < threshold < SparkSchedulerMixin._DEEP_CONTEXT_CHUNK_GRID:
            effective_q = chunk_tokens * (6096.0 / threshold)
        else:
            effective_q = float(chunk_tokens)
        avg_ctx = max(0.0, float(computed_tokens)) + 0.5 * effective_q
        return (
            self._PREFILL_STEP_FIXED_S
            + self._PREFILL_STEP_MARGINAL_S_PER_TOK * effective_q
            + self._PREFILL_STEP_ATTN_S_PER_TOK2 * effective_q * avg_ctx
        )

    _estimate_prefill_step_s = _spark_estimate_prefill_step_s

    def _prefill_yield_expired(self, request_id: str, now: float) -> bool:
        since = self._prefill_yield_since.get(request_id)
        return since is not None and (now - since) >= self.prefill_yield_limit_s

    _spark_prefill_yield_expired = _prefill_yield_expired

    def _spark_longest_prefill(self) -> "Request | None":
        """The admitted prompt with the most tokens left to prefill."""
        return max(
            (r for r in self.running if r.is_prefill_chunk),
            key=lambda r: r.num_tokens - r.num_computed_tokens,
            default=None,
        )

    def _spark_update_passing(self) -> bool:
        """Whether an admitted prompt is passing the longest one, at a step's start.

        Once other prompts have prefilled half the longest one's length ahead of it,
        no further prompt of several chunks passes. One that is passing finishes.
        """
        longest = self._spark_longest_prefill()
        if longest is None:
            self._spark_passed, self._spark_pass_open = ("", 0), True
            return False
        if self._spark_passed[0] != longest.request_id:
            self._spark_passed, self._spark_pass_open = (longest.request_id, 0), True
        others = [r for r in self.running if r.is_prefill_chunk and r is not longest]
        if not others:
            self._spark_pass_open = self._spark_passed[1] < longest.num_tokens // 2
        return any(
            self._prefill_finishes_in_chunk(r.num_computed_tokens, r.num_tokens)
            for r in others
        )

    def _spark_gives_way(self, request: "Request") -> bool:
        """Whether an admitted long prompt leaves the prefill step it could start to
        a shorter one, as it does when no request is decoding.

        Without this the long prompt takes every such step, and a prompt that could
        go first waits for all of it. It gives way once in a row: if the shorter one
        could not start (no free KV blocks, say), the next step is the long prompt's.
        """
        if (
            not getattr(self, "prefill_yield", False)
            or self._spark_gave_way
            or request not in self.running
            or self._prefill_finishes_in_chunk(
                request.num_computed_tokens, request.num_tokens
            )
        ):
            return False
        now = time.monotonic()
        if self._prefill_yield_expired(request.request_id, now):
            return False
        shorter_running = any(
            r is not request
            and r.is_prefill_chunk
            and self._prefill_finishes_in_chunk(r.num_computed_tokens, r.num_tokens)
            for r in self.running
        )
        unpaused = getattr(self._pause_state, "name", "UNPAUSED") == "UNPAUSED"
        seats = len(self.running) + getattr(self, "num_waiting_for_streaming_input", 0)
        if not shorter_running and not (
            unpaused
            and seats < self.max_num_running_reqs
            and self._short_prefill_waiting(now)
        ):
            return False
        self._prefill_yield_since.setdefault(request.request_id, now)
        self._spark_gave_way = True
        return True

    def _prefill_finishes_in_chunk(
        self,
        num_computed_tokens: int,
        num_tokens: int,
        num_runnable_decodes: int = 0,
    ) -> bool:
        """Whether a prompt is short beside the one being prefilled, so it may go
        first: its next chunk ends its prefill, or it has at most a quarter of the
        longest admitted prompt's tokens left. vLLM's scheduler seam calls this for
        every prefill it might hold back or admit."""
        if self._prefill_ends_in_chunk(
            num_computed_tokens, num_tokens, num_runnable_decodes
        ):
            return True
        if not getattr(self, "prefill_yield", False) or not self._spark_pass_open:
            return False
        longest = self._spark_longest_prefill()
        return longest is not None and (
            (num_tokens - num_computed_tokens) * self._PASS_LENGTH_RATIO
            <= longest.num_tokens - longest.num_computed_tokens
        )

    def _prefill_ends_in_chunk(
        self,
        num_computed_tokens: int,
        num_tokens: int,
        num_runnable_decodes: int = 0,
    ) -> bool:
        """Whether a prompt's next chunk ends its prefill."""
        remaining = num_tokens - num_computed_tokens
        if remaining <= 0:
            return True
        threshold = SparkSchedulerMixin._context_aware_chunk_threshold(
            self, num_computed_tokens, num_runnable_decodes
        )
        if threshold <= 0:
            return True
        if getattr(self.scheduler_config, "align_prefill_chunks", False):
            return (
                SparkSchedulerMixin._aligned_prefill_chunk(
                    self, num_computed_tokens, remaining, num_runnable_decodes
                )
                >= remaining
            )
        return remaining <= threshold

    def _spark_prefill_finishes_in_chunk(
        self,
        request: Request,
        num_computed_tokens: int,
        long_prefill_threshold: int,
        token_budget: int,
        num_runnable_decodes: int = 0,
    ) -> bool:
        del long_prefill_threshold
        remaining = request.num_tokens - num_computed_tokens
        if remaining <= 0:
            return True
        if remaining > token_budget:
            return False
        return self._prefill_finishes_in_chunk(
            num_computed_tokens, request.num_tokens, num_runnable_decodes
        )

    def _short_prefill_waiting(
        self,
        now: float,
        scan: int | None = None,
        num_runnable_decodes: int = 0,
    ) -> bool:
        """Whether one of the first ``scan`` waiting requests can be admitted and is
        short beside the prompt being prefilled (after its prefix-cache hit)."""
        from vllm.v1.request import RequestStatus

        if scan is None:
            scan = self._spark_waiting_scan()

        checked = 0
        queues = (
            getattr(self, "skipped_waiting", ()),
            self.waiting,
        )
        for queue in queues:
            for req in queue:
                if checked >= scan:
                    return False
                checked += 1
                if req.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                    continue
                # A prompt that fits in one chunk needs no cache lookup.
                if self._prefill_finishes_in_chunk(
                    req.num_computed_tokens, req.num_tokens, num_runnable_decodes
                ) or self._prefill_finishes_in_chunk(
                    self._spark_waiting_computed_tokens(req),
                    req.num_tokens,
                    num_runnable_decodes,
                ):
                    return True
        return False

    def _spark_short_prefill_waiting(
        self,
        long_prefill_threshold: int,
        token_budget: int,
        yield_now: float = 0.0,
        num_runnable_decodes: int = 0,
    ) -> bool:
        del long_prefill_threshold, token_budget
        return self._short_prefill_waiting(
            yield_now, num_runnable_decodes=num_runnable_decodes
        )

    def _spark_prompt_alone_s(self, tokens: int) -> float:
        """About how long ``tokens`` that are not in the cache take to prefill alone."""
        parallel = getattr(self, "parallel_config", None)
        table = self._PROMPT_ALONE_S.get(getattr(parallel, "world_size", 0))
        if table is None:
            return tokens / self._SHORTEST_FIRST_TOKENS_PER_S
        k = min(max(1, bisect.bisect_left(table, (tokens,))), len(table) - 1)
        (few, short), (many, long) = table[k - 1], table[k]
        return short + (tokens - few) * (long - short) / (many - few)

    def _spark_order_waiting(self, scan: int = 16) -> None:
        """Order the first ``scan`` waiting prompts by when each would finish if
        it had prefilled alone from its arrival.

        Prompts that arrive together go shortest first. A later prompt passes an
        earlier one only while the earlier one could still be prefilling, so no
        prompt can be passed forever. What the cache has does not count: one that goes on
        with a cached conversation is short, however long that is. Requests that hold blocks or wait for
        something keep their places, and priority scheduling keeps its order.
        """
        if (
            getattr(getattr(self, "policy", None), "value", None) != "fcfs"
            or getattr(self, "cache_aware_window", 0)
            or len(self.waiting) < 2
        ):
            return
        from vllm.v1.request import RequestStatus

        def finish(req: Request) -> float:
            left = req.num_tokens - self._spark_waiting_computed_tokens(req)
            return req.arrival_time + self._spark_prompt_alone_s(left)

        head = list(itertools.islice(self.waiting, scan))
        slots = [
            i
            for i, req in enumerate(head)
            if req.status == RequestStatus.WAITING and not req.num_computed_tokens
        ]
        # The sort is stable: equal prompts keep their queue order.
        order = sorted(slots, key=lambda i: finish(head[i]))
        if order == slots:
            return
        reordered = list(head)
        for slot, source in zip(slots, order, strict=True):
            reordered[slot] = head[source]
        self.waiting.remove_requests(head)
        for req in reversed(reordered):
            self.waiting.prepend_request(req)

    def _spark_begin_step_yield(
        self,
        long_prefill_threshold: int,
        token_budget: int,
    ) -> tuple[float, bool, bool, bool, int]:
        """Return (yield_now, interleave_decode_due, short_waiting, yield_long, num_runnable_decodes)."""
        del long_prefill_threshold, token_budget
        num_runnable_decodes = sum(
            1
            for r in self.running
            if not r.is_prefill_chunk and not self._needs_no_more_steps(r)
        )
        if not getattr(self, "prefill_yield", False):
            return 0.0, False, False, False, num_runnable_decodes

        yield_now = time.monotonic()
        passing = self._spark_update_passing()
        if self._last_prefill_step_at is not None:
            wall_dt = max(0.0, yield_now - self._last_prefill_step_at)
            prefill_still_in_flight = (
                self.scheduler_config.async_scheduling
                and self._last_prefill_output_id is not None
            )
            step_stall_s = (
                wall_dt
                if (
                    not prefill_still_in_flight
                    and wall_dt >= self._PREFILL_WALL_CLOCK_MIN_S
                )
                else max(wall_dt, self._last_prefill_step_est_s)
            )
            self._prefill_stall_accum_s += step_stall_s
            self._last_prefill_step_at = None
            self._last_prefill_step_est_s = 0.0
            self._last_prefill_output_id = None
            if self._prefill_stall_accum_s >= self._PREFILL_DECODE_STALL_THRESHOLD_S:
                self._prefill_decode_interleave_remaining = (
                    self._PREFILL_DECODE_INTERLEAVE_STEPS
                )
                self._prefill_stall_accum_s = 0.0

        has_eligible_decode = num_runnable_decodes > 0
        has_inflight_multi_chunk_prefill = bool(self._inflight_prefills) or any(
            r.is_prefill_chunk for r in self.running
        )
        if not has_eligible_decode or not has_inflight_multi_chunk_prefill:
            self._prefill_decode_interleave_remaining = 0
            self._prefill_stall_accum_s = 0.0
            self._last_prefill_output_id = None

        interleave_decode_due = (
            has_eligible_decode
            and has_inflight_multi_chunk_prefill
            and self._prefill_decode_interleave_remaining > 0
        )
        first_decode_due = (
            getattr(self, "sink_rejection", False)
            and any(r.request_id in self._first_decode_due for r in self.running)
        )
        unpaused = getattr(self._pause_state, "name", "UNPAUSED") == "UNPAUSED"
        admission_open = (
            unpaused
            and len(self.running) + self.num_waiting_for_streaming_input
            < self.max_num_running_reqs
        )
        if admission_open:
            self._spark_order_waiting(scan=self._spark_waiting_scan())
        short_waiting = (
            admission_open
            and bool(self.waiting or getattr(self, "skipped_waiting", None))
            and self._short_prefill_waiting(
                yield_now, num_runnable_decodes=num_runnable_decodes
            )
        )
        self._spark_first_decode_due_step = first_decode_due
        yield_long = (
            interleave_decode_due or short_waiting or first_decode_due or passing
        )
        return (
            yield_now,
            interleave_decode_due,
            short_waiting,
            yield_long,
            num_runnable_decodes,
        )

    def _spark_end_long_prefill_wait(self, scheduler_output: SchedulerOutput) -> None:
        """Count the steps a long prompt waits from zero once it has run a chunk.

        vLLM's end-of-step rule does so only for a chunk of at least ``min_tokens``.
        After a smaller one the long prompt would force the next step too, and every
        step after it, and nothing else would run until its prefill ends.
        """
        if not self._prefill_segment_defer_steps:
            return
        min_tokens = self._spark_prefill_segment_min_tokens()
        for req_id, num_toks in scheduler_output.num_scheduled_tokens.items():
            req = self.requests.get(req_id)
            if req is None:
                continue
            computed_before = req.num_computed_tokens - num_toks
            if (
                computed_before < req.num_prompt_tokens
                and req.num_tokens - computed_before >= min_tokens
            ):
                self._prefill_segment_defer_steps = 0
                return

    def _spark_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        self._spark_end_long_prefill_wait(scheduler_output)
        if getattr(scheduler_output, "scheduled_new_reqs", None):
            from spark_ds41.model.ced_cache import tell_decoder_rows

            tell_decoder_rows(self, scheduler_output)
        if self._saved_ends is not None:
            self._saved_ends.after_schedule(scheduler_output, self.requests)
        if not getattr(self, "prefill_yield", False):
            return
        scheduled_prefill_tokens = 0
        max_prefill_computed_before = 0
        has_continuing_prefill_chunk = False
        has_scheduled_decode = False
        long_id, passed_tokens = self._spark_passed
        for req_id, num_toks in scheduler_output.num_scheduled_tokens.items():
            req = self.requests.get(req_id)
            if req is None:
                continue
            prev_computed = req.num_computed_tokens - num_toks
            was_prefill = prev_computed < req.num_prompt_tokens
            self._prefill_yield_since.pop(req_id, None)
            if prev_computed >= req.num_prompt_tokens:
                has_scheduled_decode = True
                self._first_decode_due.discard(req_id)
            else:
                scheduled_prefill_tokens += num_toks
                if req_id == long_id:
                    self._spark_gave_way = False
                else:
                    passed_tokens += num_toks
                if prev_computed > max_prefill_computed_before:
                    max_prefill_computed_before = prev_computed
                if req.is_prefill_chunk:
                    has_continuing_prefill_chunk = True
                elif req.num_output_tokens == 0:
                    # The prompt's last chunk: its next step releases the held
                    # first token.
                    self._first_decode_due.add(req_id)
            del was_prefill
        self._spark_passed = (long_id, passed_tokens if long_id else 0)
        if has_continuing_prefill_chunk and has_scheduled_decode:
            self._last_prefill_step_at = time.monotonic()
            self._last_prefill_step_est_s = self._estimate_prefill_step_s(
                scheduled_prefill_tokens, max_prefill_computed_before
            )
            self._last_prefill_output_id = id(scheduler_output)
        elif has_scheduled_decode and not has_continuing_prefill_chunk:
            if self._prefill_decode_interleave_remaining > 0:
                self._prefill_decode_interleave_remaining -= 1

    def _spark_on_output(self, scheduler_output: SchedulerOutput) -> None:
        if (
            getattr(self, "_last_prefill_output_id", None) is not None
            and self._last_prefill_output_id == id(scheduler_output)
        ):
            self._last_prefill_output_id = None

    def _spark_forget_request(self, request_id: str) -> None:
        if hasattr(self, "_prefill_yield_since"):
            self._prefill_yield_since.pop(request_id, None)
        if hasattr(self, "_first_decode_due"):
            self._first_decode_due.discard(request_id)
        paused = getattr(self, "_paused_prefill", None)
        if paused is not None and paused.req_id == request_id:
            self._paused_prefill = None
            if hasattr(self, "finished_req_ids"):
                self.finished_req_ids.add(request_id)
        if hasattr(self, "_runaway_guard"):
            self._runaway_guard.forget(request_id)
        if self._draft_depth is not None:
            self._draft_depth.forget(request_id)

    def _observe_draft_depth(
        self,
        scheduler_output: "SchedulerOutput",
        model_runner_output: Any,
    ) -> None:
        """Hand each request's accepted drafts to the draft-depth rule."""
        depth = self._draft_depth
        scheduled = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        sampled = getattr(model_runner_output, "sampled_token_ids", None)
        if depth is None or not scheduled or not sampled:
            return
        draft_zero_ids = getattr(scheduler_output, "sink_draft_zero_req_ids", None) or ()
        for req_id, generated in zip(model_runner_output.req_ids, sampled):
            drafts = scheduled.get(req_id)
            if not drafts or not generated:
                continue
            request = self.requests.get(req_id)
            if (
                request is None
                or request.is_finished()
                or request.num_stale_output_tokens > 0
            ):
                continue
            draft_zero = req_id in draft_zero_ids
            # A longer block than the drafter has was copied, and says nothing of it.
            if 0 < len(drafts) - draft_zero <= depth.most:
                depth.observe(
                    req_id,
                    len(generated) - self.num_sampled_tokens_per_step - draft_zero,
                )

    def _observe_runaway_copy_drafts(
        self,
        scheduler_output: "SchedulerOutput",
        model_runner_output: Any,
    ) -> None:
        """Track consecutive full-length copy-draft acceptance per request."""
        guard = getattr(self, "_runaway_guard", None)
        if guard is None or not getattr(self, "copy_drafts", False):
            return
        full_copy_width = int(getattr(self, "num_verification_tokens", 0) or 0)
        num_spec_tokens = int(getattr(self, "num_spec_tokens", 0) or 0)
        if full_copy_width <= num_spec_tokens:
            return

        req_ids = getattr(model_runner_output, "req_ids", None) or ()
        sampled_token_ids = getattr(model_runner_output, "sampled_token_ids", None)
        if not req_ids or not sampled_token_ids:
            return
        req_indices = {req_id: idx for idx, req_id in enumerate(req_ids)}
        scheduled_spec = (
            getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
        )
        sink_rejection = bool(getattr(self, "sink_rejection", False))
        sink_draft_zero_ids = (
            getattr(scheduler_output, "sink_draft_zero_req_ids", None) or ()
        )
        num_sampled = int(getattr(self, "num_sampled_tokens_per_step", 1))

        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            if getattr(request, "num_stale_output_tokens", 0) > 0:
                continue
            req_idx = req_indices.get(req_id)
            if req_idx is None or req_idx >= len(sampled_token_ids):
                continue
            generated = sampled_token_ids[req_idx]
            if not generated:
                continue
            spec_tokens = scheduled_spec.get(req_id)
            if not spec_tokens:
                guard.observe_copy_draft_step(
                    req_id,
                    num_drafter_tokens=0,
                    num_accepted_tokens=0,
                    full_copy_width=full_copy_width,
                )
                continue
            draft_zero = sink_rejection and req_id in sink_draft_zero_ids
            num_drafter_tokens = len(spec_tokens) - int(draft_zero)
            num_committed_spec = max(len(generated) - num_sampled, 0)
            num_accepted = max(num_committed_spec - int(draft_zero), 0)
            guard.observe_copy_draft_step(
                req_id,
                num_drafter_tokens=num_drafter_tokens,
                num_accepted_tokens=num_accepted,
                full_copy_width=full_copy_width,
                # The runner may include a provisional sink token. Mark the
                # start now, but check only the tokens committed by vLLM.
                output_start=request.num_output_tokens,
            )

    def _check_runaway_guard(
        self,
        request: "Request",
        new_token_ids: list[int],
    ) -> bool:
        """Terminate a looping request with ``finish_reason="length"``."""
        guard = getattr(self, "_runaway_guard", None)
        if guard is None:
            return False
        from spark_ds41.scheduler.runaway_guard import (
            is_structured_tool_output_request,
        )

        reason = guard.observe_output_tokens(
            request.request_id,
            new_token_ids,
            in_structured_tool_output=is_structured_tool_output_request(request),
            request=request,
        )
        if reason is None:
            return False

        from vllm.v1.core.sched import scheduler as _sched_mod
        from vllm.v1.request import RequestStatus

        streak = guard.copy_streak(request.request_id)
        _sched_mod.logger.warning(
            "Runaway guard: terminating request %s with finish_reason=length "
            "(reason=%s, output_tokens=%d, copy_draft_streak=%d)",
            request.request_id,
            reason,
            getattr(request, "num_output_tokens", len(new_token_ids)),
            streak,
        )
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        guard.forget(request.request_id)
        return True

    def _spark_batch_slots(self) -> int:
        """The most requests the step can take."""
        return min(
            self.max_num_running_reqs,
            len(self.running)
            + len(self.waiting)
            + len(getattr(self, "skipped_waiting", ())),
        )

    def _spark_fit_draft_block(self, request: Any) -> None:
        """Drop what a long block adds to a request whose batch has since outgrown it,
        so the batch stays within ``decode_rows``."""
        depth = self._draft_depth
        assert depth is not None
        if (
            depth.offered(request.request_id) > depth.short
            and self._spark_batch_slots() > MAX_LONG_REQUESTS
        ):
            depth.shorten(request.request_id)
            sink = int(getattr(self, "sink_rejection", False))
            del request.spec_token_ids[depth.short + sink :]

    def _spark_compute_copy_rows_left(self) -> int:
        if not getattr(self, "copy_drafts", False):
            return 0
        if any(getattr(r, "is_prefill_chunk", False) for r in self.running):
            return 0
        slots = self._spark_batch_slots()
        uniform_rows = (
            slots * (1 + self.num_spec_tokens)
            if self._draft_depth is None
            else decode_rows(slots, self.num_spec_tokens)
        )
        return max(0, getattr(self, "max_decode_rows", uniform_rows) - uniform_rows)

    def _max_decode_new_tokens(self, request: Any) -> int | None:
        if (
            not getattr(self, "enable_adaptive_verification", False)
            or request.is_prefill_chunk
            or getattr(request, "max_tokens", None) is None
            or getattr(request, "num_prompt_tokens", None) is None
        ):
            return None
        min_in_flight = (
            self._min_in_flight_output_tokens(request)
            if request.num_output_placeholders > 0
            and hasattr(self, "_min_in_flight_output_tokens")
            else (1 if request.num_output_placeholders > 0 else 0)
        )
        min_computed_tokens = request.num_computed_tokens - max(
            0, request.num_output_placeholders - min_in_flight
        )
        max_model_tokens = (
            self.max_model_len
            - request.num_computed_tokens
            - self.num_sampled_tokens_per_step
        )
        max_output_tokens = (
            request.num_prompt_tokens
            + request.max_tokens
            - min_computed_tokens
            - (
                0
                if getattr(self, "sink_rejection", False)
                else self.num_sampled_tokens_per_step
            )
        )
        return max(1, min(max_model_tokens, max_output_tokens))

    def _spark_widen_copy_placeholders(self, request: Any, rows_left: int) -> int:
        placeholders = request.spec_token_ids
        drafts = (
            self.num_spec_tokens
            if self._draft_depth is None
            else self._draft_depth.offered(request.request_id)
        )
        base = drafts + int(getattr(self, "sink_rejection", False))
        if (
            request.is_prefill_chunk
            or getattr(request, "force_thinking_end", False)
            or len(placeholders) < base
            or placeholders[-1] != -1
        ):
            return 0
        # The drafter's whole block is what a request that copies nothing reports.
        alloc = getattr(request, "copy_draft_alloc", 0)
        target = (
            min(alloc, self.num_verification_tokens)
            if alloc > self.num_spec_tokens
            else drafts
        )
        max_new_tokens = self._max_decode_new_tokens(request)
        if max_new_tokens is not None:
            target = min(target, max(0, max_new_tokens - 1))
        extra = max(0, min(target - drafts, rows_left))
        want = base + extra
        if len(placeholders) != want:
            request.spec_token_ids = [-1] * want
        return extra

    _widen_copy_placeholders = _spark_widen_copy_placeholders

    def _observe_sink_event(
        self, request: Request, event: Any, sink_stats: "SinkStats"
    ) -> None:
        """Counts one request's sink event of this step and logs it."""
        from spark_ds41.sampling.sink import SinkRow
        from vllm.logger import init_logger
        from vllm.v1.metrics.stats import RequestSinkMetrics

        sink_stats.observe(event)
        if request.sink_metrics is None:
            request.sink_metrics = RequestSinkMetrics()
        request.sink_metrics.observe(event)
        first = request.num_output_tokens
        if not (getattr(self, "sink_rejection", False) and event.row0 == SinkRow.DRAFT_ZERO):
            first -= 1
        cut_note = (
            f", cut at row {event.cut_row}" if getattr(event, "cut_row", -1) >= 0 else ""
        )
        from vllm.v1.core.sched import scheduler as _sched_mod

        _sched_mod.logger.info(
            "Sink: request %s, next output position %d: %s row %s, %d drafter "
            "row(s) flagged%s, value %g at output position %d (row %d)",
            request.request_id,
            request.num_output_tokens,
            event.row0.label,
            event.outcome.name.lower(),
            event.num_drafter_flags,
            cut_note,
            event.value,
            first + event.value_row,
            event.value_row,
        )

    def _sink_logprobs(
        self,
        request: Request,
        logprobs: "LogprobsLists",
        req_index: int,
        generated_token_ids: list[int],
        draft_zero: bool,
        sink_event: Any,
    ) -> "LogprobsLists":
        """One logprobs row per generated token. Draft zero's is the row kept
        from the step that sampled it, also when its row is done again."""
        from spark_ds41.sampling.sink import SinkOutcome
        from vllm.v1.outputs import LogprobsLists

        kept = request.sink_provisional_logprobs
        if sink_event is not None and sink_event.outcome == SinkOutcome.REJECTED:
            assert kept is not None, request.request_id
            return kept
        draft_zero = draft_zero and len(generated_token_ids) > 1
        step = logprobs.slice_request(req_index, len(generated_token_ids) - draft_zero)
        if not draft_zero:
            return step
        assert kept is not None, request.request_id
        return concat_logprobs(kept, step)

    def _hold_sink_provisional(
        self, request: Request, token_id: int, logprobs: "LogprobsLists | None"
    ) -> None:
        """Holds the step's last sampled token back as the request's
        provisional token: its next step verifies it as draft zero."""
        request.sink_provisional = token_id
        request.sink_provisional_logprobs = logprobs
        # Synchronous scheduling: the drafter's tokens follow it
        # (update_draft_token_ids).
        request.spec_token_ids = [token_id]

    @staticmethod
    def _drop_sink_provisional(request: Request) -> None:
        request.sink_provisional = None
        request.sink_provisional_logprobs = None
        request.sink_draft_zero = False
        request.sink_released = False

    def _commit_released_sink_token(self, request: Request, drop: bool) -> None:
        """A preempted request keeps the provisional token its client already has:
        it is committed here, and the step still in flight, whose output starts
        with it, does not commit it again (with ``drop``, that output is dropped)."""
        token = request.sink_provisional
        if not request.sink_released or token is None:
            return
        request.append_output_token_ids(token)
        self.structured_output_manager.accept_tokens(request, [token])
        request.sink_provisional = None
        request.sink_released = request.num_in_flight_tokens > 0 and not drop
        if not request.sink_released:
            request.sink_provisional_logprobs = None

    def _evict_corrupted_request_caches(self, request: Request) -> None:
        """Evict every prefix-cached GPU block, saved prompt end, and NVMe
        offload slab associated with a numerically faulted request so retries
        recompute from scratch instead of reusing corrupted KV state."""
        evicted_block_ids: set[int] = set()
        kv_mgr = getattr(self, "kv_cache_manager", None)
        coord = getattr(kv_mgr, "coordinator", None)
        if coord is not None:
            from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

            req_hashes = tuple(getattr(request, "block_hashes", ()) or ())
            for gid, single_mgr in enumerate(
                getattr(coord, "single_type_managers", ()) or ()
            ):
                pool = getattr(single_mgr, "block_pool", None)
                sealed = getattr(single_mgr, "_sealed", None)
                retained = getattr(single_mgr, "_req_retained_blocks", None)
                if isinstance(retained, dict):
                    retained.pop(request.request_id, None)
                req_blocks = (getattr(single_mgr, "req_to_blocks", None) or {}).get(
                    request.request_id, ()
                )
                for blk in req_blocks:
                    if getattr(blk, "is_null", True):
                        continue
                    evicted_block_ids.add(blk.block_id)
                    if pool is not None:
                        pool._maybe_evict_cached_block(blk)
                    if isinstance(sealed, dict):
                        sealed.pop(blk.block_id, None)
                cache_map = getattr(pool, "cached_block_hash_to_block", None)
                if pool is not None and req_hashes and cache_map is not None:
                    for bhash in req_hashes:
                        hkey = make_block_hash_with_group_id(bhash, gid)
                        while (blk := cache_map.get_one_block(hkey)) is not None:
                            evicted_block_ids.add(blk.block_id)
                            if not pool._maybe_evict_cached_block(blk):
                                break
                            if isinstance(sealed, dict):
                                sealed.pop(blk.block_id, None)

        saved_ends = getattr(self, "_saved_ends", None)
        if saved_ends is not None:
            saved_ends.forget_request_blocks(request, evicted_block_ids)

        connector = getattr(self, "connector", None)
        # Evict any offloaded or in-flight NVMe slabs for this request's prefix.
        if connector is not None:
            from spark_ds41.kv_offload.connector import (
                evict_request_from_offload_connector,
            )

            evict_request_from_offload_connector(connector, request)

    def _quarantine_corrupted_sink_outputs(
        self,
        scheduler_output: "SchedulerOutput",
        model_runner_output: Any,
    ) -> None:
        """Isolate any request whose active step rows reported
        ``SinkOutcome.CORRUPTED`` (NaN/Inf hidden states or runaway residual
        overflow) so its tokens and KV blocks are never committed, its cached
        prefix blocks and NVMe slabs are dropped, and only the corrupted
        request terminates with ``FINISHED_ERROR``."""
        sink_events = getattr(model_runner_output, "sink_events", None)
        if not sink_events:
            return
        from spark_ds41.sampling.sink import SinkOutcome

        corrupted_ids = [
            req_id
            for req_id, ev in sink_events.items()
            if getattr(ev, "outcome", None) == SinkOutcome.CORRUPTED
        ]
        if not corrupted_ids:
            return

        from uuid import uuid4

        from vllm.outputs import RequestError
        from vllm.v1.core.sched import scheduler as _sched_mod
        from spark_ds41.sampling.sink import SinkRow

        req_indices = {
            req_id: idx
            for idx, req_id in enumerate(
                getattr(model_runner_output, "req_ids", ()) or ()
            )
        }
        sampled_copied = False
        events_copied = False
        quarantined: set[str] = set()
        for req_id in corrupted_ids:
            ev = sink_events[req_id]
            if not events_copied:
                sink_events = dict(sink_events)
                model_runner_output.sink_events = sink_events
                events_copied = True
            sink_events.pop(req_id, None)

            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            # Ignore outputs belonging to a stale preempted flight.
            if getattr(request, "num_stale_output_tokens", 0) > 0:
                continue
            if req_id not in scheduler_output.num_scheduled_tokens:
                continue

            req_idx = req_indices.get(req_id)
            sampled = getattr(model_runner_output, "sampled_token_ids", None)
            if sampled is not None and req_idx is not None and req_idx < len(sampled):
                if not sampled_copied:
                    sampled = list(sampled)
                    model_runner_output.sampled_token_ids = sampled
                    sampled_copied = True
                sampled[req_idx] = []

            # A fault on the final prefill step suppresses the first token.
            # The scheduler must see no partial prompt scores for that step.
            quarantined.add(req_id)
            request.sink_prompt_logprobs = None
            request.sink_prompt_token_id_logprobs = None
            self._drop_sink_provisional(request)
            self._evict_corrupted_request_caches(request)
            # Generate correlation data only for a live fault. Never embed a
            # caller-supplied request ID, a prompt or a token in the response.
            incident = uuid4().hex[:16]
            row0 = getattr(ev, "row0", None)
            phase = (
                "prefill" if row0 == SinkRow.PROMPT
                else "decode" if row0 == SinkRow.DRAFT_ZERO
                else "generation"
            )
            position = request.num_output_tokens
            scheduled = scheduler_output.num_scheduled_tokens[req_id]
            _sched_mod.logger.error(
                "Sink: request %s, next output position %d: numerical corruption "
                "(NaN/Inf or runaway residual %g at row %d); terminating request. "
                "incident=%s phase=%s row0=%s scheduled_tokens=%d "
                "prompt_tokens=%s batch_requests=%d",
                request.request_id,
                position,
                ev.value,
                ev.value_row,
                incident,
                phase,
                getattr(row0, "label", row0),
                scheduled,
                getattr(request, "num_prompt_tokens", None),
                len(req_indices),
            )
            # The scheduler sends these as EngineCoreOutput.error, typed
            # RequestError: a plain string fails the API server's decoder and
            # takes every request down with it.
            self.grammar_compile_error_reqs[req_id] = RequestError(
                code="numerical_corruption",
                message=(
                    f"Numerical corruption (NaN/Inf or runaway residual {ev.value:g} "
                    f"at row {ev.value_row}) during {phase}. This request was stopped "
                    f"at output position {position} (zero-based). "
                    f"Include incident={incident} and scheduled_tokens={scheduled} "
                    "in the error report."
                ),
            )
        for field in ("prompt_logprobs_dict", "prompt_token_id_logprobs_dict"):
            scores = getattr(model_runner_output, field, None)
            if scores and not quarantined.isdisjoint(scores):
                # The worker may still own the original dictionaries.
                setattr(model_runner_output, field, {
                    key: value for key, value in scores.items() if key not in quarantined
                })
        if events_copied and not model_runner_output.sink_events:
            model_runner_output.sink_events = None
