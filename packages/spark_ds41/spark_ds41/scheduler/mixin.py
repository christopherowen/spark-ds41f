"""Spark scheduler helpers: prefill_yield=short (deep-context chunk stepping,
elapsed-stall K=2 decode interleave, short-probe admission, first-decode-due),
max_parallel_prefills, continues_prefill for late admission, copy-draft
placeholder widening, and attention-sink provisional draft-zero helpers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.metrics.stats import SinkStats
    from vllm.v1.outputs import LogprobsLists
    from vllm.v1.request import Request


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
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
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

    def _spark_init_scheduler(self) -> None:
        from spark_ds41 import install_sparse_grammar_output_wire
        from spark_ds41.cluster_features import configure_cluster_features
        from spark_ds41.model.ced_cache import install_prefix_restore
        from spark_ds41.sampling.sink import SinkConfig

        configure_cluster_features(getattr(self, "vllm_config", None))
        install_sparse_grammar_output_wire()
        install_prefix_restore(self)
        self.sink_config = SinkConfig.for_model(self.vllm_config)
        self.sink_rejection: bool = bool(
            self.sink_config is not None and self.sink_config.rejection
        )
        if self.sink_rejection and self.num_sampled_tokens_per_step != 1:
            raise ValueError(
                "Sink rejection holds back the token each step samples; "
                "diffusion models sample none."
            )
        spec_cfg = getattr(self.vllm_config, "speculative_config", None)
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
        from spark_ds41.scheduler.runaway_guard import RunawayGuard

        self._runaway_guard = RunawayGuard()

    @property
    def late_admission_on_continuing_prefill(self) -> bool:
        """When prefill_yield is active, wait for VLLM_LATE_ADMISSION_LAYER on
        continuing prompt chunks too so newly arrived short prompts preempt the
        next chunk instead of sitting behind two locked-in chunks."""
        return bool(getattr(self, "prefill_yield", False))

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
        base_threshold = int(
            getattr(self.scheduler_config, "long_prefill_token_threshold", 0) or 0
        )
        if (
            base_threshold <= SparkSchedulerMixin._DEEP_CONTEXT_CHUNK_GRID
            or num_runnable_decodes <= 0
            or not getattr(self, "prefill_yield", False)
            or num_computed_tokens < SparkSchedulerMixin._DEEP_CONTEXT_THRESHOLD_TOKENS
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
        if threshold <= 0:
            return num_new_tokens
        return min(num_new_tokens, threshold - num_computed_tokens % threshold)

    def _spark_context_aware_chunk_threshold(
        self,
        request: Request,
        base_threshold: int,
        num_runnable_decodes: int,
    ) -> int:
        if (
            base_threshold <= SparkSchedulerMixin._DEEP_CONTEXT_CHUNK_GRID
            or num_runnable_decodes <= 0
            or not getattr(self, "prefill_yield", False)
            or request.num_computed_tokens
            < SparkSchedulerMixin._DEEP_CONTEXT_THRESHOLD_TOKENS
        ):
            return base_threshold
        if (
            request.num_computed_tokens
            >= SparkSchedulerMixin._ULTRA_DEEP_CONTEXT_THRESHOLD_TOKENS
        ):
            return min(base_threshold, SparkSchedulerMixin._ULTRA_DEEP_CONTEXT_CHUNK_TIER)
        return min(base_threshold, SparkSchedulerMixin._DEEP_CONTEXT_CHUNK_TIER)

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

    def _prefill_finishes_in_chunk(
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
        scan: int = 16,
        num_runnable_decodes: int = 0,
    ) -> bool:
        """Whether one of the first ``scan`` waiting requests can be admitted and
        prefills within one chunk (after its prefix-cache hit)."""
        from vllm.v1.request import RequestStatus

        lookup = getattr(self, "connector", None) is None and (
            getattr(getattr(self, "kv_cache_manager", None), "boundary_checkpoints", None)
            is None
        )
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
                computed = req.num_computed_tokens
                if computed == 0 and lookup and hasattr(self, "kv_cache_manager"):
                    computed = self.kv_cache_manager.get_computed_blocks(req)[1]
                if self._prefill_finishes_in_chunk(
                    computed, req.num_tokens, num_runnable_decodes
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
        short_waiting = (
            admission_open
            and bool(self.waiting or getattr(self, "skipped_waiting", None))
            and self._short_prefill_waiting(
                yield_now, num_runnable_decodes=num_runnable_decodes
            )
        )
        self._spark_first_decode_due_step = first_decode_due
        yield_long = interleave_decode_due or short_waiting or first_decode_due
        return (
            yield_now,
            interleave_decode_due,
            short_waiting,
            yield_long,
            num_runnable_decodes,
        )

    def _spark_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        if not getattr(self, "prefill_yield", False):
            return
        scheduled_prefill_tokens = 0
        max_prefill_computed_before = 0
        has_continuing_prefill_chunk = False
        has_scheduled_decode = False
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
                if prev_computed > max_prefill_computed_before:
                    max_prefill_computed_before = prev_computed
                if req.is_prefill_chunk:
                    has_continuing_prefill_chunk = True
                elif req.num_output_tokens == 0:
                    # The prompt's last chunk: its next step releases the held
                    # first token.
                    self._first_decode_due.add(req_id)
            del was_prefill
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
        if hasattr(self, "_runaway_guard"):
            self._runaway_guard.forget(request_id)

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

    def _spark_compute_copy_rows_left(self) -> int:
        if not getattr(self, "copy_drafts", False):
            return 0
        if any(getattr(r, "is_prefill_chunk", False) for r in self.running):
            return 0
        slots = min(
            self.max_num_running_reqs,
            len(self.running)
            + len(self.waiting)
            + len(getattr(self, "skipped_waiting", ())),
        )
        uniform_rows = slots * (1 + self.num_spec_tokens)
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
        base = self.num_spec_tokens + int(getattr(self, "sink_rejection", False))
        if (
            request.is_prefill_chunk
            or getattr(request, "force_thinking_end", False)
            or len(placeholders) < base
            or placeholders[-1] != -1
        ):
            return 0
        alloc = getattr(request, "copy_draft_alloc", 0)
        target = min(max(alloc, self.num_spec_tokens), self.num_verification_tokens)
        max_new_tokens = self._max_decode_new_tokens(request)
        if max_new_tokens is not None:
            target = min(target, max(0, max_new_tokens - 1))
        extra = max(0, min(target - self.num_spec_tokens, rows_left))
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
        from the step that sampled it; a rejected draft zero's replacement
        takes that row with its own token, logprob and rank in the same
        distribution."""
        from spark_ds41.sampling.sink import SinkOutcome
        from vllm.v1.outputs import LogprobsLists

        kept = request.sink_provisional_logprobs
        if sink_event is not None and sink_event.outcome == SinkOutcome.REJECTED:
            assert kept is not None and sink_event.recovered_logprob is not None, (
                request.request_id
            )
            token_ids = kept.logprob_token_ids.copy()
            values = kept.logprobs.copy()
            token_ids[0, 0] = generated_token_ids[0]
            values[0, 0] = sink_event.recovered_logprob
            ranks = np.array([sink_event.recovered_rank])
            return LogprobsLists(token_ids, values, ranks, None)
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

    def _quarantine_corrupted_sink_outputs(
        self,
        scheduler_output: "SchedulerOutput",
        model_runner_output: Any,
    ) -> None:
        """Isolate any request whose active step rows reported
        ``SinkOutcome.CORRUPTED`` (NaN/Inf hidden states or runaway residual
        overflow) so its tokens and KV blocks are never committed and only the
        corrupted request terminates with ``FINISHED_ERROR``."""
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
