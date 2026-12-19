# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The attention-sink detector and draft-zero rejection on the V2 model runner
(the policy: spark_ds41.sampling.sink).

Each step the detector flags the sampled rows whose watched residual column is
sunk. With rejection on, a flagged row 0 rejects draft zero and takes the next
alternate of the draw that produced it: the same scores (the logits, plus the
same Gumbel noise for random rows) in descending order after the sampled token,
i.e. sampling without replacement. A flagged drafter row cuts the verification:
its draft is masked in the row before, and restored after the verification.
Everything stays on the device; each rank counts the rows it flagged and logs
the counts without a synchronization. That count covers every step the rank
executes, including steps whose output the scheduler then discards (the step in
flight when a request finishes or is aborted, stale output after a preemption);
``vllm:sink_*`` counts the flags in committed outputs, so the log reads at least
the metric.
"""

from dataclasses import dataclass

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from spark_ds41.sampling.sink import NUM_SINK_EVENT_FIELDS, SinkConfig, SinkRow

logger = init_logger(__name__)

# Vocabulary block of the candidates kernel; each block contributes
# max_retries + 1 candidates to the merge.
_CANDIDATE_BLOCK_SIZE = 1024
# Poll rank-local sink counters on host every N steps instead of every step.
_COUNTS_LOG_INTERVAL = 64


@dataclass
class SinkCut:
    """The logits the cut overwrote, for the restore."""

    logits: torch.Tensor
    saved: torch.Tensor
    cols: torch.Tensor
    flags: torch.Tensor
    drafts: torch.Tensor
    cu_num_logits: torch.Tensor

    def restore(self) -> None:
        from spark_ds41.sampling import tilelang_sampling

        tilelang_sampling.sink_restore(
            self.logits,
            self.saved,
            self.cols,
            self.flags,
            self.drafts,
            self.cu_num_logits,
        )


@dataclass
class SinkAlternates:
    """The next candidates of each request's last draw: [num_reqs, max_retries]
    tokens (-1 past the possible ones), with logprobs and ranks when the batch
    returns logprobs (``[num_reqs, max_retries]`` each, the ranks possibly a view
    of alternate-major storage)."""

    tokens: torch.Tensor
    logprobs: torch.Tensor | None = None
    ranks: torch.Tensor | None = None


@dataclass
class SinkStepOutput:
    """The policy's results for the host. ``tokens`` / ``num_tokens`` replace
    the sampled tokens with rejection on: draft zero first for a decoding
    request, or the alternate that replaced it."""

    # [num_reqs, NUM_SINK_EVENT_FIELDS] int32
    events: torch.Tensor
    tokens: torch.Tensor | None = None
    num_tokens: torch.Tensor | None = None
    recovered_logprobs: torch.Tensor | None = None
    recovered_ranks: torch.Tensor | None = None


class SinkSampler:
    """The detector's flags, the drafter-row cut, the alternates of each draw
    and the draft-zero policy, with their per-slot state."""

    def __init__(
        self,
        config: SinkConfig,
        max_num_reqs: int,
        hidden_size: int,
        vocab_size: int,
        num_speculative_steps: int,
        device: torch.device,
        use_fp64_gumbel: bool,
    ):
        if use_fp64_gumbel:
            raise ValueError(
                "use_fp64_gumbel: the V2 runner's TileLang sampler draws in FP32 only"
            )
        if config.column >= hidden_size:
            raise ValueError(
                f"sink detector column {config.column} is outside the hidden "
                f"size {hidden_size}"
            )
        self.config = config
        self.rejection = config.rejection
        self.max_num_reqs = max_num_reqs
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_speculative_steps = num_speculative_steps
        self.device = device
        self.use_fp64_gumbel = use_fp64_gumbel
        self.num_alternates = config.num_alternates
        # Candidates per block (or per rank): the sampled token and the
        # alternates after it.
        self.num_candidates = self.num_alternates + 1
        num_state = max(self.num_alternates, 1)
        self.alternates = torch.full(
            (max_num_reqs, num_state), -1, dtype=torch.int64, device=device
        )
        self.alternate_logprobs = torch.zeros(
            (max_num_reqs, num_state), dtype=torch.float32, device=device
        )
        self.alternate_ranks = torch.zeros(
            (max_num_reqs, num_state), dtype=torch.int64, device=device
        )
        self.tries = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # Normalize string / indexless devices ("cuda") to the allocated tensor's
        # concrete torch.device so ring device-equality checks never miss.
        self.device = self.tries.device
        # Rows this rank flagged since startup, per SinkRow.
        self.counts = torch.zeros(len(SinkRow), dtype=torch.int64, device=device)
        self._counts_host = torch.zeros(
            len(SinkRow), dtype=torch.int64, pin_memory=True
        )
        self._counts_event: torch.cuda.Event | None = None
        self._counts_step = 0
        self._counts_pending = False
        self._logged_counts = (0,) * len(SinkRow)
        # Set during the startup warmup (end_warmup clears it).
        self.warming = False
        # Each logits row's largest |column| of the last flags() call.
        self.row_values: torch.Tensor | None = None
        # Secondary-gate BOS cosine similarity for rows above low_threshold.
        self.row_cos: torch.Tensor | None = None
        self._ring_size = 8
        self._flags_ring_idx = 0
        self._apply_ring_idx = 0
        max_logits = max(1, max_num_reqs * (max(num_speculative_steps, 1) + 2))
        self._flags_ring = torch.empty(
            (self._ring_size, max_logits), dtype=torch.int8, device=device
        )
        self._values_ring = torch.empty(
            (self._ring_size, max_logits), dtype=torch.float32, device=device
        )
        self._cut_cols_ring = torch.empty(
            (self._ring_size, max_logits), dtype=torch.int32, device=device
        )
        self._cos_ring = torch.empty(
            (self._ring_size, max_logits), dtype=torch.float32, device=device
        )
        self._events_ring = torch.empty(
            (self._ring_size, max(1, max_num_reqs), NUM_SINK_EVENT_FIELDS),
            dtype=torch.int32,
            device=device,
        )
        self._tokens_rings: dict[int, torch.Tensor] = {}
        if self.rejection:
            for cols in dict.fromkeys((2, max(num_speculative_steps, 1) + 2)):
                self._tokens_rings[cols] = torch.empty(
                    (self._ring_size, max(1, max_num_reqs), cols),
                    dtype=torch.int64,
                    device=device,
                )
            self._num_tokens_ring: torch.Tensor | None = torch.empty(
                (self._ring_size, max(1, max_num_reqs)),
                dtype=torch.int32,
                device=device,
            )
        else:
            self._num_tokens_ring = None

    def flags(
        self,
        columns: torch.Tensor,
        logits_indices: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_reqs: int,
        dead_cut: torch.Tensor | None,
        *,
        sample_hidden_states: torch.Tensor | None = None,
        bos_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One int8 flag per logits row: some residual stream has
        ``|residual[token, column]| > threshold``, or (when the secondary BOS
        cosine gate is configured) ``low_threshold < |residual| <= threshold``
        and ``cos(sample_hidden_states[row], bos_hidden) >= bos_cos_threshold``.
        Rows past a request's live drafts (``dead_cut``) are never flagged."""
        from spark_ds41.sampling import tilelang_sampling

        num_logits = int(logits_indices.shape[0])
        out_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        out_cos: torch.Tensor | None = None
        if num_logits <= self._flags_ring.shape[1] and columns.device == self.device:
            slot = (self._flags_ring_idx + 1) % self._ring_size
            self._flags_ring_idx = slot
            out_pair = (
                self._flags_ring[slot, :num_logits],
                self._values_ring[slot, :num_logits],
            )
            out_cos = self._cos_ring[slot, :num_logits]
        flags, self.row_values = tilelang_sampling.sink_flags(
            columns,
            logits_indices,
            cu_num_logits,
            num_reqs,
            dead_cut,
            self.config.threshold,
            out=out_pair,
        )
        if (
            self.config.has_secondary_gate
            and sample_hidden_states is not None
            and bos_hidden is not None
        ):
            assert self.config.low_threshold is not None
            assert self.config.bos_cos_threshold is not None
            self.row_cos = tilelang_sampling.sink_secondary_flags(
                sample_hidden_states,
                bos_hidden,
                self.row_values,
                cu_num_logits,
                num_reqs,
                dead_cut,
                flags,
                self.config.low_threshold,
                self.config.bos_cos_threshold,
                out_cos=out_cos,
            )
        else:
            self.row_cos = None
        return flags

    def flags_and_cut_cols(
        self,
        columns: torch.Tensor,
        logits_indices: torch.Tensor,
        drafts: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_reqs: int,
        dead_cut: torch.Tensor | None,
        vocab_start: int = 0,
        vocab_cols: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused ``flags()`` + ``cut_cols()`` in one TileLang launch."""
        from spark_ds41.sampling import tilelang_sampling

        num_logits = int(logits_indices.shape[0])
        out_triple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if num_logits <= self._flags_ring.shape[1] and columns.device == self.device:
            slot = (self._flags_ring_idx + 1) % self._ring_size
            self._flags_ring_idx = slot
            out_triple = (
                self._flags_ring[slot, :num_logits],
                self._values_ring[slot, :num_logits],
                self._cut_cols_ring[slot, :num_logits],
            )
        limit = self.vocab_size if vocab_cols is None else vocab_cols
        flags, self.row_values, cut_cols = tilelang_sampling.sink_flags_and_cut_cols(
            columns,
            logits_indices,
            drafts,
            cu_num_logits,
            num_reqs,
            dead_cut,
            self.config.threshold,
            vocab_start,
            limit,
            out=out_triple,
        )
        return flags, cut_cols

    def cut(
        self,
        logits: torch.Tensor,
        flags: torch.Tensor,
        drafts: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_reqs: int,
        vocab_start: int = 0,
        vocab_cols: int | None = None,
    ) -> SinkCut:
        """Masks, in place, the draft of every flagged drafter row in the row
        before it, which verifies it. ``logits`` may be this rank's vocabulary
        shard (columns from ``vocab_start``); a draft outside it is left
        alone."""
        from spark_ds41.sampling import tilelang_sampling

        num_cols = logits.shape[1]
        # Row r + 1 holds a draft of row r's request unless it starts one.
        saved, cols = tilelang_sampling.sink_cut(
            logits,
            flags,
            drafts,
            cu_num_logits,
            num_reqs,
            vocab_start,
            num_cols if vocab_cols is None else vocab_cols,
        )
        return SinkCut(logits, saved, cols, flags, drafts, cu_num_logits)

    def cut_cols(
        self,
        flags: torch.Tensor,
        drafts: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_reqs: int,
        vocab_start: int = 0,
        vocab_cols: int | None = None,
    ) -> torch.Tensor:
        """Per-row local column index masked to ``-inf`` on this vocabulary
        shard (``-1`` where no draft is cut on this shard)."""
        from spark_ds41.sampling import tilelang_sampling

        limit = self.vocab_size if vocab_cols is None else vocab_cols
        return tilelang_sampling.sink_cut_cols(
            flags,
            drafts,
            cu_num_logits,
            num_reqs,
            vocab_start,
            limit,
        )

    def alternates_of(
        self,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_sampled: torch.Tensor,
        sampled: torch.Tensor,
        drafts: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        mask_rejected_draft: bool,
        dead_cut: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The next ``max_retries`` candidates of each request's last draw
        from the full-vocabulary scores it was drawn from (after sampling
        parameters, with the cut applied). ``dead_cut``: verification ended each
        request's block at its dead-row cut, so a draw at the cut was the bonus,
        which masked no draft."""
        from spark_ds41.sampling import tilelang_sampling

        values, indices = tilelang_sampling.sink_candidates(
            logits,
            min(logits.shape[1], self.vocab_size),
            cu_num_logits,
            num_sampled,
            sampled,
            drafts,
            idx_mapping,
            temperature,
            seeds,
            pos,
            self.num_candidates,
            mask_rejected_draft,
            dead_cut,
        )
        return tilelang_sampling.sink_merge(
            values, indices, sampled, num_sampled, self.num_alternates
        )

    def alternates_of_greedy_shards(
        self,
        local_logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_sampled: torch.Tensor,
        sampled: torch.Tensor,
        vocab_start: int,
        vocab_cols: int,
        tp_size: int,
    ) -> torch.Tensor:
        """``alternates_of`` for an all-greedy step verified from vocabulary
        shards: each rank's top candidates of the last sampled rows, gathered
        (as ``(value, index)`` floats, exact for any vocabulary index) and
        merged identically on every rank."""
        from spark_ds41.sampling import tilelang_sampling

        packed = tilelang_sampling.sink_shard_top(
            local_logits,
            cu_num_logits,
            num_sampled,
            vocab_start,
            vocab_cols,
            self.num_candidates,
        )
        if tp_size > 1:
            packed = tensor_model_parallel_all_gather(packed, dim=-1)
        return tilelang_sampling.sink_merge(
            packed,
            None,
            sampled,
            num_sampled,
            self.num_alternates,
            self.num_candidates,
        )

    def alternates_of_sampled_shards(
        self,
        local_logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_sampled: torch.Tensor,
        sampled: torch.Tensor,
        drafts: torch.Tensor | None,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        vocab_start: int,
        vocab_cols: int,
        tp_size: int,
        apply_temperature: bool,
        mask_rejected_draft: bool,
        dead_cut: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``alternates_of`` for a sampled/mixed step verified from vocabulary
        shards: each rank's top ``num_candidates`` Gumbel/greedy candidates of
        the last sampled row, gathered in one 16-byte-aligned collective and
        merged identically on every rank."""
        from spark_ds41.sampling import tilelang_sampling

        packed = tilelang_sampling.sink_shard_candidates(
            local_logits=local_logits,
            vocab_cols=vocab_cols,
            vocab_start=vocab_start,
            cu_num_logits=cu_num_logits,
            num_sampled=num_sampled,
            sampled=sampled,
            drafts=drafts,
            idx_mapping=idx_mapping,
            temperature=temperature,
            seeds=seeds,
            pos=pos,
            num_candidates=self.num_candidates,
            mask_rejected_draft=mask_rejected_draft,
            apply_temperature=apply_temperature,
            dead_cut=dead_cut,
        )
        if tp_size > 1:
            packed = tensor_model_parallel_all_gather(packed, dim=-1)
        return tilelang_sampling.sink_merge(
            packed,
            None,
            sampled,
            num_sampled,
            self.num_alternates,
            self.num_candidates,
        )

    def alternates_of_greedy_top_candidates(
        self,
        row_topk: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_sampled: torch.Tensor,
        sampled: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        """``alternates_of_greedy_shards`` from per-row top-``num_candidates``
        shard projections (``[num_logits, 2 * num_candidates * tp_size]`` FP32
        already gathered in Collective #1, or legacy ungathered
        ``[num_logits, 2 * num_candidates]`` FP32)."""
        from spark_ds41.sampling import tilelang_sampling

        if row_topk.shape[-1] == 2 * self.num_candidates * tp_size:
            return tilelang_sampling.sink_merge_rows(
                row_topk,
                cu_num_logits,
                sampled,
                num_sampled,
                self.num_alternates,
                self.num_candidates,
            )
        packed = tilelang_sampling.sink_select_top_rows(
            row_topk,
            cu_num_logits,
            num_sampled,
            self.num_candidates,
        )
        if tp_size > 1:
            packed = tensor_model_parallel_all_gather(packed, dim=-1)
        return tilelang_sampling.sink_merge(
            packed,
            None,
            sampled,
            num_sampled,
            self.num_alternates,
            self.num_candidates,
        )

    def alternate_logprobs_of(
        self,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_sampled: torch.Tensor,
        alternates: torch.Tensor,
        logits_mode: bool,
    ) -> SinkAlternates:
        """The logprob and rank of each alternate in the distribution of the
        row that drew it, as the sampled token's are computed for logprobs
        (``compute_topk_scores`` of each alternate, the bits it gives): one launch
        copies the rows densely and clamps the alternates (``sink_rows``), one
        log-softmax launch scores every alternate of a row (with ``logits_mode``,
        the copy takes their logits instead), and the rank kernel ranks one
        alternate a launch, into its own row of alternate-major ranks."""
        from spark_ds41.sampling import tilelang_sampling
        from spark_ds41.sampling.tilelang_logprob import (
            token_ranks,
            topk_log_softmax,
        )

        num_reqs = alternates.shape[0]
        num_alternates = self.num_alternates
        if alternates.shape[1] != num_alternates:
            raise ValueError(
                f"{alternates.shape[1]} alternates a request, not {num_alternates}"
            )
        logprobs = torch.empty(
            (num_reqs, num_alternates), dtype=torch.float32, device=self.device
        )
        ranks = torch.empty(
            (num_alternates, num_reqs), dtype=torch.int64, device=self.device
        )
        if num_reqs and num_alternates:
            rows, tokens, tokens_by_alt = tilelang_sampling.sink_rows(
                logits, cu_num_logits, num_sampled, alternates, logprobs, logits_mode
            )
            if not logits_mode:
                topk_log_softmax(rows, tokens, logprobs)
            for i in range(num_alternates):
                token_ranks(rows, tokens_by_alt[i], ranks[i])
        return SinkAlternates(alternates, logprobs, ranks.t())

    supports_fused_quarantine = True

    def apply(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        decoding: torch.Tensor,
        flags: torch.Tensor,
        drafts: torch.Tensor,
        alternates: SinkAlternates | None,
        total_len: torch.Tensor,
        bin_counts: torch.Tensor,
        values: torch.Tensor | None = None,
        *,
        sample_hidden_states: torch.Tensor | None = None,
        columns: torch.Tensor | None = None,
        logits_indices: torch.Tensor | None = None,
        runaway_threshold: float = 1.0e8,
    ) -> SinkStepOutput:
        """The draft-zero policy, the alternates' bookkeeping and the step's
        events. With rejection on, updates ``sampled``, ``num_sampled`` and
        ``num_rejected`` in place for the requests whose draft zero it
        rejects, and takes draft zero out of their request state."""
        num_reqs, sampled_width = sampled.shape
        if values is None:
            values = self.row_values
        if values is None:
            values = torch.zeros(flags.shape, dtype=torch.float32, device=self.device)
        use_ring = (
            sampled.device == self.device
            and num_reqs <= self._events_ring.shape[1]
            and (not self.rejection or sampled_width + 1 <= 64)
        )
        if use_ring:
            slot = (self._apply_ring_idx + 1) % self._ring_size
            self._apply_ring_idx = slot
            events = self._events_ring[slot, :num_reqs]
        else:
            slot = 0
            events = torch.empty(
                (num_reqs, NUM_SINK_EVENT_FIELDS), dtype=torch.int32, device=self.device
            )
        logprobs = alternates is not None and alternates.logprobs is not None
        out = SinkStepOutput(events)
        if self.rejection:
            assert alternates is not None
            if use_ring and self._num_tokens_ring is not None:
                cols = sampled_width + 1
                tok_ring = self._tokens_rings.get(cols)
                if tok_ring is None:
                    tok_ring = torch.empty(
                        (self._ring_size, self._events_ring.shape[1], cols),
                        dtype=torch.int64,
                        device=self.device,
                    )
                    self._tokens_rings[cols] = tok_ring
                out.tokens = tok_ring[slot, :num_reqs]
                out.num_tokens = self._num_tokens_ring[slot, :num_reqs]
            else:
                out.tokens = torch.empty(
                    (num_reqs, sampled_width + 1), dtype=torch.int64, device=self.device
                )
                out.num_tokens = torch.empty(
                    num_reqs, dtype=torch.int32, device=self.device
                )
            if logprobs:
                # The policy writes every request's: 0 where nothing was recovered.
                out.recovered_logprobs = torch.empty(
                    num_reqs, dtype=torch.float32, device=self.device
                )
                out.recovered_ranks = torch.empty(
                    num_reqs, dtype=torch.int64, device=self.device
                )
        new_tokens = alternates.tokens if alternates is not None else self.alternates
        from spark_ds41.sampling import tilelang_sampling

        if sample_hidden_states is not None:
            tilelang_sampling.sink_policy_with_quarantine(
                sampled,
                num_sampled,
                num_rejected,
                out.tokens if out.tokens is not None else sampled,
                out.num_tokens if out.num_tokens is not None else num_sampled,
                events,
                out.recovered_logprobs if logprobs else self.alternate_logprobs,
                out.recovered_ranks if logprobs else self.alternate_ranks,
                cu_num_logits,
                idx_mapping,
                decoding,
                flags,
                values,
                drafts,
                new_tokens,
                alternates.logprobs if logprobs else self.alternate_logprobs,
                alternates.ranks if logprobs else self.alternate_ranks,
                self.alternates,
                self.alternate_logprobs,
                self.alternate_ranks,
                self.tries,
                total_len,
                bin_counts,
                self.counts,
                self.num_alternates,
                self.rejection,
                logprobs,
                NUM_SINK_EVENT_FIELDS,
                sample_hidden_states,
                columns,
                logits_indices,
                runaway_threshold=runaway_threshold,
            )
            return out
        tilelang_sampling.sink_policy(
            sampled,
            num_sampled,
            num_rejected,
            out.tokens if out.tokens is not None else sampled,
            out.num_tokens if out.num_tokens is not None else num_sampled,
            events,
            out.recovered_logprobs if logprobs else self.alternate_logprobs,
            out.recovered_ranks if logprobs else self.alternate_ranks,
            cu_num_logits,
            idx_mapping,
            decoding,
            flags,
            values,
            drafts,
            new_tokens,
            alternates.logprobs if logprobs else self.alternate_logprobs,
            alternates.ranks if logprobs else self.alternate_ranks,
            self.alternates,
            self.alternate_logprobs,
            self.alternate_ranks,
            self.tries,
            total_len,
            bin_counts,
            self.counts,
            self.num_alternates,
            self.rejection,
            logprobs,
            NUM_SINK_EVENT_FIELDS,
        )
        return out

    def end_warmup(self) -> None:
        """Forget the rows the startup warmup flagged, and log from now on. Its
        synthetic inputs hold token 0, DeepSeek V4.1's BOS, the sink token
        itself, which the detector rightly flags."""
        self.warming = False
        self.counts.zero_()
        self._counts_event = None
        self._counts_step = 0
        self._counts_pending = False
        self._logged_counts = (0,) * len(SinkRow)

    def log_counts(self, rank: int) -> None:
        """Logs this rank's flagged-row counts when they changed, except during
        the startup warmup. Throttled to every ``_COUNTS_LOG_INTERVAL`` steps
        so steady-state decode incurs zero CUDA event/D2H overhead on the
        non-sampling steps."""
        if self.warming:
            return
        event = self._counts_event
        if self._counts_pending and event is not None and event.query():
            self._counts_pending = False
            counts = tuple(int(c) for c in self._counts_host.tolist())
            if counts != self._logged_counts:
                self._logged_counts = counts
                logger.info(
                    "Sink detector, rank %d: %d flagged rows in executed steps "
                    "(draft zero %d, drafter %d, prompt %d; vllm:sink_* counts "
                    "committed outputs only)",
                    rank,
                    sum(counts),
                    *counts,
                )
        step = self._counts_step
        self._counts_step = step + 1
        if self._counts_pending or (step % _COUNTS_LOG_INTERVAL) != 0:
            return
        if event is None:
            event = self._counts_event = torch.cuda.Event()
        self._counts_host.copy_(self.counts, non_blocking=True)
        event.record()
        self._counts_pending = True

    def register_warmups(
        self,
        *,
        logits: tuple[tuple[torch.dtype, int], ...],
        processed_logits_strides: tuple[int, ...],
        sampled_widths: tuple[int, ...],
        bin_counts_stride: int,
        vocab_size: int,
        logits_mode: bool = False,
        hidden_dtypes: tuple[torch.dtype, ...] | None = None,
    ) -> None:
        """Declare the kernels a step launches: the policy for each sampled
        width, and the alternates of the raw and processed target logits
        (``(dtype, row stride)``; the TileLang kernels take any stride), with
        their logprobs as ``logits_mode`` (the logprobs mode is a logits mode)
        computes them."""
        from spark_ds41.sampling import tilelang_sampling
        from spark_ds41.sampling.tilelang_logprob import (
            register_log_softmax,
            register_ranks,
        )

        logits_dtypes = [dtype for dtype, _ in logits]
        logits_strides = list(logits)
        if processed_logits_strides:
            logits_dtypes.append(torch.float32)
            logits_strides.extend(
                (torch.float32, stride) for stride in processed_logits_strides
            )
        # alternate_logprobs_of ranks and scores the alternates in dense copies of
        # their rows, vocab_size apart whatever the logits' (padded) row stride.
        dense = [(dtype, vocab_size) for dtype in dict.fromkeys(logits_dtypes)]
        register_ranks(dense, vocab_size)
        if self.rejection and not logits_mode:
            register_log_softmax(dense)
        tilelang_sampling.declare(
            lambda: tilelang_sampling.sink_calls(
                logits_dtypes=logits_dtypes,
                sampled_widths=sampled_widths,
                num_alternates=self.num_alternates,
                rejection=self.rejection,
                num_event_fields=NUM_SINK_EVENT_FIELDS,
                logits_mode=logits_mode,
                logits_strides=logits_strides,
                hidden_dtypes=hidden_dtypes,
            )
        )
