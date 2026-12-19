# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention-sink detection and rejection: configuration and host-side events.

A generated token can become an attention sink: from a middle layer on, one
channel of its residual (DeepSeek V4.1 Flash: its BOS sink channel) runs away by
orders of magnitude and the row's next-token distribution turns into
document-start noise. The forward pass is the model's own, so the remedy is a
decoding policy. The detector reads that column of the pre-norm residual at
every sampled row (spark_ds41.sampling.gpu_sink). Attention-sink detection and
draft-zero rejection are off by default; they can be enabled per cluster via
``additional_config["sink"]`` or ``VLLM_SINK_REJECTION=1``.

With rejection on, the last token a step samples is not committed when it is
sampled: it is the request's provisional token, and the scheduler schedules it
as draft zero of the request's next step, ahead of the drafter's tokens. It then
goes through the speculative-decoding machinery like any draft: its KV slot is
rolled back if it is rejected, the prefix cache and the grammar only see it once
it is committed, and the frontend only receives it then. The verifier accepts
draft zero unless its own row (the row whose input it is) is sunk; a sunk draft
zero is rejected and replaced by the next alternate of the draw that produced
it. A sunk drafter token (row j >= 1) cuts the verification at that draft.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import vllm.envs as envs

from spark_ds41.cluster_features import get_sink_feature_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Fields of a request's per-step sink event, as the worker encodes them.
NUM_SINK_EVENT_FIELDS = 6


# Residual magnitude (~800x above DeepSeek V4.1's 125,440 BOS sink ceiling)
# indicating runaway numerical divergence rather than an ordinary attention sink.
RUNAWAY_RESIDUAL_THRESHOLD: float = 1.0e8


class SinkOutcome(IntEnum):
    """What happened at a request's row 0 (the row whose input is the step's
    first token: draft zero of a decoding request, the last prompt token of a
    request finishing its prefill)."""

    NONE = 0
    # Row 0 was sunk and nothing was replaced: the detector runs without
    # rejection, or the row's input is a prompt token.
    FLAGGED = 1
    # Draft zero was sunk and replaced by its next alternate.
    REJECTED = 2
    # Draft zero was sunk past its alternates and committed as it is.
    FALLTHROUGH = 3
    # An evaluated row produced non-finite (NaN/Inf) hidden states or runaway
    # residual overflow (>= RUNAWAY_RESIDUAL_THRESHOLD): terminate only this
    # request (FINISHED_ERROR) so concurrent requests and the engine survive.
    CORRUPTED = 4


class SinkRow(IntEnum):
    """Where a flagged row sits; the counters record flags per kind."""

    # Row 0 of a decoding request: its input is draft zero, the token the
    # request's previous step sampled.
    DRAFT_ZERO = 0
    # A row whose input is a drafter token (row j >= 1).
    DRAFTER = 1
    # Row 0 of a request finishing its prefill: its input is a prompt token.
    PROMPT = 2

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class SinkChannel:
    """A model's sink channel: the residual column that runs away when a
    sampled token turns into an attention sink, and the ``|value|`` above
    which a sampled row counts as sunk."""

    column: int
    threshold: float


# Calibrated sink channels by architecture. Attention-sink detection and
# draft-zero rejection are off by default; when explicitly enabled via
# ``additional_config["sink"]`` or ``VLLM_SINK_REJECTION=1``, models in this
# table supply their calibrated column and threshold unless overridden.
SINK_CHANNELS: dict[str, SinkChannel] = {
    # DeepSeek V4.1 Flash (measured on the 1017 checkpoint): column 2455 is its
    # BOS sink channel. Sunk rows carry 108,032 to 125,440 there on DeepSeek's
    # reference and 116,736 to 118,784 served; ordinary text peaked at 62,720
    # (number tokens) over a 358,785-token survey. 85,000 is the geometric
    # midpoint (experiments/2026-10-19-sink-rejection-v2 in spark-ds41f).
    "DeepseekV41ForCausalLM": SinkChannel(column=2455, threshold=85_000.0),
}


@dataclass(frozen=True)
class SinkConfig:
    """The detector's column and threshold, and the rejection policy's switch."""

    # Column of the pre-norm residual watched at every sampled row.
    column: int
    # |residual[column]| above which the row is sunk unconditionally.
    threshold: float
    # Hold the last sampled token as draft zero and reject it when sunk (the
    # fix); off counts only and leaves decoding as it is.
    rejection: bool
    # Alternates kept per provisional token: the rejections a position may take.
    max_retries: int
    # Optional secondary band: when both are set, a row with
    # low_threshold < |residual[column]| <= threshold is also flagged if its
    # post-norm hidden state has cosine similarity >= bos_cos_threshold with
    # the model's position-0 BOS post-norm hidden state.
    low_threshold: float | None = None
    bos_cos_threshold: float | None = None

    @classmethod
    def for_model(cls, vllm_config: VllmConfig) -> SinkConfig | None:
        """The settings for the served model, or None when the detector is off.

        Off by default for all models. Enable per cluster through
        ``vllm_config.additional_config["sink"]`` (``{"enabled": True, ...}``)
        or ``VLLM_SINK_REJECTION=1``, using calibrated numbers from
        ``SINK_CHANNELS`` unless ``column`` / ``threshold`` (or
        ``VLLM_SINK_DETECTOR_COLUMN`` / ``_THRESHOLD``) override them; with
        rejection off, an explicit column or ``{"enabled": True, "rejection": False}``
        runs the detector alone. ``{"enabled": False}`` forces the detector off.

        Raises:
            ValueError: enabled/rejection on without a column (a model with no
                entry), or no threshold for the column.
        """
        sink_feat = get_sink_feature_config(vllm_config)
        if sink_feat.enabled is False:
            return None
        architecture = vllm_config.model_config.architecture
        channel = SINK_CHANNELS.get(architecture)
        if sink_feat.rejection is not None:
            rejection = sink_feat.rejection
        elif sink_feat.enabled is True:
            rejection = True
        elif envs.VLLM_SINK_REJECTION is not None:
            rejection = bool(envs.VLLM_SINK_REJECTION)
        else:
            rejection = False

        column = (
            sink_feat.column
            if sink_feat.column is not None
            else envs.VLLM_SINK_DETECTOR_COLUMN
        )
        if column is None:
            if not rejection and sink_feat.enabled is not True:
                return None
            if channel is None:
                raise ValueError(
                    f"VLLM_SINK_REJECTION: {architecture} has no sink channel "
                    "(spark_ds41.sampling.sink.SINK_CHANNELS); set "
                    "VLLM_SINK_DETECTOR_COLUMN and VLLM_SINK_DETECTOR_THRESHOLD."
                )
            column = channel.column
        if column < 0:
            raise ValueError("VLLM_SINK_DETECTOR_COLUMN must not be negative.")

        threshold = (
            sink_feat.threshold
            if sink_feat.threshold is not None
            else envs.VLLM_SINK_DETECTOR_THRESHOLD
        )
        if threshold is None:
            if channel is None:
                raise ValueError(
                    f"VLLM_SINK_DETECTOR_COLUMN: {architecture} has no sink "
                    "channel, so set VLLM_SINK_DETECTOR_THRESHOLD too."
                )
            threshold = channel.threshold
        if threshold <= 0:
            raise ValueError("VLLM_SINK_DETECTOR_THRESHOLD must be positive.")

        max_retries = (
            sink_feat.max_retries
            if sink_feat.max_retries is not None
            else envs.VLLM_SINK_REJECTION_MAX_RETRIES
        )
        if rejection and max_retries < 1:
            raise ValueError("VLLM_SINK_REJECTION_MAX_RETRIES must be at least 1.")

        low_threshold = sink_feat.low_threshold
        bos_cos_threshold = sink_feat.bos_cos_threshold
        if (low_threshold is None) != (bos_cos_threshold is None):
            raise ValueError(
                "sink.low_threshold and sink.bos_cos_threshold must be set together."
            )
        if low_threshold is not None:
            assert bos_cos_threshold is not None
            if low_threshold <= 0 or low_threshold >= threshold:
                raise ValueError(
                    f"sink.low_threshold ({low_threshold}) must satisfy "
                    f"0 < low_threshold < threshold ({threshold})."
                )
            if not (0.0 < bos_cos_threshold <= 1.0):
                raise ValueError(
                    f"sink.bos_cos_threshold ({bos_cos_threshold}) must be in (0, 1]."
                )

        return cls(
            column=column,
            threshold=threshold,
            rejection=rejection,
            max_retries=max_retries,
            low_threshold=low_threshold,
            bos_cos_threshold=bos_cos_threshold,
        )

    @property
    def has_secondary_gate(self) -> bool:
        """Whether the secondary (low_threshold, bos_cos_threshold) gate is active."""
        return (
            self.low_threshold is not None and self.bos_cos_threshold is not None
        )

    @property
    def num_alternates(self) -> int:
        """Alternates kept per provisional token (0: none needed)."""
        return self.max_retries if self.rejection else 0


@dataclass(frozen=True)
class SinkEvent:
    """One request's sink event of one step (host form of the worker's
    ``[num_reqs, NUM_SINK_EVENT_FIELDS]`` record)."""

    outcome: SinkOutcome
    # The kind of row 0: DRAFT_ZERO for a decoding request, PROMPT otherwise.
    row0: SinkRow
    # Flagged drafter rows among the rows whose inputs were committed or cut.
    num_drafter_flags: int
    # Rejection on: the drafter row at which the verification was cut, or -1.
    cut_row: int
    # Draft zero rejected: the logprob and rank of its replacement in the
    # distribution that produced the replaced token (None without logprobs).
    recovered_logprob: float | None = None
    recovered_rank: int | None = None
    # The largest |residual[column]| among the flagged rows, and its row in
    # the request's step (0: the step's first input; -1: none).
    value: int = 0
    value_row: int = -1

    @property
    def flagged_row0(self) -> bool:
        return self.outcome != SinkOutcome.NONE

    @property
    def num_flagged_rows(self) -> int:
        return int(self.flagged_row0) + self.num_drafter_flags


def events_to_dict(
    events: list[list[int]],
    req_ids: list[str],
    recovered_logprobs: list[float] | None = None,
    recovered_ranks: list[int] | None = None,
) -> dict[str, SinkEvent] | None:
    """The host form: request id -> event, for the requests with one."""
    result: dict[str, SinkEvent] = {}
    for i, (req_id, fields) in enumerate(zip(req_ids, events)):
        outcome, row0, num_drafter_flags, cut_row, value, value_row = fields
        if outcome == SinkOutcome.NONE and num_drafter_flags == 0:
            continue
        rejected = outcome == SinkOutcome.REJECTED
        result[req_id] = SinkEvent(
            outcome=SinkOutcome(outcome),
            row0=SinkRow(row0),
            num_drafter_flags=int(num_drafter_flags),
            cut_row=int(cut_row),
            value=int(value),
            value_row=int(value_row),
            recovered_logprob=(
                float(recovered_logprobs[i])
                if rejected and recovered_logprobs is not None
                else None
            ),
            recovered_rank=(
                int(recovered_ranks[i])
                if rejected and recovered_ranks is not None
                else None
            ),
        )
    return result or None
