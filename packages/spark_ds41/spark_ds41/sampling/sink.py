# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention-sink detection and rejection: configuration and host-side events.

A generated token can become an attention sink: from a middle layer on, one
channel of its residual (DeepSeek V4.1 Flash: its BOS sink channel) runs away by
orders of magnitude and the row's next-token distribution turns into
document-start noise. The forward pass is the model's own, so the remedy is a
decoding policy. The detector reads that column of the pre-norm residual at
every sampled row (spark_ds41.sampling.gpu_sink), for every model in
``SINK_CONFIGS``.

A sunk row's token is right; what the row samples is not. So the token stays and
its row goes through again, once, with the routers of the target layers kept off
the experts that write the BOS sink channel (``sink_experts``). Every other
row runs DeepSeek's arithmetic unchanged, so the output differs from DeepSeek's
only where a row of its own was sunk.

The last token a step samples is the request's provisional token: the frontend
receives it at once, and the scheduler schedules it as draft zero of the
request's next step, ahead of the drafter's tokens. It then goes through the
speculative-decoding machinery like any draft: its KV slot is rolled back if its
row goes through again, and the prefix cache and the grammar only see it once it
is committed. A sunk drafter token (row j >= 1) that was accepted ends the step
there and becomes the provisional token, whose row the next step does again.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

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
    # Row 0 was sunk and nothing was replaced: the row's input is a prompt token.
    FLAGGED = 1
    # Draft zero was sunk: its row goes through again, off the sink experts.
    REJECTED = 2
    # Draft zero was sunk again after that: what its row sampled stands.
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
class SinkConfig:
    """The residual column that runs away when a sampled token turns into an
    attention sink, and when a sampled row counts as sunk."""

    # Column of the pre-norm residual watched at every sampled row.
    column: int
    # |residual[column]| above which a row may be sunk. Without bos_cos_threshold it is.
    threshold: float
    # Alternates kept per provisional token: the rejections a position may take.
    max_retries: int = 3
    # Such a row is sunk if its post-norm hidden state has at least this cosine
    # similarity with the model's own of the BOS at position 0: it then predicts what
    # the BOS predicts, whatever the column's size.
    bos_cos_threshold: float | None = None
    # The BOS's id. The row of a BOS inside a text is like the BOS because it is one: it
    # runs as in a prompt.
    bos_token_id: int = 0

    @classmethod
    def for_model(cls, vllm_config: VllmConfig) -> SinkConfig | None:
        """The served model's calibrated values, or None for a model without any."""
        model = getattr(vllm_config.model_config, "model", None)
        if model in (
            "gpt2",
            "openai-community/gpt2",
            "facebook/opt-125m",
            "Qwen/Qwen3-0.6B",
        ):
            return None
        return SINK_CONFIGS.get(vllm_config.model_config.architecture)

    @property
    def compares_with_bos(self) -> bool:
        """Whether the similarity with the BOS decides."""
        return self.bos_cos_threshold is not None

    @property
    def num_alternates(self) -> int:
        """Alternates kept per provisional token."""
        return self.max_retries


# DeepSeek-V4.1-Flash-1214's sink experts by target layer: those its BOS uses in
# layers 15 to 31 that write column 2455 at least twice as strongly as the layer's
# median expert, and 18:147, without which short greetings stayed broken
# (experiments/2026-12-27-bos-expert-block).
SINK_EXPERTS_1214: dict[int, tuple[int, ...]] = {
    15: (70, 355),
    16: (3,),
    18: (147,),
    20: (180,),
    21: (320,),
    22: (121,),
    23: (268,),
    24: (339,),
    25: (244,),
    26: (170,),
    27: (223,),
    28: (7,),
    29: (18, 243),
    31: (370,),
}


def sink_experts(vllm_config: VllmConfig, layer: int) -> tuple[int, ...] | None:
    """The experts a sunk row of this target layer is kept off when it goes through
    again. Expert numbers belong to one checkpoint, so any other has none."""
    model = str(getattr(vllm_config.model_config, "model", ""))
    if SinkConfig.for_model(vllm_config) is None or "V4.1-Flash-1214" not in model:
        return None
    return SINK_EXPERTS_1214.get(layer)


# Calibrated sink channels by architecture.
SINK_CONFIGS: dict[str, SinkConfig] = {
    # DeepSeek V4.1 Flash (measured on the 1017 checkpoint): column 2455 is its
    # BOS sink channel. Sunk rows carry 108,032 to 125,440 there on DeepSeek's
    # reference and 116,736 to 118,784 served; ordinary text peaked at 62,720
    # (number tokens) over a 358,785-token survey
    # (experiments/2026-10-19-sink-rejection-v2 in spark-ds41f).
    "DeepseekV41ForCausalLM": SinkConfig(
        column=2455,
        # Sunk rows have shown 17,920 to 98,816 here, and 0.87 to 0.99 in similarity;
        # ordinary ones up to 64,256, and at most 0.17
        # (experiments/2026-12-27-bos-expert-block).
        threshold=5_000.0,
        bos_cos_threshold=0.7,
    ),
}


@dataclass(frozen=True)
class SinkEvent:
    """One request's sink event of one step (host form of the worker's
    ``[num_reqs, NUM_SINK_EVENT_FIELDS]`` record)."""

    outcome: SinkOutcome
    # The kind of row 0: DRAFT_ZERO for a decoding request, PROMPT otherwise.
    row0: SinkRow
    # 1 if an accepted drafter token's own row was sunk.
    num_drafter_flags: int
    # The row of that token, which ends the step and goes through again, or -1.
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
