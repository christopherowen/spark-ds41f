# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Server-side runaway generation guard for the Spark scheduler.

Stops a single looping request with ``finish_reason="length"``
(``RequestStatus.FINISHED_LENGTH_CAPPED``) before it can pin a decode slot
until its context limit.

A request is stopped only for repeating itself without a single token of
difference: its output must end in one block of any length ``p >= 1`` repeated
at least ``RUNAWAY_MIN_CYCLES`` consecutive times, covering at least:

- the stretch copied during ``RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS``
  consecutive full-width copy-draft steps (~3,100 tokens),
- ``RUNAWAY_TOOL_LOOP_TOKENS`` tokens inside a DSML or structured tool call, or
- ``RUNAWAY_TEXT_LOOP_TOKENS`` tokens in ordinary text.

Rows that share most of their text but differ in an ID, name, or value (such as
SQL seed rows, JSON fixtures, or HTML tables), long files copied or edited from
the prompt, and files written twice are never exact three-cycle loops and finish
cleanly.
"""

from __future__ import annotations

from array import array
from collections.abc import Collection, Sequence
import functools
import json
from typing import Any

# Consecutive verification steps accepting 100% of full-width copy drafts
# before checking whether the copied output is an exact >=3-cycle loop (or
# stopping directly when the caller provides no output buffer).
RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS: int = 100

# Tokens an exact >=3-cycle loop must cover inside a tool call.
RUNAWAY_TOOL_LOOP_TOKENS: int = 8192

# Tokens an exact >=3-cycle loop must cover outside tool calls when not driven
# by unbroken full-width copy-draft acceptance.
RUNAWAY_TEXT_LOOP_TOKENS: int = 16384

# Minimum consecutive identical copies of the repeating block (so a file asked
# for twice in one answer is never stopped).
RUNAWAY_MIN_CYCLES: int = 3

# Minimum tokens between periodic cycle checks; above 32x this, checks space out
# by 1/32 of output length so total guard work stays O(N) over a 1M-token answer.
RUNAWAY_CHECK_INTERVAL_TOKENS: int = 512

# DeepSeek V4.1 genuine DSML atom token ID ("｜DSML｜") marking entry into a
# DSML tool-call block when the scheduler operates on token IDs without a
# tokenizer.
DEEPSEEK_V41_DSML_ATOM_TOKEN_ID: int = 128825

DEFAULT_TOOL_MARKER_TOKEN_IDS: frozenset[int] = frozenset(
    {DEEPSEEK_V41_DSML_ATOM_TOKEN_ID}
)

_TOKEN_BYTES = array("i").itemsize

_DSML_ATOM_TEXT = "｜DSML｜"
_DSML_STRUCTURAL_TAG_STYLES = frozenset({"deepseek_v4_1_xml"})
_REQUIRED_TOOL_SCHEMA_TOP_KEYS = frozenset(
    {"type", "minItems", "maxItems", "items", "$defs"}
)


def _format_contains_dsml_tool(node: Any) -> bool:
    if isinstance(node, dict):
        if node.get("style") in _DSML_STRUCTURAL_TAG_STYLES:
            return True
        for key in ("value", "begin", "end"):
            val = node.get(key)
            if isinstance(val, str) and _DSML_ATOM_TEXT in val:
                return True
        for val in node.values():
            if isinstance(val, (dict, list)) and _format_contains_dsml_tool(val):
                return True
        return False
    if isinstance(node, list):
        return any(_format_contains_dsml_tool(item) for item in node)
    return False


def _is_tool_structural_tag_dict(obj: Any) -> bool:
    if not isinstance(obj, dict) or obj.get("type") != "structural_tag":
        return False
    fmt = obj.get("format")
    if not isinstance(fmt, dict):
        return False
    fmt_type = fmt.get("type")
    if fmt_type == "or":
        return False
    if fmt_type not in ("sequence", "tags_with_separator", "triggered_tags", "tag"):
        return False
    return _format_contains_dsml_tool(fmt)


@functools.lru_cache(maxsize=256)
def _is_tool_structural_tag_json(raw: str) -> bool:
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return False
    return _is_tool_structural_tag_dict(obj)


def _is_required_tool_json_schema_dict(schema: Any) -> bool:
    """Match vLLM's ``get_json_schema_from_tools("required", ...)`` envelope."""
    if not isinstance(schema, dict):
        return False
    if not set(schema.keys()).issubset(_REQUIRED_TOOL_SCHEMA_TOP_KEYS):
        return False
    if schema.get("type") != "array" or schema.get("minItems") != 1:
        return False
    items = schema.get("items")
    if (
        not isinstance(items, dict)
        or set(items.keys()) != {"type", "anyOf"}
        or items.get("type") != "object"
    ):
        return False
    branches = items.get("anyOf")
    if not isinstance(branches, list) or not branches:
        return False
    for branch in branches:
        if not isinstance(branch, dict):
            return False
        if branch.get("required") != ["name", "parameters"]:
            return False
        props = branch.get("properties")
        if not isinstance(props, dict) or set(props.keys()) != {"name", "parameters"}:
            return False
        name_schema = props["name"]
        if not isinstance(name_schema, dict) or name_schema.get("type") != "string":
            return False
        enum_vals = name_schema.get("enum")
        if (
            not isinstance(enum_vals, list)
            or len(enum_vals) != 1
            or not isinstance(enum_vals[0], str)
        ):
            return False
    return True


@functools.lru_cache(maxsize=256)
def _is_required_tool_json_schema_json(raw: str) -> bool:
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return False
    return _is_required_tool_json_schema_dict(obj)


def is_structured_tool_output_params(params: Any) -> bool:
    """Return True only when ``StructuredOutputsParams`` constrains a tool call."""
    if params is None:
        return False
    structural_tag = getattr(params, "structural_tag", None)
    if structural_tag is not None:
        if isinstance(structural_tag, str):
            return _is_tool_structural_tag_json(structural_tag)
        return _is_tool_structural_tag_dict(structural_tag)
    json_schema = getattr(params, "json", None)
    if json_schema is not None:
        if isinstance(json_schema, str):
            return _is_required_tool_json_schema_json(json_schema)
        return _is_required_tool_json_schema_dict(json_schema)
    return False


def is_structured_tool_output_request(request: Any) -> bool:
    """Return True only while ``request`` is constrained to tool-call output."""
    if not getattr(request, "use_structured_output", False):
        return False
    structured_req = getattr(request, "structured_output_request", None)
    if structured_req is None:
        return False
    if getattr(structured_req, "reasoning_ended", None) is False:
        return False
    return is_structured_tool_output_params(getattr(structured_req, "params", None))


def _match_length(data: bytes, shift: int) -> int:
    """Bytes, in whole tokens, over which ``data`` equals itself ``shift`` later."""
    at, end, step = 0, len(data) - shift, 4096
    while at < end and data[at : at + step] == data[at + shift : at + shift + step]:
        at += step
    while (
        at < end
        and data[at : at + _TOKEN_BYTES] == data[at + shift : at + shift + _TOKEN_BYTES]
    ):
        at += _TOKEN_BYTES
    return min(at, end)


def _is_exact_cycle(newest_first: bytes, span: int) -> bool:
    """Whether the output ends in one block repeated at least 3 times over ``span``.

    ``newest_first`` holds the output as signed int32, newest token first. A
    block of ``p`` tokens must repeat seamlessly across ``max(span,
    RUNAWAY_MIN_CYCLES * p)`` trailing tokens.
    """
    if span <= 0:
        return False
    size = len(newest_first)
    span_bytes = span * _TOKEN_BYTES
    if size < max(span_bytes, RUNAWAY_MIN_CYCLES * _TOKEN_BYTES):
        return False
    known = max(
        _TOKEN_BYTES,
        span_bytes - (span_bytes // RUNAWAY_MIN_CYCLES // _TOKEN_BYTES) * _TOKEN_BYTES,
    )
    start = _TOKEN_BYTES
    while True:
        shift = newest_first.find(newest_first[:known], start)
        if shift < 0 or max(span_bytes, RUNAWAY_MIN_CYCLES * shift) > size:
            return False
        if shift % _TOKEN_BYTES:
            start = shift + 1
            continue
        match = _match_length(newest_first, shift)
        if shift + match >= max(span_bytes, RUNAWAY_MIN_CYCLES * shift):
            return True
        start = max(shift, match) + _TOKEN_BYTES
        known = max(known, shift + match + _TOKEN_BYTES)


class _RequestRunawayState:
    __slots__ = (
        "full_copy_streak",
        "copy_start",
        "copy_check_due",
        "in_tool",
        "output",
        "next_check",
        "tripped_reason",
    )

    def __init__(self, next_check: int) -> None:
        self.full_copy_streak: int = 0
        self.copy_start: int | None = None
        self.copy_check_due: bool = False
        self.in_tool: bool = False
        self.output: array[int] = array("i")
        self.next_check: int = next_check
        self.tripped_reason: str | None = None


class RunawayGuard:
    """Per-request guard against output that repeats an exact cycle."""

    def __init__(
        self,
        *,
        max_consecutive_copy_steps: int = RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS,
        tool_loop_tokens: int = RUNAWAY_TOOL_LOOP_TOKENS,
        text_loop_tokens: int = RUNAWAY_TEXT_LOOP_TOKENS,
        tool_marker_token_ids: Collection[int] = DEFAULT_TOOL_MARKER_TOKEN_IDS,
    ) -> None:
        if max_consecutive_copy_steps <= 0:
            raise ValueError("max_consecutive_copy_steps must be positive")
        if not RUNAWAY_MIN_CYCLES <= tool_loop_tokens <= text_loop_tokens:
            raise ValueError(
                "tool_loop_tokens must hold the minimum cycles and not exceed "
                "text_loop_tokens"
            )
        self.max_consecutive_copy_steps = max_consecutive_copy_steps
        self.tool_loop_tokens = tool_loop_tokens
        self.text_loop_tokens = text_loop_tokens
        self.tool_marker_token_ids: frozenset[int] = frozenset(tool_marker_token_ids)
        self._states: dict[str, _RequestRunawayState] = {}

    def _state_for(self, request_id: str) -> _RequestRunawayState:
        state = self._states.get(request_id)
        if state is None:
            state = _RequestRunawayState(self.tool_loop_tokens)
            self._states[request_id] = state
        return state

    def observe_copy_draft_step(
        self,
        request_id: str,
        *,
        num_drafter_tokens: int,
        num_accepted_tokens: int,
        full_copy_width: int,
        output_start: int | None = None,
    ) -> str | None:
        """Record one decode verification step for full-width copy-draft streaks.

        Direct callers without ``output_start`` trip after
        ``max_consecutive_copy_steps``. When ``output_start`` is provided, every
        multiple of ``max_consecutive_copy_steps`` schedules an exact-cycle
        check in ``observe_output_tokens`` over the copied window.
        """
        state = self._states.get(request_id)
        if state is not None and state.tripped_reason is not None:
            return state.tripped_reason
        if full_copy_width <= 0:
            return None
        if (
            num_drafter_tokens < full_copy_width
            or num_accepted_tokens != num_drafter_tokens
        ):
            if state is not None:
                state.full_copy_streak = 0
                state.copy_start = None
                state.copy_check_due = False
            return None
        if state is None:
            state = self._state_for(request_id)
        if state.full_copy_streak == 0 or state.copy_start is None:
            state.copy_start = output_start
        state.full_copy_streak += 1
        if output_start is None:
            if state.full_copy_streak >= self.max_consecutive_copy_steps:
                state.tripped_reason = "copy_draft_lock_in"
        elif state.full_copy_streak % self.max_consecutive_copy_steps == 0:
            state.copy_check_due = True
        return state.tripped_reason

    def observe_output_tokens(
        self,
        request_id: str,
        new_token_ids: Sequence[int],
        *,
        in_structured_tool_output: bool = False,
        request: Any | None = None,
    ) -> str | None:
        """Check committed output tokens for an exact >=3-cycle loop when due."""
        state = self._states.get(request_id)
        if state is not None and state.tripped_reason is not None:
            return state.tripped_reason

        committed = getattr(request, "output_token_ids", None)
        if committed is not None:
            size = len(committed)
            if state is None:
                if (
                    size < self.tool_loop_tokens
                    and not in_structured_tool_output
                    and not any(tok in self.tool_marker_token_ids for tok in new_token_ids)
                ):
                    return None
                state = self._state_for(request_id)
            if (
                not state.copy_check_due
                and size < state.next_check
                and not in_structured_tool_output
                and not any(tok in self.tool_marker_token_ids for tok in new_token_ids)
            ):
                return None
            if size < len(state.output):
                del state.output[:]
            fresh = array("i", committed[len(state.output) :])
        else:
            if not new_token_ids and (state is None or not state.copy_check_due):
                return None
            if state is None:
                state = self._state_for(request_id)
            fresh = array("i", new_token_ids)

        state.output.extend(fresh)
        if (
            not state.in_tool
            and (
                in_structured_tool_output
                or any(marker in fresh for marker in self.tool_marker_token_ids)
            )
        ):
            state.in_tool = True

        size = len(state.output)
        reversed_bytes: bytes | None = None

        if state.copy_check_due:
            state.copy_check_due = False
            start = state.copy_start if state.copy_start is not None else 0
            copied_span = max(self.max_consecutive_copy_steps, size - start)
            state.copy_start = size
            reversed_bytes = state.output[::-1].tobytes()
            if _is_exact_cycle(reversed_bytes, copied_span):
                state.tripped_reason = "copy_draft_lock_in"
                return state.tripped_reason

        if size < state.next_check:
            return None
        state.next_check = size + max(RUNAWAY_CHECK_INTERVAL_TOKENS, size // 32)
        if reversed_bytes is None:
            reversed_bytes = state.output[::-1].tobytes()
        span = self.tool_loop_tokens if state.in_tool else self.text_loop_tokens
        if _is_exact_cycle(reversed_bytes, span):
            state.tripped_reason = (
                "tool_arg_ngram_repetition" if state.in_tool else "output_repetition"
            )
        return state.tripped_reason

    def tripped_reason(self, request_id: str) -> str | None:
        state = self._states.get(request_id)
        return state.tripped_reason if state is not None else None

    def copy_streak(self, request_id: str) -> int:
        state = self._states.get(request_id)
        return state.full_copy_streak if state is not None else 0

    def forget(self, request_id: str) -> None:
        self._states.pop(request_id, None)
