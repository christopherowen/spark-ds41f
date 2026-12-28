# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Server-side runaway generation guard for the Spark scheduler.

Stops a single looping request with ``finish_reason="length"``
(``RequestStatus.FINISHED_LENGTH_CAPPED``) before it can pin a decode slot
until its context limit.

A request is stopped only for repeating itself exactly: its last
``RUNAWAY_TOOL_LOOP_TOKENS`` tokens inside a tool call, or
``RUNAWAY_TEXT_LOOP_TOKENS`` outside one, are a single block of any length
repeated without one token of difference, at least ``RUNAWAY_MIN_CYCLES`` times.

Rows that share most of their text but differ in an id, a name or a value are
never a cycle, however many or long they are. For the same reason a loop that
changes a counter on every turn is not stopped: its tokens are those of a
numbered list. Sustained copy-draft acceptance is counted for the log only: it
shows that text is being copied, which a long edit does too.
"""

from __future__ import annotations

from array import array
from collections.abc import Collection, Sequence
import functools
import json
from typing import Any

# Consecutive verification steps with every full-width copy draft accepted before
# a caller that reports no output position is told to stop. The scheduler does
# report it, so there the streak only reaches the log.
RUNAWAY_COPY_DRAFT_MAX_CONSECUTIVE_STEPS: int = 100

# Tokens an exact cycle must cover inside a tool call. Identical lines can be
# intended (a table of zeros), so this leaves room for them; at 80-400 tokens a
# second a loop is still stopped within about two minutes.
RUNAWAY_TOOL_LOOP_TOKENS: int = 8192

# The same outside tool calls, where long identical text is likelier to be asked for.
RUNAWAY_TEXT_LOOP_TOKENS: int = 16384

# Copies of the block the cycle must hold, so a long text written twice is
# never one.
RUNAWAY_MIN_CYCLES: int = 3

# Tokens between checks. Past 32 times this, a check waits for 1/32 of the
# output, so the total cost stays proportional to the output length.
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
    # ``OrFormat`` combines a tool-call branch with an ordinary structured
    # response branch (tool_choice="auto" + response_format); do not treat it
    # as unconditionally generating tool arguments (the DSML atom token still
    # activates the detector if the model actually enters a tool block).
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
    """Return True only when ``StructuredOutputsParams`` constrains a tool call.

    Ordinary ``response_format`` JSON schemas, ``json_object``, ``regex``,
    ``choice``, ``grammar``, and ``OrFormat`` auto-tool+schema tags return
    ``False`` so non-tool structured responses never trip the tool-argument
    repetition detector.
    """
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
    while at < end and data[at : at + _TOKEN_BYTES] == data[at + shift : at + shift + _TOKEN_BYTES]:
        at += _TOKEN_BYTES
    return min(at, end)


def _is_exact_cycle(newest_first: bytes, span: int) -> bool:
    """Whether the output ends in one block repeated over ``span`` tokens.

    ``newest_first`` holds the output as int32, last token first. A block of
    ``p`` tokens must cover ``max(span, RUNAWAY_MIN_CYCLES * p)`` tokens.
    """
    size = len(newest_first)
    span *= _TOKEN_BYTES
    if size < span:
        return False
    # Any qualifying cycle repeats at least this much of its end one block back.
    known = span - span // RUNAWAY_MIN_CYCLES // _TOKEN_BYTES * _TOKEN_BYTES
    start = _TOKEN_BYTES
    while True:
        shift = newest_first.find(newest_first[:known], start)
        if shift < 0 or max(span, RUNAWAY_MIN_CYCLES * shift) > size:
            return False
        if shift % _TOKEN_BYTES:
            start = shift + 1
            continue
        match = _match_length(newest_first, shift)
        if shift + match >= max(span, RUNAWAY_MIN_CYCLES * shift):
            return True
        # This was a repetition inside the block, and it breaks after ``match``.
        # A block no longer than ``match`` would have been found at a nearer
        # shift, and a longer one repeats the break too. Both bounds at least
        # double every two rounds, so few rounds are needed.
        start = max(shift, match) + _TOKEN_BYTES
        known = max(known, shift + match + _TOKEN_BYTES)


class _RequestRunawayState:
    __slots__ = ("full_copy_streak", "in_tool", "output", "next_check", "tripped_reason")

    def __init__(self, next_check: int) -> None:
        self.full_copy_streak: int = 0
        self.in_tool: bool = False
        self.output: array[int] = array("i")
        self.next_check: int = next_check
        self.tripped_reason: str | None = None


class RunawayGuard:
    """Per-request guard against output that repeats itself exactly."""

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
        """Count consecutive steps that accepted a full-width copy draft.

        A caller that passes no ``output_start`` has no output to check, so it
        gets the trip reason after ``max_consecutive_copy_steps``. With one, the
        decision belongs to ``observe_output_tokens``.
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
            return None
        if state is None:
            state = self._state_for(request_id)
        state.full_copy_streak += 1
        if (
            output_start is None
            and state.full_copy_streak >= self.max_consecutive_copy_steps
        ):
            state.tripped_reason = "copy_draft_lock_in"
        return state.tripped_reason

    def observe_output_tokens(
        self,
        request_id: str,
        new_token_ids: Sequence[int],
        *,
        in_structured_tool_output: bool = False,
        request: Any | None = None,
    ) -> str | None:
        """Check the committed output for a loop, if a check is due.

        The output is read from ``request`` when given, so it survives a
        preemption that forgot the state; otherwise it is ``new_token_ids``
        accumulated. Returns the trip reason, or ``None``.
        """
        state = self._states.get(request_id)
        if state is not None and state.tripped_reason is not None:
            return state.tripped_reason
        committed = getattr(request, "output_token_ids", None)
        if committed is not None:
            size = len(committed)
            if size < (self.tool_loop_tokens if state is None else state.next_check):
                return None
            state = state or self._state_for(request_id)
            if size < len(state.output):
                del state.output[:]
            fresh = array("i", committed[len(state.output) :])
        else:
            state = state or self._state_for(request_id)
            fresh = array("i", new_token_ids)

        state.output.extend(fresh)
        state.in_tool = (
            state.in_tool
            or in_structured_tool_output
            or any(marker in fresh for marker in self.tool_marker_token_ids)
        )
        size = len(state.output)
        if size < state.next_check:
            return None
        state.next_check = size + max(RUNAWAY_CHECK_INTERVAL_TOKENS, size // 32)

        if _is_exact_cycle(
            state.output[::-1].tobytes(),
            self.tool_loop_tokens if state.in_tool else self.text_loop_tokens,
        ):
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
