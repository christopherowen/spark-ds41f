# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Text encoding adapted from the DeepSeek V4.1 reference encoder.

Message normalization and serving controls live in deepseek_v41.py.
"""

import copy
import json
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Union


def _qualify_function_dict(
    fn_map: Mapping[str, Any], ns_name: Optional[str], ns_desc: Optional[str]
) -> Dict[str, Any]:
    fn = {k: v for k, v in fn_map.items() if k != "namespace"}
    if isinstance(ns_name, str) and ns_name:
        fn_name = fn.get("name")
        if isinstance(fn_name, str) and fn_name and "::" not in fn_name:
            fn["name"] = f"{ns_name}::{fn_name}"
        if isinstance(ns_desc, str) and ns_desc:
            fn_desc = fn.get("description")
            if isinstance(fn_desc, str) and fn_desc:
                if not fn_desc.startswith(f"{ns_desc}\n"):
                    fn["description"] = f"{ns_desc}\n{fn_desc}"
            elif "description" in fn or "parameters" in fn:
                rebuilt: Dict[str, Any] = {}
                inserted = False
                for k, v in fn.items():
                    rebuilt[k] = v
                    if k == "name":
                        rebuilt["description"] = ns_desc
                        inserted = True
                if not inserted:
                    rebuilt["description"] = ns_desc
                fn = rebuilt
    return fn


def normalize_tool_namespace(data: Any) -> Any:
    """Normalize optional tool/call namespace metadata into ``ns::name``."""
    if not isinstance(data, Mapping):
        return data
    function = data.get("function")
    if isinstance(function, Mapping):
        if "namespace" not in data and "namespace" not in function:
            return data
        raw_ns = (
            data.get("namespace")
            if data.get("namespace") is not None
            else function.get("namespace")
        )
        if isinstance(raw_ns, str):
            ns_name, ns_desc = raw_ns, None
        elif isinstance(raw_ns, Mapping):
            ns_name = raw_ns.get("name")
            ns_desc = raw_ns.get("description")
        else:
            ns_name, ns_desc = None, None
        out = {k: v for k, v in data.items() if k != "namespace"}
        out["function"] = _qualify_function_dict(function, ns_name, ns_desc)
        return out
    if "namespace" in data and "name" in data:
        raw_ns = data.get("namespace")
        if isinstance(raw_ns, str):
            ns_name, ns_desc = raw_ns, None
        elif isinstance(raw_ns, Mapping):
            ns_name = raw_ns.get("name")
            ns_desc = raw_ns.get("description")
        else:
            ns_name, ns_desc = None, None
        return _qualify_function_dict(data, ns_name, ns_desc)
    return data

bos_token: str = "<｜begin▁of▁sentence｜>"
eos_token: str = "<｜end▁of▁sentence｜>"
thinking_start_token: str = "<think>"
thinking_end_token: str = "</think>"
dsml_token: str = "｜DSML｜"

USER_SP_TOKEN = "<｜User｜>"
ASSISTANT_SP_TOKEN = "<｜Assistant｜>"
LATEST_REMINDER_SP_TOKEN = "<｜latest_reminder｜>"
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
# The ordinary-text spelling of the image token: it is in no added-token
# vocabulary, so the encoder can only see it as plain text. deepseek_v41.py
# escapes literal spellings in request text to it (see
# _escape_image_token_literal).
IMAGE_PLACEHOLDER_TEXT = "<|deepseek_image|>"

DS_TASK_SP_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
VALID_TASKS = set(DS_TASK_SP_TOKENS.keys())

system_msg_template: str = "{content}"
user_msg_template: str = "{content}"
latest_reminder_msg_template: str = "{content}"
assistant_msg_template: str = "{reasoning}{content}{tool_calls}" + eos_token
assistant_msg_wo_eos_template: str = "{reasoning}{content}{tool_calls}"
thinking_template: str = "{reasoning_content}"

response_format_template: str = (
    "## Response Format:\n\n"
    "You MUST strictly adhere to the following schema to reply:\n{schema}"
)
tool_output_template: str = "<tool_result>{content}</tool_result>"


def to_json(value: Any) -> str:
    """Serialize a value to JSON string.

    Key order is the value's own order. DeepSeek's encoder writes the schema
    it was given, and ``json.dumps`` matches that spelling (spaces, ``false``,
    and short floats such as ``1e-05``).
    """
    try:
        return json.dumps(value, ensure_ascii=False)
    except:
        return json.dumps(value, ensure_ascii=True)


def response_schema_for_prompt(response_format: Any) -> Optional[Dict[str, Any]]:
    """The schema DeepSeek's API writes into the prompt for a response format.

    A JSON schema renders its schema and JSON mode renders
    ``{"type": "json_object"}``. Text and structural tags render nothing.
    ``strict: true`` is checked the way the API checks it, and rejected
    requests are not rendered. The returned schema is a copy: callers can put
    it on a template-kwargs dict without aliasing the request body.
    """
    if response_format is None:
        return None
    if isinstance(response_format, dict):
        kind = response_format.get("type")
        wrapper = response_format.get("json_schema")
    else:
        kind = getattr(response_format, "type", None)
        wrapper = getattr(response_format, "json_schema", None)
    if kind == "json_object":
        return {"type": "json_object"}
    if kind != "json_schema" or wrapper is None:
        return None
    if isinstance(wrapper, dict):
        schema = wrapper["schema"] if "schema" in wrapper else wrapper.get("json_schema")
        strict = wrapper.get("strict")
    else:
        # ``schema`` is a BaseModel method; the field's attribute is json_schema.
        schema = getattr(wrapper, "json_schema", None)
        strict = getattr(wrapper, "strict", None)
    if schema is None:
        return None
    if strict is True:
        _reject_strict_response_schema(schema, top=True)
    return copy.deepcopy(schema)


def _reject_strict_response_schema(schema: Any, *, top: bool) -> None:
    """Reject a ``strict: true`` response schema the DeepSeek API rejects."""
    if top and (not isinstance(schema, dict) or schema.get("type") != "object"):
        raise ValueError("The top level of the json schema must be an object.")
    if not isinstance(schema, dict) or not any(
        key in schema for key in ("type", "anyOf", "$ref")
    ):
        raise ValueError(
            "Invalid json schema: one of `type`, `anyOf`, `$ref` field is required"
        )
    if "additionalProperties" in schema:
        additional = schema["additionalProperties"]
        if not isinstance(additional, bool):
            raise ValueError(
                "Invalid json schema: invalid type: map, expected a boolean"
            )
        if additional:
            raise ValueError("additionalProperties should not be true")
    if schema.get("type") == "object":
        properties = schema.get("properties")
        if not isinstance(properties, dict) or not properties:
            raise ValueError("An object with no properties is not allowed.")
        required = schema.get("required")
        if required is not None:
            if not isinstance(required, list):
                raise ValueError(
                    "Required properties must match all properties in the object"
                )
            seen: set[Any] = set()
            for name in required:
                if name not in properties:
                    raise ValueError(f"Required property '{name}' not found in object")
                if name in seen:
                    raise ValueError(f"Duplicate required property '{name}'")
                seen.add(name)
            if seen != set(properties):
                raise ValueError(
                    "Required properties must match all properties in the object"
                )
        for child in properties.values():
            _reject_strict_response_schema(child, top=False)
    items = schema.get("items")
    if isinstance(items, dict):
        _reject_strict_response_schema(items, top=False)
    elif isinstance(items, list):
        raise ValueError(
            "Invalid json schema: one of `type`, `anyOf`, `$ref` field is required"
        )
    for key in ("anyOf", "oneOf", "allOf"):
        group = schema.get(key)
        if isinstance(group, list):
            for child in group:
                _reject_strict_response_schema(child, top=False)
    for key in ("$defs", "definitions"):
        definitions = schema.get(key)
        if isinstance(definitions, dict):
            for child in definitions.values():
                _reject_strict_response_schema(child, top=False)


def chat_template_kwargs_for_api(
    chat_template_kwargs: Optional[Dict[str, Any]],
    *,
    response_format: Any,
    tool_choice: Any,
) -> Dict[str, Any]:
    """Template kwargs for one Chat Completions request.

    Returns the same dict when the request uses none of the API prompt
    features, so a shared kwargs mapping is not copied or mutated. A response
    schema is added on a new dict. ``tool_choice`` ``none`` drops the tool
    catalog from that copy; the caller's tools list stays put.
    """
    if chat_template_kwargs is None:
        chat_template_kwargs = {}
    schema = response_schema_for_prompt(response_format)
    drop_tools = tool_choice == "none" and bool(chat_template_kwargs.get("tools"))
    if schema is None and not drop_tools:
        return chat_template_kwargs
    updated = dict(chat_template_kwargs)
    if drop_tools:
        updated.pop("tools", None)
    if schema is not None:
        updated["response_format"] = schema
    return updated


def insert_system_prompt_fields(
    conversation: List[Dict[str, Any]],
    tools: Any,
    response_format: Any,
) -> List[Dict[str, Any]]:
    """Attach tools and a response schema to the first system message.

    ``response_format`` is the schema object ``to_json`` will write, or
    ``None`` when the request does not render one. An empty schema still
    renders; only ``None`` is absent.
    """
    if not tools and response_format is None:
        return conversation
    system = (
        conversation[0]
        if conversation and conversation[0].get("role") == "system"
        else None
    )
    if system is None:
        system = {"role": "system", "content": ""}
        conversation.insert(0, system)
    if tools:
        system["tools"] = tools
    if response_format is not None:
        system["response_format"] = response_format
    return conversation


def _normalize_tool_entry(tool: Dict[str, Any]) -> tuple[Dict[str, Any], bool]:
    """Normalize one tool schema and return ``(function_schema, deferred)``."""
    if "function" in tool:
        normalized = normalize_tool_namespace(tool)
        fn = dict(normalized["function"])
        deferred = bool(
            fn.get("defer_loading")
            if fn.get("defer_loading") is not None
            else tool.get("defer_loading")
        )
    else:
        fn = dict(tool)
        deferred = bool(fn.get("defer_loading"))
    fn.pop("defer_loading", None)
    return fn, deferred


def _collect_tools(
    tools: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Split tools into ``(visible_for_preamble, catalog_by_name)``."""
    visible: List[Dict[str, Any]] = []
    catalog: Dict[str, Dict[str, Any]] = {}
    for tool in tools:
        schema, deferred = _normalize_tool_entry(tool)
        name = schema.get("name")
        if isinstance(name, str) and name:
            catalog[name] = schema
        if not deferred:
            visible.append(schema)
    return visible, catalog


def tools_from_openai_format(tools):
    """Extract non-deferred function definitions with namespace-qualified identities."""
    return _collect_tools(tools)[0]


def tool_calls_from_openai_format(tool_calls):
    """Convert OpenAI-format tool calls to internal format."""
    return [
        {
            "name": tool_call["function"]["name"],
            "arguments": tool_call["function"]["arguments"],
        }
        for tool_call in map(normalize_tool_namespace, tool_calls)
    ]


def merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Merge tool messages into the preceding user message using content_blocks format.

    DeepSeek-V4.1 does not have a standalone "tool" role; instead, tool results
    are encoded as <tool_result> blocks within user messages.
    """
    merged: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")

        if role == "tool":
            # Convert tool message to a user message with tool_result block
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": msg.get("content", ""),
                "_image_indices": msg.get("_image_indices", []),
            }
            # Merge into previous message if it's already a user (merged tool)
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
            ):
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append(
                    {
                        "role": "user",
                        "content_blocks": [tool_block],
                    }
                )
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                content_blocks = [
                    {
                        "type": "text",
                        "text": msg.get("content", ""),
                        "_image_indices": msg.get("_image_indices", []),
                    }
                ]
            else:
                content_blocks = list(content_blocks)
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                # Preserve structured content and all message-level metadata.
                new_msg = dict(msg)
                new_msg["content_blocks"] = content_blocks
                merged.append(new_msg)
        else:
            merged.append(msg)

    return merged


def sort_tool_results_by_call_order(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Sort tool_result blocks within user messages by the order of tool_calls
    in the preceding assistant message.
    """
    last_tool_call_order: Dict[str, int] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx

        elif role == "user" and msg.get("content_blocks"):
            content_blocks = msg["content_blocks"]
            if len(content_blocks) > 1 and last_tool_call_order:
                tool_blocks = [
                    b for b in content_blocks if b.get("type") == "tool_result"
                ]
            else:
                tool_blocks = []
            if len(tool_blocks) > 1:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks

    return messages


def order_tool_results(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Reorder OpenAI-format tool messages as merge_tool_messages and
    sort_tool_results_by_call_order arrange their tool_result blocks.

    Messages that merge into one user message form a group; the group's tool
    messages take its tool positions in the order the preceding assistant called
    them (stably, unknown ids first), and every other message keeps its place.
    Encoding the result reorders nothing, so media collected from it is in prompt
    order, as the reference collects images only after sorting tool results.
    """
    order: List[Dict[str, Any]] = list(messages)
    call_order: Dict[str, int] = {}
    groups: List[tuple] = []  # (message indices, call order when the group closes)
    group: List[int] = []
    group_task = None
    for idx, msg in enumerate(order):
        role = msg.get("role")
        if role == "tool" and group:
            group.append(idx)
        elif role == "tool":
            group, group_task = [idx], None
        elif role == "user" and group and group_task is None:
            group.append(idx)
        elif role == "user":
            if len(group) > 1 and call_order:
                groups.append((group, dict(call_order)))
            group, group_task = [idx], msg.get("task")
        else:
            if len(group) > 1 and call_order:
                groups.append((group, dict(call_order)))
            group, group_task = [], None
            if role == "assistant" and msg.get("tool_calls"):
                call_order = {}
                for position, call in enumerate(msg["tool_calls"]):
                    call_id = call.get("id") or call.get("function", {}).get("id", "")
                    if call_id:
                        call_order[call_id] = position
    if len(group) > 1 and call_order:
        groups.append((group, dict(call_order)))
    for indices, calls in groups:
        tool_positions = [i for i in indices if order[i].get("role") == "tool"]
        if len(tool_positions) < 2 or not calls:
            continue
        tools = sorted(
            (order[i] for i in tool_positions),
            key=lambda m: calls.get(m.get("tool_call_id", ""), 0),
        )
        for position, msg in zip(tool_positions, tools):
            order[position] = msg
    return order


SYSTEM_SP_TOKEN = "<｜System｜>"

tool_calls_block_name: str = " calls"
tool_call_tag_name: str = " invoke"
tool_parameter_tag_name: str = " parameter"
tool_call_template: str = '<{dsml_token}{tool_call_tag_name} name="{name}">\n{arguments}\n</{dsml_token}{tool_call_tag_name}>'
tool_calls_template = (
    "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>"
)

REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "low": 50,
    "high": 75,
    # Preserve the accepted alias at its numeric value; the official names
    # are low, high and max.
    "xhigh": 75,
    "max": 100,
    # The DeepSeek API's aliases: minimal as low, medium as high, ultra as max.
    "minimal": 50,
    "medium": 75,
    "ultra": 100,
}

DEFAULT_REASONING_EFFORT = "high"


def render_reasoning_effort(
    index: int,
    thinking_mode: str,
    effort: Union[str, int, None],
) -> str:
    """Render the V4.1 numeric reasoning effort prefix (thinking mode, index 0 only)."""
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    assert (
        type(effort) is int and 1 <= effort <= 100
    ) or effort in REASONING_EFFORT_MAPPINGS, (
        "Invalid reasoning effort for deepseek_v41: "
        f"{effort}, should be int within [1,100] or {list(REASONING_EFFORT_MAPPINGS)}"
    )
    if type(effort) is str:
        effort = REASONING_EFFORT_MAPPINGS[effort]
    if index == 0 and thinking_mode == "thinking":
        return REASONING_EFFORT_TEMPLATE.format(budget=effort)
    return ""


TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""


def render_tools(tools: List[Dict[str, Union[str, Dict[str, Any]]]]) -> str:
    """Render tool schemas into the V4.1 system prompt format."""
    tools_json = [to_json(t) for t in tools]

    return TOOLS_TEMPLATE.format(
        tool_schemas="\n".join(tools_json),
        dsml_token=dsml_token,
        tc_block_name=tool_calls_block_name,
        tool_call_tag_name=tool_call_tag_name,
        tool_parameter_tag_name=tool_parameter_tag_name,
        thinking_start_token=thinking_start_token,
        thinking_end_token=thinking_end_token,
    )


def parse_tool_call_arguments(arguments: Any) -> Dict[str, Any]:
    """Parse tool call arguments into the dict the encoder renders.

    Tolerates JSON strings, including double-encoded ones, and wraps anything
    that is not an object as {"arguments": <original value>}. The V4.1 tokenizer
    escapes the keys and strings of the result before rendering, with this same
    function.
    """
    parsed = arguments
    if not isinstance(parsed, dict):
        for _ in range(2):
            if isinstance(parsed, str):
                try:
                    parsed = json.loads(parsed)
                except Exception:
                    break
            else:
                break
        if not isinstance(parsed, dict):
            parsed = {"arguments": arguments}
    return parsed


def encode_arguments_to_dsml(tool_call: Dict[str, Any]) -> str:
    """Encode tool call arguments into V4.1 DSML parameter format."""
    p_dsml_template = (
        '<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">'
        "{value}</{dsml_token}{tool_parameter_tag_name}>"
    )
    P_dsml_strs = []

    arguments = parse_tool_call_arguments(tool_call["arguments"])

    for k, v in arguments.items():
        P_dsml_strs.append(
            p_dsml_template.format(
                dsml_token=dsml_token,
                tool_parameter_tag_name=tool_parameter_tag_name,
                key=k,
                is_str="true" if isinstance(v, str) else "false",
                value=v if isinstance(v, str) else to_json(v),
            )
        )

    return "\n".join(P_dsml_strs)


def find_last_user_index(messages: List[Dict[str, Any]]) -> int:
    """
    Find the index of the last user message.

    V4.1 supports mid-conversation system messages, which count as user
    messages for the purposes of the assistant generation header.
    User messages containing only tool results do not start a new turn.
    """
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role in ("user", "developer") or (role == "system" and idx > 0):
            content_blocks = messages[idx].get("content_blocks")
            if content_blocks and not any(
                block.get("type") in ("text", "image", "image_url")
                for block in content_blocks
            ):
                continue
            last_user_index = idx
            break
    return last_user_index


def _assistant_opens_thinking(msg: Dict[str, Any]) -> bool:
    """Whether an assistant turn renders `<think>{rc}</think>` vs `</think>`.

    Completed assistant messages (`not wo_eos`) without `reasoning_content`
    render `<｜Assistant｜></think>` like dropped-thinking history turns rather
    than empty `<｜Assistant｜><think></think>`, while preserving `wo_eos`
    prefix continuations.
    """
    return bool(msg.get("reasoning_content")) or bool(msg.get("wo_eos"))


def _next_turn_opens_thinking(index: int, messages: List[Dict[str, Any]]) -> bool:
    for follow_idx in range(index + 1, len(messages)):
        follow_role = messages[follow_idx].get("role")
        if follow_role == "latest_reminder":
            continue
        if follow_role == "assistant":
            return _assistant_opens_thinking(messages[follow_idx])
        return True
    return True


def render_message(
    index: int,
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: Union[str, int, None] = None,
    image_order: Optional[List[int]] = None,
    last_user_idx: Optional[int] = None,
    tool_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """
    Render a single message at the given index into its V4.1 encoded string form.
    """
    assert 0 <= index < len(messages)
    assert thinking_mode in ["chat", "thinking"], (
        f"Invalid thinking_mode `{thinking_mode}`"
    )

    msg = messages[index]
    if last_user_idx is None:
        last_user_idx = find_last_user_index(messages)

    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content")
    wo_eos = msg.get("wo_eos", False)

    if image_order is not None:
        if role == "user" and msg.get("content_blocks"):
            for block in msg["content_blocks"]:
                if block.get("type") in ("text", "tool_result"):
                    image_order.extend(block.get("_image_indices", []))
        else:
            image_order.extend(msg.get("_image_indices", []))

    if tools:
        tools, local_catalog = _collect_tools(tools)
        if tool_catalog is None:
            tool_catalog = local_catalog
        elif local_catalog:
            tool_catalog = {**local_catalog, **tool_catalog}
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    # Reasoning effort prefix (thinking mode, index 0 only)
    reasoning_effort_prompt = render_reasoning_effort(
        index, thinking_mode, reasoning_effort
    )
    # System token leads the conversation when there is a reasoning effort prompt
    # or the first message is a system message.
    prompt = (
        SYSTEM_SP_TOKEN
        if index == 0 and (reasoning_effort_prompt or role == "system")
        else ""
    )
    prompt += reasoning_effort_prompt

    if role == "system":
        if index > 0:
            # Mid-conversation system message
            prompt += SYSTEM_SP_TOKEN
        prompt += system_msg_template.format(content=content or "")
        if tools:
            prompt += "\n\n" + render_tools(tools)
        if response_format:
            prompt += "\n\n" + response_format_template.format(
                schema=to_json(response_format)
            )

    elif role == "developer":
        content_developer = USER_SP_TOKEN + (content or "")
        if tools:
            content_developer += "\n\n" + render_tools(tools)
        if response_format:
            content_developer += "\n\n" + response_format_template.format(
                schema=to_json(response_format)
            )
        prompt += user_msg_template.format(content=content_developer)

    elif role == "user":
        prompt += USER_SP_TOKEN

        # Handle content blocks (tool results mixed with text)
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text") or "")
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            b_type = b.get("type")
                            if b_type == "text":
                                text_parts.append(b.get("text") or "")
                            elif b_type == "tool_reference":
                                ref_name = b.get("name") or b.get("tool_name") or ""
                                schema = (
                                    tool_catalog.get(ref_name)
                                    if tool_catalog and ref_name
                                    else None
                                )
                                if schema is not None:
                                    text_parts.append(
                                        f"<tool_schema>\n{to_json(schema)}\n</tool_schema>"
                                    )
                                elif ref_name:
                                    text_parts.append(ref_name)
                            else:
                                text_parts.append(f"[Unsupported {b_type}]")
                        tool_content = "\n\n".join(text_parts)
                    parts.append(tool_output_template.format(content=tool_content))
                else:
                    parts.append(f"[Unsupported {block_type}]")
            prompt += "\n\n".join(parts)
        else:
            prompt += content or ""

    elif role == "latest_reminder":
        prompt += LATEST_REMINDER_SP_TOKEN + latest_reminder_msg_template.format(
            content=content
        )

    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
        )

    elif role == "assistant":
        thinking_part = ""
        tc_content = ""

        if tool_calls:
            tc_list = [
                tool_call_template.format(
                    dsml_token=dsml_token,
                    tool_call_tag_name=tool_call_tag_name,
                    name=tc.get("name"),
                    arguments=encode_arguments_to_dsml(tc),
                )
                for tc in tool_calls
            ]
            tc_content += "\n\n" + tool_calls_template.format(
                dsml_token=dsml_token,
                tool_calls="\n".join(tc_list),
                tc_block_name=tool_calls_block_name,
            )

        summary_content = content or ""
        if tool_calls and summary_content.endswith("\n\n"):
            summary_content = summary_content[:-2]
        rc = reasoning_content or ""

        # Check if previous message has a task - if so, this is a task output (no thinking)
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None

        if (
            thinking_mode == "thinking"
            and not prev_has_task
            and (not drop_thinking or index > last_user_idx)
            and _assistant_opens_thinking(messages[index])
        ):
            thinking_part = (
                thinking_template.format(reasoning_content=rc) + thinking_end_token
            )
        else:
            thinking_part = ""

        if wo_eos:
            prompt += assistant_msg_wo_eos_template.format(
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
        else:
            prompt += assistant_msg_template.format(
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tc_content,
            )
    else:
        raise ValueError(f"Invalid role: {role}")

    # Append transition tokens based on what follows
    if index + 1 < len(messages) and messages[index + 1].get("role") not in [
        "assistant",
        "latest_reminder",
    ]:
        return prompt

    task = messages[index].get("task")
    if task is not None:
        # Task special token for internal classification tasks
        assert task in VALID_TASKS, (
            f"Invalid task: '{task}'. Valid tasks are: {list(VALID_TASKS)}"
        )
        task_sp_token = DS_TASK_SP_TOKENS[task]

        if task != "action":
            # Non-action tasks: append task sp token directly after the message
            prompt += task_sp_token
        else:
            # Action task: append Assistant + thinking token + action sp token
            prompt += ASSISTANT_SP_TOKEN
            prompt += (
                thinking_end_token
                if thinking_mode != "thinking"
                else thinking_start_token
            )
            prompt += task_sp_token

    elif role in ("user", "developer") or (role == "system" and index > 0):
        # Normal generation: append Assistant + thinking token
        # (mid-conversation system messages also trigger the assistant header)
        prompt += ASSISTANT_SP_TOKEN
        if (
            thinking_mode == "thinking"
            and (not drop_thinking or index >= last_user_idx)
            and _next_turn_opens_thinking(index, messages)
        ):
            prompt += thinking_start_token
        else:
            prompt += thinking_end_token

    return prompt


def _drop_thinking_messages(
    messages: List[Dict[str, Any]],
    last_user_idx: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Drop reasoning_content and non-essential messages before the last user message.
    Same as V4, but uses the V4.1 last-user definition (mid systems count).
    """
    if last_user_idx is None:
        last_user_idx = find_last_user_index(messages)
    result = []
    keep_roles = {"user", "system", "tool", "latest_reminder", "direct_search_results"}

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            msg = copy.copy(msg)
            msg.pop("reasoning_content", None)
            result.append(msg)

    return result


def encode_messages(
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    context: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: Union[str, int, None] = None,
    image_order: Optional[List[int]] = None,
    add_generation_prompt: Optional[bool] = None,
    continue_final_message: bool = False,
) -> str:
    """Encode preprocessed (text-only) messages into the V4.1 prompt format."""
    if continue_final_message and messages and messages[-1].get("role") == "assistant":
        messages = [*messages[:-1], {**messages[-1], "wo_eos": True}]
    context = context if context else []

    # Preprocess: merge tool messages and sort tool results
    messages = merge_tool_messages(messages)
    messages = sort_tool_results_by_call_order(context + messages)[len(context) :]
    if context:
        context = merge_tool_messages(context)
        context = sort_tool_results_by_call_order(context)

    full_messages = context + messages

    parts: List[str] = (
        [bos_token] if add_default_bos_token and len(context) == 0 else []
    )

    # Resolve drop_thinking: if any message has tools defined, don't drop thinking
    effective_drop_thinking = drop_thinking
    if any(m.get("tools") for m in full_messages):
        effective_drop_thinking = False

    last_user_idx = find_last_user_index(full_messages)

    if thinking_mode == "thinking" and effective_drop_thinking:
        prev_len = len(full_messages)
        full_messages = _drop_thinking_messages(
            full_messages, last_user_idx=last_user_idx
        )
        if len(full_messages) != prev_len:
            last_user_idx = find_last_user_index(full_messages)
        num_to_render = len(full_messages) - (
            len(_drop_thinking_messages(context)) if context else 0
        )
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(messages)
        context_len = len(context)

    tool_catalog: Dict[str, Dict[str, Any]] = {}
    for m in full_messages:
        if m.get("tools"):
            _, msg_catalog = _collect_tools(m["tools"])
            tool_catalog.update(msg_catalog)

    for idx in range(num_to_render):
        parts.append(
            render_message(
                idx + context_len,
                full_messages,
                thinking_mode=thinking_mode,
                drop_thinking=effective_drop_thinking,
                reasoning_effort=reasoning_effort,
                image_order=image_order,
                last_user_idx=last_user_idx,
                tool_catalog=tool_catalog,
            )
        )

    prompt = "".join(parts)
    if add_generation_prompt is None and not continue_final_message:
        return prompt
    final = full_messages[-1] if full_messages else None
    final_is_assistant = final is not None and final.get("role") == "assistant"
    cue = ASSISTANT_SP_TOKEN + (
        thinking_start_token if thinking_mode == "thinking" else thinking_end_token
    )
    if continue_final_message:
        if not final_is_assistant:
            return prompt.removesuffix(cue)
        if (
            thinking_mode == "thinking"
            and not final.get("content")
            and not final.get("tool_calls")
        ):
            return prompt.removesuffix(thinking_end_token)
        return prompt
    if add_generation_prompt is False and not final_is_assistant:
        return prompt.removesuffix(cue)
    if add_generation_prompt and final_is_assistant and prompt.endswith(eos_token):
        return prompt + cue
    return prompt
