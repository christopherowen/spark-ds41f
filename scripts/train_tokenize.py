#!/usr/bin/env python3
"""Chat examples (JSONL) as training tokens, rendered by the serving image's own encoder.

``bin/spark train check`` runs this inside the serving image, so a training example has exactly the
tokens the server would build for the same conversation. The model learns the assistant's replies:
every other token has weight 0. In a conversation with several replies, the server leaves the
reasoning of earlier turns out of later prompts; such a turn no longer looks the way it was
generated, so it stays in the example as context and is not trained.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

ROLES = {"system", "developer", "user", "assistant", "tool"}
KEYS = {"messages", "tools", "chat_template_kwargs"}


def problem_of(row: object) -> str | None:
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list) or not row["messages"]:
        return "needs a messages list"
    unknown = sorted(set(row) - KEYS)
    if unknown:
        return f"has unknown keys: {', '.join(unknown)}"
    for message in row["messages"]:
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            return f"has a message whose role is not one of {', '.join(sorted(ROLES))}"
        content = message.get("content")
        if isinstance(content, list) and any(not isinstance(p, dict) or p.get("type") != "text" for p in content):
            return "has content other than text, which the trainer does not take"
    if row["messages"][-1]["role"] != "assistant":
        return "does not end with an assistant message"
    return None


def reasoning(message: dict) -> str:
    return message.get("reasoning_content") or message.get("reasoning") or ""


def encode_row(row: dict, render: Callable[..., list[int]]) -> tuple[list[int], list[int], int]:
    """(token ids, a weight for each, replies left untrained). ``render(messages, tools,
    add_generation_prompt, **chat_template_kwargs)`` gives a conversation's token ids."""
    messages, tools = row["messages"], row.get("tools")
    options = {"thinking": bool(reasoning(messages[-1])), **(row.get("chat_template_kwargs") or {})}
    ids = render(messages, tools, False, **options)
    weights, untrained = [0] * len(ids), 0
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = render(messages[:index], tools, True, **options)
        reply = render(messages[:index + 1], tools, False, **options)
        if reply[:len(prompt)] == prompt and ids[:len(reply)] == reply and len(reply) > len(prompt):
            weights[len(prompt):len(reply)] = [1] * (len(reply) - len(prompt))
        else:
            untrained += 1
    if not any(weights):
        raise ValueError("no reply to learn: the last one does not continue its own prompt")
    return ids, weights, untrained


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
    tokenizer = DeepseekV41Tokenizer.from_pretrained(args.model_dir)

    def render(messages: list[dict], tools: list | None, add_generation_prompt: bool, **options) -> list[int]:
        return list(tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                                  add_generation_prompt=add_generation_prompt, **options))

    problems, kept, untrained = [], 0, 0
    with args.data.open(encoding="utf-8") as source, args.out.open("w", encoding="utf-8") as out:
        for line, text in enumerate(source, 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
                problem = problem_of(row)
                if problem:
                    raise ValueError(problem)
                ids, weights, left = encode_row(row, render)
            except (ValueError, KeyError, TypeError) as error:
                problems.append(f"line {line}: {error}")
                continue
            out.write(json.dumps({"line": line, "ids": ids, "weights": weights}) + "\n")
            kept, untrained = kept + 1, untrained + left
    for problem in problems[:20]:
        print(problem, file=sys.stderr)
    if problems:
        print(f"{len(problems)} of {len(problems) + kept} examples cannot be used", file=sys.stderr)
        return 1
    if untrained:
        print(f"{untrained} earlier replies are context only: later prompts leave their reasoning out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
