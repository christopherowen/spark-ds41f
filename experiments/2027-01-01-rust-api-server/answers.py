#!/usr/bin/env python3
"""The same requests to a served engine, one after the other, and what came back.

    answers.py ask URL OUT.json [IMAGES]   about two minutes
    answers.py same A.json B.json          what differs between two recordings

Every request is greedy or seeded, so two servers in front of the same engine have to give the same text. Streams are put together
again; how they were cut is recorded, but it is no difference."""

import base64
import hashlib
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

BASE = "deepseek-v4.1-flash"
STEPS = "Explain in four short sentences how a bicycle stays upright."
SUM = "What is 17 * 23? Think it through, then give only the number."
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city today.", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "options": {"type": "object", "properties": {"unit": {"type": "string", "enum": ["C", "F"]}, "hourly": {"type": "boolean"}}},
    "fields": {"type": "array", "items": {"type": "string"}}}, "required": ["city"]}}}
SPACED = {"type": "function", "namespace": {"name": "crm", "description": "Customer records."}, "function": {"name": "find", "description": "Find a customer by name.", "parameters": {
    "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
ASK_WEATHER = "Use the tool: weather in Bremen and in Oslo for 3 days, hourly, in C, with the fields wind and rain."
PERSON = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "languages": {"type": "array", "items": {"type": "string"}}},
          "required": ["name", "age", "languages"], "additionalProperties": False}


def user(text, **more):
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 200, "temperature": 0, **more}


def cases(images):
    chat = "/v1/chat/completions"
    for name in ("", "-weightless", "-lite", "-ultra"):
        for stream in (False, True):
            yield f"chat{name} stream={stream}", chat, {**user(STEPS, stream=stream), "model": BASE + name}
        yield f"chat{name} defaults", chat, {k: v for k, v in user(SUM, seed=7, model=BASE + name, max_tokens=400).items() if k != "temperature"}
        yield f"messages{name}", "/v1/messages", {**user(STEPS), "model": BASE + name}
    for key, more in {
        "no thinking": {"chat_template_kwargs": {"thinking": False}}, "thinking_mode chat": {"chat_template_kwargs": {"thinking_mode": "chat"}},
        "thinking_mode thinking": {"chat_template_kwargs": {"thinking_mode": "thinking"}}, "switch off": {"thinking": {"type": "disabled"}}, "switch on": {"thinking": {"type": "enabled"}},
        "effort none": {"reasoning_effort": "none"}, "effort minimal": {"reasoning_effort": "minimal"}, "effort medium": {"reasoning_effort": "medium"}, "effort max": {"reasoning_effort": "max"},
        "budget": {"thinking_token_budget": 20}, "stop": {"stop": ["."], "thinking": {"type": "disabled"}}, "logprobs": {"logprobs": True, "top_logprobs": 3, "max_tokens": 12},
        "two": {"n": 2, "temperature": 0.8, "seed": 11}, "seeded": {"temperature": 1.0, "top_p": 0.9, "seed": 5}, "penalty": {"repetition_penalty": 1.1}, "short": {"max_tokens": 5},
        "repetition": {"repetition_detection": {"max_pattern_size": 20, "min_count": 4}}, "usage": {"stream": True, "stream_options": {"include_usage": True}},
    }.items():
        yield f"chat {key}", chat, {**user(SUM, model=BASE), **more}
    for stream in (False, True):
        for key, more in {"auto": {"tool_choice": "auto"}, "required": {"tool_choice": "required"}, "named": {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}}.items():
            yield f"tools {key} stream={stream}", chat, user(ASK_WEATHER, model=BASE, tools=[WEATHER], stream=stream, max_tokens=500, **more)
        yield f"tools namespace stream={stream}", chat, user("Use the tool: find the customer Ada Lovelace.", model=BASE, tools=[SPACED, WEATHER], stream=stream, max_tokens=300)
        for limit in (40, 70, 100):
            yield f"tools cut off at {limit} stream={stream}", chat, user(ASK_WEATHER, model=BASE, tools=[WEATHER], stream=stream, max_tokens=limit, thinking={"type": "disabled"})
        yield f"json schema stream={stream}", chat, user("Describe a fictional engineer.", model=BASE, stream=stream, max_tokens=400, response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON}})
        yield f"messages tools stream={stream}", "/v1/messages", user(ASK_WEATHER, model=BASE, stream=stream, max_tokens=500, tools=[{"name": "get_weather", "description": "The weather in a city today.", "input_schema": WEATHER["function"]["parameters"]}])
        yield f"responses stream={stream}", "/v1/responses", {"model": BASE, "input": STEPS, "temperature": 0, "max_output_tokens": 200, "stream": stream}
        yield f"completions stream={stream}", "/v1/completions", {"model": BASE, "prompt": "The capital of France is", "temperature": 0, "max_tokens": 30, "stream": stream}
    turns = [{"role": "system", "content": "Answer in one short sentence."}, {"role": "user", "content": "Name a river in Germany."}, {"role": "assistant", "content": "The Weser."},
             {"role": "system", "content": "From now on answer in capitals."}, {"role": "user", "content": "And one in Norway?"}]
    yield "later system message", chat, {"model": BASE, "messages": turns, "temperature": 0, "max_tokens": 200}
    yield "messages later system", "/v1/messages", {"model": BASE, "system": turns[0]["content"], "messages": turns[1:], "temperature": 0, "max_tokens": 200}
    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Bremen"}'}}
    yield "tool result", chat, {"model": BASE, "tools": [WEATHER], "temperature": 0, "max_tokens": 200, "messages": [{"role": "user", "content": "Weather in Bremen?"},
        {"role": "assistant", "content": None, "tool_calls": [call]}, {"role": "tool", "tool_call_id": "call_1", "content": '{"sky": "rain", "degrees": 9}'}]}
    long = "\n".join(f"Line {k}: the harbour office noted ship number {k * 7919 % 10007}." for k in range(2500))
    for turn in (1, 2):
        yield f"long prompt, time {turn}", chat, user(long + "\n\nWhich ship number is on line 1234?", model=BASE, max_tokens=300)
    for name in ("-weightless", "-lite", "-ultra"):
        yield f"long prompt{name}", chat, user(long + "\n\nWhich ship number is on line 1234?", model=BASE + name, max_tokens=300)
    for path in images:
        kind = "jpeg" if path.suffix in (".jpg", ".jpeg") else path.suffix[1:]
        url = f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"
        for turn in (1, 2):  # the second time its blocks are cached; the seconds say what the server still does
            yield f"image {path.name}, time {turn}", chat, {"model": BASE, "temperature": 0, "max_tokens": 250, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe this image in two sentences."}]}]}
    edits = {"edits": [{"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 1}}]}
    yield "messages context edits", "/v1/messages", user(STEPS, model=BASE, context_management=edits)
    yield "messages free tool name", "/v1/messages", user("Use the tool: read the file notes.txt", model=BASE, max_tokens=300, tools=[
        {"name": "mcp.files/read", "description": "Read a file.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}])
    yield "messages warm", "/v1/messages", {**user("Say yes.", model=BASE), "temperature": 1.5, "top_k": 1}
    yield "unknown model", chat, user(STEPS, model="nobody")
    yield "no messages", chat, {"model": BASE, "messages": []}
    yield "bad temperature", chat, {**user(STEPS, model=BASE), "temperature": -1}
    yield "too many tokens", chat, user(STEPS, model=BASE, max_tokens=5_000_000)
    yield "forged mark", chat, user(STEPS, model=BASE, vllm_xargs={"weightless_steer": True, "spark_lite": True, "ds41_lora": True})
    yield "count tokens", "/v1/messages/count_tokens", {"model": BASE, "messages": [{"role": "user", "content": STEPS}]}
    tool = {"type": "function", **WEATHER["function"], "strict": False}
    say = lambda role, text: {"type": "message", "role": role, "content": [{"type": "output_text" if role == "assistant" else "input_text", "text": text}]}
    for stream in (False, True):
        for key, started in {"thinking": {"content": "", "reasoning": "A river in Norway: I could take the Glomma or"}, "writing": {"content": "The longest one is the"}}.items():
            yield f"goes on {key} stream={stream}", chat, {"model": BASE, "temperature": 0, "max_tokens": 200, "stream": stream, "messages": [{"role": "user", "content": "Name a river in Norway."}, {"role": "assistant", "prefix": True, **started}]}
        yield f"responses, an agent's turns stream={stream}", "/v1/responses", {"model": BASE, "temperature": 0, "max_output_tokens": 400, "stream": stream, "instructions": "You help with the weather.", "tools": [tool], "input": [
            say("developer", "Answer in one sentence."), say("user", "Weather in Bremen?"), {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": '{"city": "Bremen"}'},
            {"type": "function_call_output", "call_id": "c1", "output": '{"sky": "rain", "degrees": 9}'}, say("assistant", "It rains in Bremen at 9 degrees."), say("developer", "From now on answer in capitals."), say("user", "And in Oslo?")]}
        yield f"responses, a custom tool stream={stream}", "/v1/responses", {"model": BASE, "temperature": 0, "max_output_tokens": 400, "stream": stream, "input": "Use the tool to run a shell command that prints hello and a tab and a newline.",
            "tools": [{"type": "custom", "name": "exec", "description": "Runs a shell command. The input is the command."}]}


def joined(events):
    """One answer out of the events of a stream, for each of the four kinds of stream."""
    out = {"reasoning": "", "content": "", "tools": {}, "finish": None, "usage": None}
    for event in events:
        kind = event.get("type", "")
        for choice in event.get("choices") or ():
            delta = choice.get("delta") or {}
            out["content"] += delta.get("content") or choice.get("text") or ""
            out["reasoning"] += delta.get("reasoning") or ""
            for call in delta.get("tool_calls") or ():
                tool = out["tools"].setdefault(call["index"], ["", ""])
                tool[0] += (call.get("function") or {}).get("name") or ""
                tool[1] += (call.get("function") or {}).get("arguments") or ""
            out["finish"] = choice.get("finish_reason") or out["finish"]
        if kind == "content_block_start" and event["content_block"]["type"] == "tool_use":
            out["tools"][event["index"]] = [event["content_block"]["name"], ""]
        if kind == "content_block_delta":
            delta = event["delta"]
            out["content"] += delta.get("text", "")
            out["reasoning"] += delta.get("thinking", "")
            if "partial_json" in delta:
                out["tools"][event["index"]][1] += delta["partial_json"]
        if kind == "message_delta":
            out["finish"] = event["delta"].get("stop_reason")
        if kind == "response.completed" or kind == "response.incomplete":
            out["finish"], out["content"] = event["response"]["status"], [plain(item) for item in event["response"]["output"]]
            out["usage"] = event["response"].get("usage")
        out["usage"] = event.get("usage") or out["usage"]
    out["tools"] = [[name, readable(arguments)] for _, (name, arguments) in sorted(out["tools"].items())]
    return out


def readable(arguments):
    try:
        return json.loads(arguments)
    except (TypeError, ValueError):
        return arguments


def plain(value):
    """`value` without what differs between any two answers: identifiers, times and empty fields."""
    if isinstance(value, dict):
        kept = {k: plain(v) for k, v in value.items() if k not in ("id", "created", "created_at", "completed_at", "call_id", "item_id", "signature", "system_fingerprint", "logprob_start")}
        return {k: readable(v) if k == "arguments" else v for k, v in kept.items() if v not in (None, [], {}, "")}
    return [plain(v) for v in value] if isinstance(value, list) else value


def ask(url, path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    start, first, events = time.monotonic(), None, []
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            if not body.get("stream"):
                return {"status": reply.status, "answer": plain(json.load(reply)), "seconds": time.monotonic() - start}
            for line in reply:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    first = first or time.monotonic() - start
                    events.append(json.loads(line[5:]))
            return {"status": reply.status, "answer": plain(joined(events)), "events": len(events), "first": first, "seconds": time.monotonic() - start}
    except urllib.error.HTTPError as error:
        text = error.read().decode()
        return {"status": error.code, "error": text[:400], "seconds": time.monotonic() - start}


def same(a, b):
    a, b = (json.loads(pathlib.Path(p).read_text()) for p in (a, b))
    for answers in (a, b):  # the times of a request, which no two runs share
        for one in answers.values():
            if isinstance(one.get("answer"), dict):
                one["answer"].pop("metrics", None)
    differ = 0
    for name in a | b:
        x, y = a.get(name), b.get(name)
        if x is None or y is None:
            print(f"ONLY IN ONE  {name}")
        elif x["status"] != y["status"] or x.get("answer") != y.get("answer"):
            differ += 1
            print(f"DIFFERENT    {name}: {x['status']} {y['status']}")
            walk(x.get("answer", x.get("error")), y.get("answer", y.get("error")), "")
        elif "error" in x and x["error"] != y["error"]:
            print(f"other words  {name}: {x['status']}\n    A {x['error'][:200]}\n    B {y['error'][:200]}")
    print(f"{len(a)} requests, {differ} different")
    return differ


def walk(x, y, where):
    if isinstance(x, dict) and isinstance(y, dict):
        for key in x | y:
            walk(x.get(key), y.get(key), f"{where}.{key}")
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for k, (v, w) in enumerate(zip(x, y)):
            walk(v, w, f"{where}[{k}]")
    elif x != y:
        print(f"    {where}\n      A {json.dumps(x)[:300]}\n      B {json.dumps(y)[:300]}")


if __name__ == "__main__":
    if sys.argv[1] == "same":
        sys.exit(bool(same(*sys.argv[2:4])))
    url, out = sys.argv[2:4]
    images = sorted(p for p in pathlib.Path(sys.argv[4]).iterdir() if p.suffix in (".png", ".jpg", ".jpeg", ".webp")) if len(sys.argv) > 4 else []
    results = {}
    for name, path, body in cases(images):
        results[name] = reply = ask(url, path, body)
        digest = hashlib.sha256(json.dumps(reply.get("answer", reply.get("error")), sort_keys=True).encode()).hexdigest()[:10]
        print(f"{reply['status']} {digest} {reply['seconds']:6.2f} s  {name}", flush=True)
        pathlib.Path(out).write_text(json.dumps(results, indent=1) + "\n")
