#!/usr/bin/env python3
"""restored.py URL: the two functions that 0078 and 0079 bring back, with an engine. Under a minute.

1. /v1/responses gives the logprobs of its text, streamed or not, and both are the same.
2. A forced call of a tool that is not strict streams the list in its arguments while it is written."""

import http.client
import json
import math
import sys
import urllib.parse

URL = urllib.parse.urlsplit(sys.argv[1])
MODEL = "deepseek-v4.1-flash"


def post(path, body):
    connection = http.client.HTTPConnection(URL.hostname, URL.port, timeout=300)
    connection.request("POST", path, json.dumps({"model": MODEL, "temperature": 0, **body}).encode(), {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        sys.exit(f"{path}: {response.status} {response.read()[:400]!r}")
    if not body.get("stream"):
        return json.load(response)
    return [json.loads(line[5:]) for line in response if line.startswith(b"data:") and b"[DONE]" not in line]


def text_part(response):
    return next(part for item in response["output"] if item["type"] == "message" for part in item["content"] if part["type"] == "output_text")


asked = {"input": "Name three rivers in Europe, separated by commas.", "max_output_tokens": 400, "include": ["message.output_text.logprobs"], "top_logprobs": 3}
whole = text_part(post("/v1/responses", asked))
rows = whole["logprobs"]
assert rows and "".join(row["token"] for row in rows).startswith(whole["text"]), (whole["text"], [row["token"] for row in rows])
for row in rows:
    assert len(row["top_logprobs"]) == 3 and row["logprob"] <= 0 and math.isfinite(row["logprob"]), row
    assert row["bytes"] == list(row["token"].encode()), row
events = post("/v1/responses", {**asked, "stream": True})
streamed = [row for event in events if event["type"] == "response.output_text.delta" for row in event["logprobs"]]
done = text_part(next(event for event in events if event["type"] == "response.completed")["response"])
assert done["text"] == whole["text"]
assert [row["token"] for row in streamed] == [row["token"] for row in done["logprobs"]] == [row["token"] for row in rows]
assert not text_part(post("/v1/responses", {**asked, "include": [], "top_logprobs": 0})).get("logprobs")
print(f"logprobs on /v1/responses: {len(rows)} tokens, the same streamed and not streamed")

tool = {"type": "function", "function": {"name": "plan", "description": "Save a plan.", "parameters": {
    "type": "object", "required": ["steps"], "properties": {"steps": {"type": "array", "items": {"type": "object", "properties": {"title": {"type": "string"}, "minutes": {"type": "integer"}}}}}}}}
chat = {"messages": [{"role": "user", "content": "Plan the baking of a loaf of bread in eight steps."}], "tools": [tool], "max_tokens": 1500, "stream": True}
for name, choice in {"required": "required", "by name": {"type": "function", "function": {"name": "plan"}}}.items():
    chunks = post("/v1/chat/completions", {**chat, "tool_choice": choice})
    pieces = [call["function"]["arguments"] for chunk in chunks for c in chunk.get("choices", []) for call in c["delta"].get("tool_calls") or [] if (call.get("function") or {}).get("arguments")]
    steps = json.loads("".join(pieces))["steps"]
    longest = max(map(len, pieces)) / sum(map(len, pieces))
    print(f"forced call, {name}: {len(steps)} steps in {len(pieces)} pieces, the longest {longest:.0%} of the arguments")
    assert len(steps) > 1 and longest < 0.5, pieces
