"""Rebuild a lane's request bodies from RIPAL telemetry; check counts; dump one body.

usage: rebuild.py RAW.json LEVEL LANE PROMPT_TOKENS OUT.json
"""
import json, sys
raw_path, level, lane_no, want_prompt, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
raw = json.load(open(raw_path))
cfg = raw["config"]
system, tools = cfg["protocol"].get("system"), cfg["protocol"].get("tools")
lane = raw["runs"][level]["lanes"][lane_no - 1]
tel = lane["telemetry"]
messages = None
mismatch = checked = 0
target = None
responses = {}
for phase in ("warmup", "run"):
    for e in tel.get(phase) or []:
        t = e["type"]
        if t == "session_start":
            if not e.get("continued"):
                msgs = e["messages"]
                messages = [msgs[0]] + list(e.get("history") or []) + msgs[1:]
            else:
                messages.extend(e["messages"])
        elif t == "request":
            checked += 1
            if e.get("context_messages") is not None and e["context_messages"] != len(messages):
                mismatch += 1
                if mismatch <= 3:
                    print("count mismatch", phase, e["request_id"], e["context_messages"], len(messages))
            if phase == "run":
                responses[e["request_id"]] = (json.loads(json.dumps(messages)), e.get("params"))
        elif t == "response" and phase == "run":
            u = ((e.get("body") or {}).get("usage") or {})
            if u.get("prompt_tokens") == want_prompt and target is None:
                target = e["request_id"]
        elif t == "messages":
            messages.extend(e["messages"])
print(f"checked {checked} requests, {mismatch} count mismatches; system {bool(system)}, tools {len(tools or [])}")
print("config keys:", sorted(cfg.keys())[:40])
if target is None:
    sys.exit("no response with that prompt size")
msgs, params = responses[target]
body = {"max_tokens": params.get("max_tokens", 2048), "chat_template_kwargs": params.get("chat_template_kwargs"),
        "temperature": params.get("temperature"), "model": "deepseek-v4.1-flash",
        "messages": msgs, "tools": tools, "tool_choice": "auto", "parallel_tool_calls": False, "stream": True,
        "stream_options": {"include_usage": True}}
json.dump(body, open(out, "w"), ensure_ascii=False)
print("target", target, "messages", len(msgs), "params", params, "last roles", [m["role"] for m in msgs[-4:]])
