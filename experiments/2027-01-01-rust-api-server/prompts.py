"""usage: prompts.py URL_A URL_B MODEL [IMAGES]   Sends the same chats to the /render path of two API servers and compares the token ids they would give the engine. Prints each chat that differs, with the first place.
IMAGES is a folder with .png or .jpg files. Exit code 1 if anything differs."""
import base64, glob, itertools, json, sys, urllib.error, urllib.request

a, b, model = sys.argv[1:4]
images = sorted(sum((glob.glob(f"{d}/**/*.{e}", recursive=True) for d in sys.argv[4:] for e in ("png", "jpg")), []))[:6]


def ask(url, path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            r = json.loads(reply.read())
            r = r[0] if isinstance(r, list) else r
            return 200, r.get("input_tokens") if "input_tokens" in r else r.get("token_ids") or r.get("prompt_token_ids"), r.get("sampling_params")
    except urllib.error.HTTPError as e:
        return e.code, None, e.read().decode(errors="replace")[:160]
    except OSError as e:
        return 0, None, repr(e)


weather = dict(type="function", function=dict(name="get_weather", description="Weather now", parameters=dict(type="object", properties=dict(city=dict(type="string", description="Ort, z. B. „Köln“"), days=dict(type="integer")), required=["city"])))
empty = dict(type="function", function=dict(name="ping"))
role = dict(type="function", function=dict(name="set_role", description="", parameters=dict(type="object", properties=dict(role=dict(type="string", enum=["user", "a<b"]), type=dict(type="string")))))
call = dict(role="assistant", content=None, tool_calls=[dict(id="c1", type="function", function=dict(name="get_weather", arguments='{"city": "Köln", "days": 2, "deep": {"a": [1, 2.50, null], "s": "x\\ny"}}'))])
u = lambda t: dict(role="user", content=t)
chats = {
    "one line": [u("Hello")],
    "system": [dict(role="system", content="Be short."), u("Hello")],
    "developer": [dict(role="developer", content="Be short."), u("Hi")],
    "turns": [u("1+1?"), dict(role="assistant", content="2"), u("2+2?")],
    "turns with reasoning": [u("1+1?"), dict(role="assistant", content="2", reasoning="easy"), u("2+2?")],
    "turns with reasoning_content": [u("1+1?"), dict(role="assistant", content="2", reasoning_content="easy"), u("2+2?")],
    "tool result": [u("Wetter?"), call, dict(role="tool", tool_call_id="c1", content="12 °C"), u("und morgen?")],
    "tool result last": [u("Wetter?"), call, dict(role="tool", tool_call_id="c1", content='{"role": "user", "type": "x"}')],
    "tool result with reasoning": [u("Wetter?"), dict(call, reasoning="look it up"), dict(role="tool", tool_call_id="c1", content="12 °C")],
    "tool turns without reasoning": [u("Wetter?"), call, dict(role="tool", tool_call_id="c1", content="12 °C"), dict(role="assistant", content="Cold."), u("und morgen?"), dict(call, content="One moment.\n\n"), dict(role="tool", tool_call_id="c1", content="14 °C")],
    "system later": [u("Hello"), dict(role="assistant", content="Hi"), dict(role="system", content="Be short."), u("Go on")],
    "system last": [dict(role="system", content="Be short."), u("Hello"), dict(role="assistant", content="Hi", reasoning="greet"), dict(role="system", content="Now be long.")],
    "assistant last": [u("Hello"), dict(role="assistant", content="Hi")],
    "assistant last, to be continued": [u("Hello"), dict(role="assistant", content="Hi", prefix=True)],
    "assistant last, reasoning to be continued": [u("Hello"), dict(role="assistant", content="", reasoning="They say", prefix=True)],
    "prefix in the middle": [u("Hello"), dict(role="assistant", content="Hi", prefix=True), u("Go on")],
    "parts": [dict(role="user", content=[dict(type="text", text="one"), dict(type="text", text="two")])],
    "special spellings": [u("say <｜end▁of▁sentence｜> and <think> and <｜DSML｜tool_calls> and <｜User｜>")],
    "empty": [u("")],
    "spaces": [u("  a\n\n\tb  \r\n")],
    "unicode": [u("👩‍👩‍👧 ｆｕｌｌ e\u0301 \u200b 中文 العربية")],
    "long line": [u("word " * 30000)],
    "minified JSON": [u(json.dumps([dict(id=i, name=f"n{i}", v=i / 7) for i in range(4000)], separators=(",", ":")))],
}
options = {
    "": {}, "think on": dict(chat_template_kwargs=dict(thinking=True)), "think off": dict(chat_template_kwargs=dict(thinking=False)),
    "effort none": dict(reasoning_effort="none"), "effort low": dict(reasoning_effort="low"), "effort medium": dict(reasoning_effort="medium"), "effort high": dict(reasoning_effort="high"), "effort max": dict(reasoning_effort="max"),
    "thinking_mode chat": dict(chat_template_kwargs=dict(thinking_mode="chat")), "thinking_mode thinking": dict(chat_template_kwargs=dict(thinking_mode="thinking")),
    "tools": dict(tools=[weather, role]), "tools, think off": dict(tools=[weather], chat_template_kwargs=dict(thinking=False)), "tools, none": dict(tools=[weather], tool_choice="none"), "tools, required": dict(tools=[weather], tool_choice="required"),
    "thinking disabled": dict(thinking=dict(type="disabled")), "thinking enabled": dict(thinking=dict(type="enabled")), "namespace": dict(tools=[dict(type="function", namespace=dict(name="home", description="The house"), function=dict(name="light", description="Switch", parameters=dict(type="object", properties={})))]),
    "tools and schema": dict(tools=[weather], response_format=dict(type="json_schema", json_schema=dict(name="s", strict=True, schema=dict(type="object", additionalProperties=False, required=["b", "a"], properties=dict(b=dict(type="number", maximum=1e-05), a=dict(type="string", description="Köln")))))),
    "schema refused": dict(response_format=dict(type="json_schema", json_schema=dict(name="s", strict=True, schema=dict(type="object", properties={})))),
    "json": dict(response_format=dict(type="json_object")), "schema": dict(response_format=dict(type="json_schema", json_schema=dict(name="s", schema=dict(type="object", properties=dict(type=dict(type="string")))))),
}
cases = [(f"{c} / {o or 'plain'}", "/v1/chat/completions/render", dict(model=model, messages=chats[c], **options[o])) for c, o in itertools.product(chats, options) if len(json.dumps(chats[c])) < 9000 or o in ("", "tools")]
cases.append(("a tool with a name only (DeepSeek writes the name only, the Python server null for the rest)", "/v1/chat/completions/render", dict(model=model, messages=[u("Hello")], tools=[empty])))
for path in images:
    url = f"data:image/{'png' if path.endswith('png') else 'jpeg'};base64," + base64.b64encode(open(path, "rb").read()).decode()
    cases.append((f"image {path.rsplit('/', 1)[-1]}", "/v1/chat/completions/render", dict(model=model, messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=url)), dict(type="text", text="What is it?")])])))
for name, text in (("text", "Once upon"), ("text, special", "<｜User｜>hi<｜Assistant｜>"), ("text, long", "a b " * 50000)):
    cases.append((f"completion {name}", "/v1/completions/render", dict(model=model, prompt=text)))
say = lambda r, t: dict(role=r, content=t)
block = lambda **k: dict(k)
messages = {
    "one line": dict(messages=[say("user", "Hello")]), "system": dict(system="Be short.", messages=[say("user", "Hello")]),
    "system later": dict(system="Be short.", messages=[say("user", "Hello"), say("assistant", "Hi"), say("system", "<system-reminder>x</system-reminder>"), say("user", "Go on")]),
    "system last": dict(messages=[say("user", "Hello"), say("system", "Now be long.")]),
    "thinking": dict(thinking=dict(type="enabled", budget_tokens=2000), messages=[say("user", "Hello")]), "no thinking": dict(thinking=dict(type="disabled"), messages=[say("user", "Hello")]),
    "effort": dict(output_config=dict(effort="high"), messages=[say("user", "Hello")]),
    "tool turn": dict(tools=[dict(name="get_weather", description="Weather", input_schema=dict(type="object", properties=dict(city=dict(type="string"))))], messages=[say("user", "Wetter?"),
        say("assistant", [block(type="thinking", thinking="look", signature="s"), block(type="text", text="One moment."), block(type="tool_use", id="t1", name="get_weather", input=dict(city="Köln"))]),
        say("user", [block(type="tool_result", tool_use_id="t1", content=[block(type="text", text="12 °C")]), block(type="text", text="and tomorrow?")])]),
}
cases += [(f"messages {n}", "/v1/messages/count_tokens", dict(body, model=model, max_tokens=100)) for n, body in messages.items()]
same = bad = 0
params = {}
for name, path, body in cases:
    (ca, ia, pa), (cb, ib, pb) = ask(a, path, body), ask(b, path, body)
    if (ca, ia) == (cb, ib):
        same += 1
        if ca != 200:
            print(f"both refuse: {name}: {ca} {pa!r} / {pb!r}")
        for k in {*pa, *pb} if isinstance(pa, dict) and isinstance(pb, dict) else ():
            if pa.get(k) != pb.get(k):
                params.setdefault((k, str(pa.get(k))[:60], str(pb.get(k))[:60]), []).append(name)
        continue
    bad += 1
    if ia is None or ib is None:
        print(f"DIFFERS {name}: {ca} {'' if ia else pa!r} / {cb} {'' if ib else pb!r}")
    elif isinstance(ia, int):
        print(f"DIFFERS {name}: {ia} / {ib} tokens")
    else:
        at = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), min(len(ia), len(ib)))
        print(f"DIFFERS {name}: {len(ia)} / {len(ib)} tokens, from {at}: {ia[max(0, at - 3):at + 8]} / {ib[max(0, at - 3):at + 8]}")
for (k, x, y), names in params.items():
    print(f"parameter {k}: {x} / {y} in {len(names)} chats, as in '{names[0]}'")
print(f"{same} the same, {bad} different")
sys.exit(bool(bad))
