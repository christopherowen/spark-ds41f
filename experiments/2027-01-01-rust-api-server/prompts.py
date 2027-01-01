"""usage: prompts.py URL_A URL_B MODEL [IMAGES]   Sends the same chats to the /render path of two API servers and compares the token ids they would give the engine. Prints each chat that differs, with the first place.
URL_A is the Python server, URL_B the Rust one. The Python server has no such path for /v1/messages and /v1/responses: its own code, which has to be importable here, turns the request into a chat.
IMAGES is a folder with .png or .jpg files; for these the data the model gets is compared too. Exit code 1 if anything differs, or if neither server answers a chat that should work."""
import base64, glob, itertools, json, sys, urllib.error, urllib.request

a, b, model = sys.argv[1:4]
images = sorted(sum((glob.glob(f"{d}/**/*.{e}", recursive=True) for d in sys.argv[4:] for e in ("png", "jpg")), []))[:6]


pictures = []  # of the last two requests


def chat_parts(x):
    """`x` with the parts of a Responses message spelt as those of a chat, which the Python server's chat code reads alike."""
    if isinstance(x, list):
        return [chat_parts(i) for i in x]
    if not isinstance(x, dict):
        return x
    if x.get("type") in ("input_text", "output_text"):
        return dict(type="text", text=x["text"])
    if x.get("type") == "input_image":
        return dict(type="image_url", image_url=dict(url=x["image_url"]))
    return {k: chat_parts(v) if k in ("content", "messages") else v for k, v in x.items()}


def as_chat(body):
    """A /v1/messages or /v1/responses request as the chat that the Python server makes of it."""
    if "input" in body:
        from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
        from vllm.entrypoints.openai.responses.utils import construct_input_messages
        from vllm.renderers.online_renderer import construct_tool_dicts
        request = ResponsesRequest(**body)
        tools, chat = construct_tool_dicts(request.template_tools(), request.tool_choice, exclude_tools_when_tool_choice_none=False), request.build_chat_params()
        kwargs = dict(chat.chat_template_kwargs)
        out = dict(model=body["model"], messages=construct_input_messages(request_instructions=request.instructions, request_input=request.input), add_generation_prompt=kwargs.pop("add_generation_prompt"), continue_final_message=kwargs.pop("continue_final_message"), chat_template_kwargs=kwargs)
        if tools:
            out.update(tools=tools, tool_choice=chat.tool_choice if isinstance(chat.tool_choice, str) else "auto")
        if chat.reasoning_effort is not None:
            out["reasoning_effort"] = chat.reasoning_effort
        return chat_parts(json.loads(json.dumps(out, default=lambda x: x.model_dump(mode="json", exclude_none=True) if hasattr(x, "model_dump") else list(x))))
    from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
    chat = AnthropicServingMessages.to_chat_completion_request(AnthropicMessagesRequest(**body)).model_dump(mode="json", exclude_none=True, exclude_unset=True)
    chat.pop("structured_outputs", None)  # says what response_format says, and comes back out of JSON empty
    return chat


def ask(url, path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            r = json.loads(reply.read())
            r = r[0] if isinstance(r, list) else r
            pictures.append(r.get("features"))
            return 200, r.get("token_ids") or r.get("prompt_token_ids"), r.get("sampling_params")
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
    "developer later": [u("Hello"), dict(role="assistant", content="Hi"), dict(role="developer", content="Be short."), u("Go on")],
    "developer last": [u("Hello"), dict(role="assistant", content="Hi"), dict(role="developer", content="Be short.")],
    "two systems later": [dict(role="system", content="A"), u("Hello"), dict(role="system", content="B"), dict(role="assistant", content="Hi"), dict(role="system", content="C"), dict(role="system", content="D"), u("Go on")],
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


def same_pictures(x, y):
    """Whether both servers give the model the same numbers for the images of a chat."""
    import torch
    from vllm.entrypoints.scale_out.token_in_token_out.mm_features import decode_mm_kwargs_item as decode
    places = [{m: [(p["offset"], p["length"]) for p in ps] for m, ps in f["mm_placeholders"].items()} for f in (x, y)]
    alike = places[0] == places[1]
    if not alike:
        print("   places", places)
    for modality in x["kwargs_data"]:
        for one, two in zip(x["kwargs_data"][modality], y["kwargs_data"][modality], strict=True):
            one, two = ({k: v for k, v in decode(i).get_data().items() if k not in ("patches_per_image", "types_per_image")} for i in (one, two))  # those two only split a batch again
            if one["patches"].dtype == torch.uint8:  # raw pixels, which the GPU normalises: here as DeepSeek does it
                one["patches"] = ((one["patches"].float() / 255 - 0.5) / 0.5).to(two["patches"].dtype)
            for key in {*one, *two}:
                v, w = one.get(key), two.get(key)
                if isinstance(v, torch.Tensor) and isinstance(w, torch.Tensor) and v.shape == w.shape:
                    far = (v.double() - w.double()).abs()
                    if far.max() > 0 or v.dtype != w.dtype:
                        alike = False
                        print(f"   {key}: {tuple(v.shape)} {v.dtype} {w.dtype}, {(far > 0).double().mean():.2%} of the numbers differ, by {far.mean():.3g} on average and {far.max():.3g} at most; they go from {v.min():.3g} to {v.max():.3g}")
                elif not (v is w or (type(v) is type(w) and not isinstance(v, torch.Tensor) and v == w)):
                    alike = False
                    print(f"   {key}: {getattr(v, 'shape', v)} / {getattr(w, 'shape', w)}")
    return alike


say = lambda r, t: dict(role=r, content=t)
block = lambda **k: dict(k)
TOOL = dict(name="get_weather", description="Weather", input_schema=dict(type="object", properties=dict(city=dict(type="string"))))
messages = {
    "one line": dict(messages=[say("user", "Hello")]), "system": dict(system="Be short.", messages=[say("user", "Hello")]),
    "system later": dict(system="Be short.", messages=[say("user", "Hello"), say("assistant", "Hi"), say("system", "<system-reminder>x</system-reminder>"), say("user", "Go on")]),
    "system last": dict(messages=[say("user", "Hello"), say("system", "Now be long.")]),
    "system first": dict(messages=[say("system", "Be short."), say("user", "Hello")]),
    "systems around tools (the Python server glues the two parts of a later one together)": dict(system=[block(type="text", text="x-anthropic-billing-header: cc_version=1"), block(type="text", text="Be short."), block(type="text", text="And kind.")], tools=[TOOL], messages=[say("user", [block(type="text", text="<system-reminder>a</system-reminder>"), block(type="text", text="Wetter?")]),
        say("system", "Reminder one."), say("assistant", [block(type="text", text="Look."), block(type="tool_use", id="t1", name="get_weather", input=dict(city="Köln"))]), say("user", [block(type="tool_result", tool_use_id="t1", content="12 °C")]),
        say("system", [block(type="text", text="Reminder two."), block(type="text", text="Reminder three.")]), say("assistant", "12 degrees."), say("user", "Thanks"), say("system", "Reminder four.")]),
    "two calls": dict(tools=[TOOL], messages=[say("user", "Wetter?"), say("assistant", [block(type="tool_use", id="t1", name="get_weather", input=dict(city="Köln")), block(type="tool_use", id="t2", name="get_weather", input=dict(city="Oslo"))]),
        say("user", [block(type="tool_result", tool_use_id="t2", content="3 °C"), block(type="tool_result", tool_use_id="t1", content="12 °C", is_error=True)])]),
    "header and text in one block (the Python server drops the text too)": dict(system=[block(type="text", text="x-anthropic-billing-header: cc_version=1\nBe short.")], messages=[say("user", "Hello")]),
    "prefill (the Python server closes it and starts a new turn)": dict(messages=[say("user", "Hello"), say("assistant", "Hi there, my")]), "prefill, thinking (the same)": dict(thinking=dict(type="enabled", budget_tokens=2000), messages=[say("user", "Hello"), say("assistant", "Hi there, my")]),
    "ends with a call": dict(tools=[TOOL], messages=[say("user", "Wetter?"), say("assistant", [block(type="text", text="Look."), block(type="tool_use", id="t1", name="get_weather", input=dict(city="Köln"))])]),
    "tool removed": dict(tools=[TOOL, dict(TOOL, name="other")], messages=[say("user", "Hello"), say("system", [block(type="text", text="One less."), block(type="tool_removal", tool=dict(type="tool_reference", name="other"))]), say("user", "Go on")]),
    "tool choice any": dict(tools=[TOOL], tool_choice=dict(type="any"), messages=[say("user", "Hello")]), "tool choice none": dict(tools=[TOOL], tool_choice=dict(type="none"), messages=[say("user", "Hello")]), "tool choice tool": dict(tools=[TOOL], tool_choice=dict(type="tool", name="get_weather"), messages=[say("user", "Hello")]),
    "adaptive": dict(thinking=dict(type="adaptive"), messages=[say("user", "Hello")]), "schema": dict(output_config=dict(format=dict(type="json_schema", schema=dict(type="object", properties=dict(a=dict(type="string")), required=["a"], additionalProperties=False))), messages=[say("user", "Hello")]),
    "redacted thinking": dict(messages=[say("user", "Hello"), say("assistant", [block(type="redacted_thinking", data="x"), block(type="text", text="Hi")]), say("user", "Go on")]),
    "empty result": dict(tools=[TOOL], messages=[say("user", "Wetter?"), say("assistant", [block(type="tool_use", id="t1", name="get_weather", input={})]), say("user", [block(type="tool_result", tool_use_id="t1")])]),
    "thinking": dict(thinking=dict(type="enabled", budget_tokens=2000), messages=[say("user", "Hello")]), "no thinking": dict(thinking=dict(type="disabled"), messages=[say("user", "Hello")]),
    "effort": dict(output_config=dict(effort="low"), messages=[say("user", "Hello")]), "effort max": dict(output_config=dict(effort="max"), messages=[say("user", "Hello")]),
    "tool turn": dict(tools=[dict(name="get_weather", description="Weather", input_schema=dict(type="object", properties=dict(city=dict(type="string"))))], messages=[say("user", "Wetter?"),
        say("assistant", [block(type="thinking", thinking="look", signature="s"), block(type="text", text="One moment."), block(type="tool_use", id="t1", name="get_weather", input=dict(city="Köln"))]),
        say("user", [block(type="tool_result", tool_use_id="t1", content=[block(type="text", text="12 °C")]), block(type="text", text="and tomorrow?")])]),
}
if images:
    picture = base64.b64encode(open(images[0], "rb").read()).decode()
    messages["image in a result"] = dict(tools=[TOOL], messages=[say("user", "Wetter?"), say("assistant", [block(type="tool_use", id="t1", name="get_weather", input=dict(city="Köln"))]),
        say("user", [block(type="tool_result", tool_use_id="t1", content=[block(type="text", text="12 °C"), block(type="image", source=dict(type="base64", media_type="image/png", data=picture))])])])
    messages["image"] = dict(messages=[say("user", [block(type="image", source=dict(type="base64", media_type="image/png", data=picture)), block(type="text", text="What is it?")])])
    cases.append(("image in a result", "/v1/chat/completions/render", dict(model=model, tools=[weather], messages=[u("Wetter?"), call, dict(role="tool", tool_call_id="c1", content=[dict(type="text", text="12 °C"), dict(type="image_url", image_url=dict(url="data:image/png;base64," + picture))])])))
cases += [(f"messages {n}", "/v1/messages/render", dict(body, model=model, max_tokens=4000)) for n, body in messages.items()]
FUNCTION = dict(type="function", name="get_weather", description="Weather", strict=False, parameters=dict(type="object", properties=dict(city=dict(type="string"))))
turn = lambda role, *texts: dict(type="message", role=role, content=[dict(type="output_text" if role == "assistant" else "input_text", text=t) for t in texts])
calls = [dict(type="reasoning", id="r1", summary=[], content=[dict(type="reasoning_text", text="look")]), dict(type="function_call", call_id="c1", name="get_weather", arguments='{"city": "Köln"}'), dict(type="function_call_output", call_id="c1", output="12 °C")]
responses = {
    "text": dict(input="Hello"), "instructions": dict(instructions="Be short.", input="Hello"), "messages": dict(input=[turn("user", "Hello"), turn("assistant", "Hi"), turn("user", "Go on")]),
    "plain roles": dict(input=[dict(role="system", content="Be short."), dict(role="user", content="Hello"), dict(role="assistant", content="Hi"), dict(role="user", content="Go on")]),
    "developer": dict(instructions="Be short.", input=[turn("developer", "Rules.", "More rules."), turn("user", "<environment>x</environment>"), turn("user", "Hello")]),
    "developer later": dict(instructions="Be short.", input=[turn("developer", "Rules."), turn("user", "Hello"), turn("assistant", "Hi"), turn("developer", "New rules."), turn("user", "Go on")]),
    "calls": dict(instructions="Be short.", tools=[FUNCTION], input=[turn("user", "Wetter?"), *calls]), "calls, later": dict(instructions="Be short.", tools=[FUNCTION], input=[turn("user", "Wetter?"), *calls, turn("assistant", "12 degrees."), turn("user", "Thanks")]),
    "two calls": dict(tools=[FUNCTION], input=[turn("user", "Wetter?"), calls[1], dict(calls[1], call_id="c2", arguments='{"city": "Oslo"}'), dict(calls[2], call_id="c2", output="3 °C"), calls[2]]),
    "custom tool": dict(tools=[FUNCTION, dict(type="custom", name="apply_patch", description="Edit files")], input=[turn("user", "Hello")]),
    "custom tool, grammar": dict(tools=[dict(type="custom", name="apply_patch", description="Edit files", format=dict(type="grammar", syntax="lark", definition='start: "*** Begin Patch" LF')), dict(type="custom", name="exec", description="Run it", format=dict(type="text"))], input=[turn("user", "Hello")]),
    "custom tool, used": dict(tools=[dict(type="namespace", name="fs", description="Files", tools=[dict(type="custom", name="patch", description="Edit files"), FUNCTION])], input=[turn("user", "Go"), dict(type="custom_tool_call", call_id="c1", name="patch", namespace="fs", input='*** Begin "ä"\n+x\\\n'), dict(type="custom_tool_call_output", call_id="c1", output="done")]),
    "additional tools": dict(input=[dict(type="additional_tools", role="developer", tools=[FUNCTION, dict(type="custom", name="exec", description="Run it")]), turn("user", "Hello")]),
    "tool search": dict(tools=[dict(type="tool_search", execution="client"), dict(FUNCTION, defer_loading=True)], input=[turn("user", "Hello")]),
    "no thinking": dict(reasoning=dict(effort="none"), input="Hello"), "low": dict(reasoning=dict(effort="low"), input="Hello"), "high": dict(reasoning=dict(effort="high"), tools=[FUNCTION], input="Hello"),
    "schema (only the Rust server puts it into the prompt, as for chats)": dict(input="Hello", text=dict(format=dict(type="json_schema", name="a", schema=dict(type="object", properties=dict(a=dict(type="string")), required=["a"], additionalProperties=False)))),
}
if images:
    responses["image"] = dict(input=[dict(type="message", role="user", content=[dict(type="input_image", image_url="data:image/png;base64," + picture), dict(type="input_text", text="What is it?")])])
    responses["image in a result"] = dict(tools=[FUNCTION], input=[turn("user", "Wetter?"), calls[1], dict(calls[2], output=[dict(type="input_text", text="12 °C"), dict(type="input_image", image_url="data:image/png;base64," + picture)])])
cases += [(f"responses {n}", "/v1/responses/render", dict(body, model=model, max_output_tokens=100)) for n, body in responses.items()]
same = bad = 0
params = {}
for name, path, body in cases:
    pictures.clear()
    try:
        first = (a, "/v1/chat/completions/render", as_chat(body)) if "messages/" in path or "responses/" in path else (a, path, body)
    except Exception as e:  # its own code refuses the request or has moved: not compared, and so not the same
        bad += 1
        print(f"NOT COMPARED {name}: {type(e).__name__} {str(e)[:200]!r}")
        continue
    (ca, ia, pa), (cb, ib, pb) = ask(*first), ask(b, path, body)
    if any(pictures) and not same_pictures(*pictures):
        bad += 1
        print(f"OTHER IMAGE DATA {name}")
    if 404 in (ca, cb):
        bad += 1
        print(f"NO SUCH PATH {name}: {ca} / {cb}")
    elif (ca, ia) == (cb, ib):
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
