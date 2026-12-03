#!/usr/bin/env python3
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8002"


def get_model_id():
    with urllib.request.urlopen(f"{BASE}/v1/models", timeout=15) as r:
        data = json.loads(r.read().decode())
    return data["data"][0]["id"]


def post_sse(path, payload):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": "dummy",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    events = []
    cur_event = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if not line:
                continue
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                d = line.split(":", 1)[1].strip()
                if d == "[DONE]":
                    events.append((cur_event or "done", "[DONE]"))
                else:
                    events.append((cur_event or "data", json.loads(d)))
    return events


def call_anthropic_stream(model, content):
    events = post_sse(
        "/v1/messages",
        {
            "model": model,
            "max_tokens": 16,
            "temperature": 0,
            "stream": True,
            "messages": [{"role": "user", "content": content}],
        },
    )
    start_u = None
    delta_u = None
    for ev, data in events:
        if not isinstance(data, dict):
            continue
        t = data.get("type") or ev
        if t == "message_start":
            start_u = data.get("message", {}).get("usage")
        elif t == "message_delta":
            delta_u = data.get("usage")
    assert start_u is not None, f"Missing message_start usage in events: {events[:3]}"
    assert delta_u is not None, f"Missing message_delta usage in events: {events[-3:]}"
    return start_u, delta_u


def check_anthropic_pair(label, start_u, delta_u):
    s_in = start_u.get("input_tokens")
    s_cr = start_u.get("cache_read_input_tokens")
    s_cc = start_u.get("cache_creation_input_tokens")
    d_in = delta_u.get("input_tokens")
    d_cr = delta_u.get("cache_read_input_tokens")
    d_cc = delta_u.get("cache_creation_input_tokens")
    total_d = (d_in or 0) + (d_cr or 0) + (d_cc or 0)
    total_s = (s_in or 0) + (s_cr or 0) + (s_cc or 0)
    # Exact Claude Code merge logic: delta.input_tokens || start.input_tokens
    cc_in = d_in if d_in else (s_in or 0)
    cc_cr = d_cr if d_cr else (s_cr or 0)
    cc_cc = d_cc if d_cc else (s_cc or 0)
    claude_code_total = cc_in + cc_cr + cc_cc
    print(
        f"[{label}] mod256={total_d % 256:3d} total={total_d} | "
        f"start=(in={s_in}, cr={s_cr}, cc={s_cc}, out={start_u.get('output_tokens')}) | "
        f"delta=(in={d_in}, cr={d_cr}, cc={d_cc}, out={delta_u.get('output_tokens')}) | "
        f"claude_code_merged={claude_code_total}"
    )
    assert s_in == d_in, f"{label}: start.input_tokens ({s_in}) != delta.input_tokens ({d_in})"
    assert s_cr == d_cr, f"{label}: start.cr ({s_cr}) != delta.cr ({d_cr})"
    assert s_cc == d_cc, f"{label}: start.cc ({s_cc}) != delta.cc ({d_cc})"
    assert total_s == total_d == claude_code_total, (
        f"{label}: mismatch total_s={total_s}, total_d={total_d}, claude_code={claude_code_total}"
    )
    return total_d, d_in, d_cr, d_cc


def main():
    model = get_model_id()
    print(f"Model: {model}")
    nonce = f"usagefix_{int(time.time() * 1000)}"
    words = [
        "apple", "river", "stone", "cloud", "forest", "bridge", "lantern", "harbor",
        "meadow", "quartz", "silver", "timber", "canyon", "velvet", "compass", "anchor",
    ]
    # ~520+ token unique prefix so at least two 256-token KV blocks exist
    prefix = f"Session {nonce}. " + " ".join(
        f"{words[i % len(words)]}_{i}" for i in range(180)
    ) + " Reply with OK only."

    # 1. Cold request
    s0, d0 = call_anthropic_stream(model, prefix + " alpha")
    tot0, in0, cr0, cc0 = check_anthropic_pair("COLD", s0, d0)

    # 2. Warm request with input_tokens > 0 (target ~40 mod 256)
    pad_warm = " ".join(words[i % len(words)] for i in range(40))
    s1, d1 = call_anthropic_stream(model, prefix + " " + pad_warm)
    tot1, in1, cr1, cc1 = check_anthropic_pair("WARM_IN_GT_0", s1, d1)
    assert (cr1 or 0) > 0, f"Expected cache_read > 0 on warm request, got {d1}"
    if (in1 or 0) == 0:
        s1, d1 = call_anthropic_stream(model, prefix + " " + pad_warm + " cat dog sun hat cup pen box map")
        tot1, in1, cr1, cc1 = check_anthropic_pair("WARM_IN_GT_0_RETRY", s1, d1)
    assert (in1 or 0) > 0, f"Expected input_tokens > 0, got {d1}"

    # 3. Warm request hitting exact boundary where input_tokens == 0 AND cache_creation > 0
    # First jump near next 256-token boundary after tot0 (+256 tokens so cache_creation > 0)
    extra_needed = ((256 - (tot0 % 256)) % 256) + 250
    filler_pool = [
        "cat", "dog", "sun", "hat", "cup", "pen", "box", "map",
        "red", "blue", "wind", "rain", "star", "leaf", "road", "hill",
    ]
    base_extra = [filler_pool[i % len(filler_pool)] for i in range(extra_needed)]
    hit_zero = False
    for step in range(25):
        trial = prefix + " " + " ".join(base_extra + [filler_pool[j % len(filler_pool)] for j in range(step)])
        st, dt = call_anthropic_stream(model, trial)
        tot_t, in_t, cr_t, cc_t = check_anthropic_pair(f"BOUNDARY_PROBE_{step}", st, dt)
        if in_t == 0 and (cr_t or 0) > 0 and (cc_t or 0) > 0:
            hit_zero = True
            print(
                f"PASS: Hit exact former 2x bug boundary! "
                f"prompt={tot_t}, start.in={st['input_tokens']}, delta.in={dt['input_tokens']}, "
                f"cr={cr_t}, cc={cc_t}, claude_code_merged={tot_t} (exact 1x)"
            )
            break
        # If we landed far from 256 boundary (1..240), jump straight to ~248 mod 256
        if 1 <= (tot_t % 256) <= 240 and step == 0:
            jump = 248 - (tot_t % 256)
            base_extra.extend(filler_pool[k % len(filler_pool)] for k in range(jump))

    assert hit_zero, "Failed to hit input_tokens==0 & cache_read>0 & cache_creation>0 boundary!"

    # 3b. Non-streaming /v1/messages sanity check on the exact boundary prompt
    req_ns = urllib.request.Request(
        f"{BASE}/v1/messages",
        data=json.dumps({
            "model": model,
            "max_tokens": 16,
            "temperature": 0,
            "stream": False,
            "messages": [{"role": "user", "content": trial}],
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": "dummy",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req_ns, timeout=120) as resp_ns:
        ns_data = json.loads(resp_ns.read().decode("utf-8"))
    ns_u = ns_data.get("usage", {})
    print(f"[ANTHROPIC_NONSTREAM] usage={ns_u}")
    assert ns_u.get("input_tokens") == 0, f"Expected non-stream input_tokens==0 on boundary, got {ns_u}"
    assert (ns_u.get("cache_read_input_tokens") or 0) > 0, f"Expected non-stream cache_read>0, got {ns_u}"

    # 4. OpenAI /v1/chat/completions streaming with continuous_usage_stats=True
    oai_events = post_sse(
        "/v1/chat/completions",
        {
            "model": model,
            "max_tokens": 16,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "messages": [{"role": "user", "content": prefix + " " + pad_warm}],
        },
    )
    usage_chunks = [d["usage"] for _, d in oai_events if isinstance(d, dict) and d.get("usage")]
    assert len(usage_chunks) >= 2, f"Expected >=2 usage chunks with continuous_usage_stats, got {len(usage_chunks)}"
    first_oai = usage_chunks[0]
    last_oai = usage_chunks[-1]
    print(f"[OAI_CONTINUOUS] first={first_oai}")
    print(f"[OAI_CONTINUOUS] last ={last_oai}")
    assert first_oai.get("prompt_tokens_details") is not None, "Missing prompt_tokens_details on first OAI chunk!"
    f_det = {k: v for k, v in first_oai["prompt_tokens_details"].items() if v is not None}
    l_det = {k: v for k, v in last_oai["prompt_tokens_details"].items() if v is not None}
    assert f_det == l_det, (
        f"OAI prompt_tokens_details mismatch: {first_oai['prompt_tokens_details']} vs {last_oai['prompt_tokens_details']}"
    )

    # 5. OpenAI /v1/chat/completions streaming with standard include_usage=True (continuous=False)
    oai_std_events = post_sse(
        "/v1/chat/completions",
        {
            "model": model,
            "max_tokens": 16,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prefix + " " + pad_warm}],
        },
    )
    std_usages = [d["usage"] for _, d in oai_std_events if isinstance(d, dict) and d.get("usage")]
    assert len(std_usages) == 1, f"Expected 1 usage chunk for standard include_usage, got {len(std_usages)}"
    print(f"[OAI_STANDARD]   final={std_usages[0]}")

    print("ALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
