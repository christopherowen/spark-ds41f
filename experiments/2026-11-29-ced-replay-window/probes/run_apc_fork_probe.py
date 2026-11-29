#!/usr/bin/env python3
"""
Ultra-lightweight (max_tokens=1, 0.00 RMB, <15s) read-only probe on node0:8002.
Compares WARM APC (attention.py:137 prefill_replay_window=128 -> ~150-380t Decoder SWA replay)
vs COLD1 & COLD2 (CED_WINDOW=2560 -> full 2560t Decoder SWA replay)
on real deepseek7 & deepseekapi2 Phase-1 high-entropy architectural fork points.
"""
import json
import math
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8002"
MODEL = "deepseek-v4.1-flash"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a bash command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Edit a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
]


def post_chat(messages, logprobs=True):
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": 1,
        "temperature": 0.0,
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": "max"},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 20
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def top20(resp):
    lp = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return {x["token"]: math.exp(x["logprob"]) for x in lp}


def sym_kl(p, q):
    keys = set(p) | set(q)
    eps = 1e-9
    kl_pq = sum(p.get(k, eps) * math.log(max(p.get(k, eps), eps) / max(q.get(k, eps), eps)) for k in keys)
    kl_qp = sum(q.get(k, eps) * math.log(max(q.get(k, eps), eps) / max(p.get(k, eps), eps)) for k in keys)
    return 0.5 * (kl_pq + kl_qp)


def make_msgs(sys_txt, base_msgs, salt_tag, think_prefix=None):
    msgs = [{"role": "system", "content": f"[{salt_tag}] {sys_txt}"}] + [dict(m) for m in base_msgs]
    if think_prefix is not None:
        msgs.append({
            "role": "assistant",
            "reasoning_content": think_prefix,
            "content": "",
            "prefix": True,
        })
    return msgs


def main():
    cases = json.loads(sys.stdin.read())
    run_id = int(time.time()) % 100000
    print(f"Running {len(cases)} real Phase-1 APC(128) vs Cold(2560) fork probes (run_id={run_id})...\n", flush=True)

    rows = []
    for i, c in enumerate(cases):
        tag_w = f"1{run_id:05d}{i:02d}"
        tag_c1 = f"2{run_id:05d}{i:02d}"
        tag_c2 = f"3{run_id:05d}{i:02d}"
        tp = c.get("think_prefix")

        # 1. Prime APC for WARM so all history up to ~150-350 tokens before end is cached
        if tp is None:
            prime_base = [dict(m) for m in c["messages"]]
            if prime_base and prime_base[-1].get("role") == "tool":
                prime_base[-1] = dict(prime_base[-1], content="prime_ok")
            prime_msgs = make_msgs(c["system"], prime_base, tag_w, None)
        else:
            cut_tp = tp[:-120].rstrip(" ") if len(tp) > 250 else None
            prime_msgs = make_msgs(c["system"], c["messages"], tag_w, cut_tp)
        post_chat(prime_msgs, logprobs=False)

        # 2. Measure WARM1 & WARM2 (APC hit -> attention.py:137 prefill_replay_window=128)
        r_w1 = post_chat(make_msgs(c["system"], c["messages"], tag_w, tp), logprobs=True)
        r_w2 = post_chat(make_msgs(c["system"], c["messages"], tag_w, tp), logprobs=True)
        # 3. Measure COLD1 & COLD2 (fresh same-length numeric salt -> CED_WINDOW=2560 full replay)
        r_c1 = post_chat(make_msgs(c["system"], c["messages"], tag_c1, tp), logprobs=True)
        r_c2 = post_chat(make_msgs(c["system"], c["messages"], tag_c2, tp), logprobs=True)

        pt_w = r_w1["usage"]["prompt_tokens"]
        cr_w = (r_w1["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        unc_w = pt_w - cr_w
        pt_c1 = r_c1["usage"]["prompt_tokens"]
        cr_c1 = (r_c1["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        pt_c2 = r_c2["usage"]["prompt_tokens"]
        cr_c2 = (r_c2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        assert pt_w == pt_c1 == pt_c2, f"Token length mismatch: {pt_w} vs {pt_c1} vs {pt_c2}"

        pw1, pw2, pc1, pc2 = top20(r_w1), top20(r_w2), top20(r_c1), top20(r_c2)
        kl_wself = sym_kl(pw1, pw2)
        kl_cself = sym_kl(pc1, pc2)
        kl_apc = sym_kl(pw1, pc1)
        top_w = sorted(pw1.items(), key=lambda x: -x[1])[:4]
        top_c1 = sorted(pc1.items(), key=lambda x: -x[1])[:4]
        same1 = (top_w[0][0] == top_c1[0][0])
        p1_c1 = top_c1[0][1]
        end_w = pw1.get("</think>", 0.0)
        end_c1 = pc1.get("</think>", 0.0)
        rows.append((c["name"], pt_w, cr_w, unc_w, p1_c1, same1, kl_wself, kl_cself, kl_apc, top_w, top_c1, end_w, end_c1))
        print(
            f"[{c['name']:24s}] pt={pt_w}=={pt_c1}=={pt_c2} cr_w={cr_w} unc_w={unc_w:3d} (cr_c={cr_c1}/{cr_c2}) | "
            f"p1={p1_c1:.3f} same1={str(same1):5s} | KL_wself={kl_wself:.5f} KL_cself={kl_cself:.5f} KL_apc={kl_apc:.5f} (vs_cself={kl_apc/max(kl_cself,1e-6):5.1f}x)",
            flush=True,
        )
        print(f"    WARM(128): {[(k, round(v,4)) for k,v in top_w]}", flush=True)
        print(f"    COLD(2560): {[(k, round(v,4)) for k,v in top_c1]}", flush=True)

    print("\n=== SUMMARY (0-token diff verified!) ===", flush=True)
    kls_ws = [r[6] for r in rows]
    kls_cs = [r[7] for r in rows]
    kls_a = [r[8] for r in rows]
    print(f"All N={len(rows)}: mean KL_wself={sum(kls_ws)/len(kls_ws):.5f}, mean KL_cself={sum(kls_cs)/len(kls_cs):.5f}, mean KL_apc={sum(kls_a)/len(kls_a):.5f}, max KL_apc={max(kls_a):.5f}, top1_flip={sum(1 for r in rows if not r[5])}/{len(rows)}")
    narrow = [r for r in rows if r[3] < 400]
    if narrow:
        print(f"Narrow APC replay (unc<400) N={len(narrow)}: mean KL_cself={sum(r[7] for r in narrow)/len(narrow):.5f}, mean KL_apc={sum(r[8] for r in narrow)/len(narrow):.5f}, top1_flip={sum(1 for r in narrow if not r[5])}/{len(narrow)}")


if __name__ == "__main__":
    main()
