"""Step the server's tool-call grammar through RIPAL submissions and report what it masks.

Builds the structural tag the deployment builds for RIPAL's auto-mode requests (DeepSeek V4.1
DSML, tool_choice auto, parallel_tool_calls false, so FUNCTION strictness with non-strict tools),
compiles it with the same full-vocabulary TokenizerInfo vLLM's xgrammar backend uses, renders a
submission as the chat template would, tokenizes it, and at every token records how many
vocabulary entries the grammar allows and whether the next token is one of them.

usage: grammar_probe.py <model dir> <ripal result json> [out.json]
"""
import json, sys, statistics

import torch
import xgrammar as xgr
from transformers import AutoTokenizer

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam
from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag, limit_to_single_tool_call
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel

model_dir, ripal_path = sys.argv[1], sys.argv[2]
out_path = sys.argv[3] if len(sys.argv) > 3 else None


def tool(name, description, properties):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False}}}


# RIPAL's AUTO_TOOLS (realmark bf2ea3a, ripal.py)
AUTO_TOOLS = [
    tool("search_records", "Find the file containing an exact record ID.", {"id": {"type": "string"}}),
    tool("read_file", "Read a workspace file and its task-specific transformation instructions.",
         {"path": {"type": "string"}}),
    tool("submit_result", "Submit the transformed payload of the target record, with its file's submit_key.",
         {"id": {"type": "string"}, "revision": {"type": "integer"}, "text": {"type": "string"},
          "key": {"type": "string"}}),
]

tok = AutoTokenizer.from_pretrained(model_dir)
cfg = json.load(open(f"{model_dir}/config.json"))
V = cfg.get("vocab_size") or cfg["text_config"]["vocab_size"]
info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=V)
compiler = xgr.GrammarCompiler(info, max_threads=2)

tools = [ChatCompletionToolsParam(**t) for t in AUTO_TOOLS]
tag = get_model_structural_tag("deepseek_v4_1", tools, "auto", reasoning=False,
                               strict_level=ToolStrictLevel.FUNCTION)
limit_to_single_tool_call(tag)
ctx = compiler.compile_structural_tag(tag.model_dump_json())

DS = "｜DSML｜"


def render(args):
    params = []
    for k, v in args.items():
        is_str = isinstance(v, str)
        params.append(f'<{DS} parameter name="{k}" string="{"true" if is_str else "false"}">'
                      f'{v if is_str else json.dumps(v)}</{DS} parameter>')
    return (f'<{DS} calls>\n<{DS} invoke name="submit_result">\n' + "\n".join(params)
            + f'\n</{DS} invoke>\n</{DS} calls>')


def unpack(mask):
    w = mask[0].to(torch.int64) & 0xFFFFFFFF
    return (((w[:, None] >> torch.arange(32)) & 1).reshape(-1)[:V]).bool()


def probe(args):
    raw = render(args)
    ids = tok.encode(raw, add_special_tokens=False)
    m = xgr.GrammarMatcher(ctx)
    mask = xgr.allocate_token_bitmask(1, V)
    text_start = raw.index('name="text"')
    text_end = raw.index(f"</{DS} parameter>", text_start)
    pos, rows, refused = 0, [], []
    for i, t in enumerate(ids):
        m.fill_next_token_bitmask(mask)
        bits = unpack(mask)
        allowed = int(bits.sum())
        piece = tok.decode([t])
        in_text = text_start < pos < text_end
        ok = bool(bits[t])
        rows.append((i, piece, allowed, ok, in_text))
        if not ok:
            refused.append((i, piece))
            break
        m.accept_token(t)
        pos += len(piece)
    inside = [r[2] for r in rows if r[4]]
    blocked_sample = None
    if inside:
        # which tokens are refused mid-value: rebuild the mask at the middle of the text
        mid = [r for r in rows if r[4]][len(inside) // 2][0]
        m2 = xgr.GrammarMatcher(ctx)
        for t in ids[:mid]:
            m2.accept_token(t)
        m2.fill_next_token_bitmask(mask)
        refused_ids = (~unpack(mask)).nonzero().flatten().tolist()
        blocked_sample = {"count": len(refused_ids),
                          "first": [(j, tok.convert_ids_to_tokens(j)) for j in refused_ids[:40]],
                          "non_special": [(j, tok.convert_ids_to_tokens(j)) for j in refused_ids
                                          if j < len(tok) and not tok.convert_ids_to_tokens(j).startswith("<｜")][:40]}
    return {"tokens": len(ids), "text_tokens": len(inside),
            "allowed_in_text": {"min": min(inside) if inside else None,
                                "median": statistics.median(inside) if inside else None,
                                "max": max(inside) if inside else None},
            "refused": refused, "terminated": m.is_terminated(),
            "blocked_mid_text": blocked_sample,
            "lowest_in_text": sorted([(r[2], r[0], r[1]) for r in rows if r[4]])[:8]}


d = json.load(open(ripal_path))
cases = []
for lvl, run in d["runs"].items():
    for li, lane in enumerate(run["lanes"]):
        for e in lane["telemetry"]["run"]:
            if e["type"] != "messages":
                continue
            for x in e["messages"]:
                for tc in x.get("tool_calls") or []:
                    if tc["function"]["name"] == "submit_result":
                        try:
                            a = json.loads(tc["function"]["arguments"])
                        except Exception:
                            continue
                        cases.append((f"{lvl} L{li + 1} T{e.get('task')}", a))

print("vocab", V, "tokenizer", len(tok), "cases", len(cases))
short = [c for c in cases if len(c[1].get("text", "").split()) < 230][:6]
full = [c for c in cases if len(c[1].get("text", "").split()) >= 250][:6]
results = []
for name, a in short + full:
    r = probe(a)
    r["case"], r["words"] = name, len(a.get("text", "").split())
    results.append(r)
    print(json.dumps({k: r[k] for k in ("case", "words", "tokens", "text_tokens", "allowed_in_text", "refused",
                                        "terminated", "lowest_in_text")}, ensure_ascii=False))
print("blocked mid-text (first case):", json.dumps(results[0]["blocked_mid_text"], ensure_ascii=False)[:2000])
if out_path:
    json.dump(results, open(out_path, "w"), ensure_ascii=False, indent=1)
