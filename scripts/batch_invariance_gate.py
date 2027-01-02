#!/usr/bin/env python3
"""Multi-mode temperature-0 solo-vs-batch burst invariance gate and Sonar model comparator.

Covers the four verification paths that single-mode gates miss:
1. `_verify_greedily` (`W_q`-screened BF16 head, `--no-logprobs` via `return_token_ids: true`):
   - `plain_nothink`: 16 short fact, JSON-text, and arithmetic prompts, thinking off, natural EOS;
   - `plain_think`: thinking on (`max_tokens=2048`), natural EOS after `</think>`;
   - `shared_prefix`: all 16 prompts sharing a 4,096-token common prefix (concurrent prefix-cache hit).
2. Full-vocab `RejectionSampler` (`logprobs: true, top_logprobs: 5`):
   - `plain_nothink_logprobs`: records top-2 logprob margin at every token to classify near-ties vs data bugs.
3. Structured-output grammar bitmask over `1 + num_drafts` rows (`response_format: json_schema`):
   - `json_nothink` and `json_think` (post-`</think>` grammar activation).
4. `_verify_coupled` (`CERT=2`) on `T=0` `stock` slots co-batched with `T > 0` `stock` and `lite` streams:
   - `mixed_sampled`: 16 `T=0` prompts burst alongside active `T=0.8` `stock` and `lite` background streams.

Also provides `--compare-sonar-model SOLO1 SOLO2 BATCH1 [BATCH2 ...]` to verify 256-prompt
`scripts/sonar_model.py --no-score` solo (`-c 1` x 2) vs batched (`-c 16` x 3) identity.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ALL_SCENARIOS = (
    "plain_nothink",
    "plain_nothink_logprobs",
    "plain_think",
    "json_nothink",
    "json_think",
    "shared_prefix",
    "mixed_sampled",
)

STRICT_ANSWER_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "deterministic_check",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "answer": {"type": "string"},
                "numeric_value": {"type": ["integer", "null"]},
            },
            "required": ["topic", "answer", "numeric_value"],
            "additionalProperties": False,
        },
    },
}

PROMPTS_16: tuple[tuple[str, str], ...] = (
    ("fact_01", "State the atomic number and chemical symbol of tungsten in one sentence."),
    ("fact_02", "Name the treaty that ended the Thirty Years' War and the year it was signed."),
    ("fact_03", "What HTTP status code means 'Precondition Failed', and what RFC header triggers it?"),
    ("fact_04", "Give the exact byte length of an IPv6 header without extension headers."),
    ("fact_05", "Which planet in our solar system has the highest mean density, and what is its orbital position from the Sun?"),
    ("fact_06", "Name the algorithm Tarjan published in 1972 for directed graphs and state its asymptotic time complexity."),
    ("math_01", "Compute 37 * 43 + 19 * 29. Show the two products and the final integer."),
    ("math_02", "Find the greatest common divisor of 2520 and 1980, then divide their least common multiple by 100."),
    ("math_03", "What is the sum of the first 12 prime numbers? List them and give the exact total."),
    ("math_04", "Solve for x: 7x - 19 = 3x + 45. Give x and verify both sides."),
    ("math_05", "Evaluate (2^10 - 3^5) * 4. State the intermediate values and final integer."),
    ("json_01", "Return a JSON object with keys topic='rdma', answer='RoCEv2 uses UDP destination port 4791', and numeric_value=4791."),
    ("json_02", "Return a JSON object with keys topic='ieee754_bf16', answer='1 sign bit, 8 exponent bits, 7 fraction bits', and numeric_value=16."),
    ("json_03", "Return a JSON object with keys topic='tcp_fin', answer='FIN occupies one sequence number', and numeric_value=1."),
    ("json_04", "Return a JSON object with keys topic='sha256_digest', answer='256 bits or 32 bytes', and numeric_value=32."),
    ("json_05", "Return a JSON object with keys topic='euler_characteristic_torus', answer='V - E + F = 0 for a torus', and numeric_value=0."),
)


def build_shared_prefix(approx_tokens: int = 4096) -> str:
    lines = max(64, approx_tokens // 16)
    body = "\n".join(
        f"[shared-context row={i:04d}] Register k={(i * 17) % 257:03d} m={(i * 31) % 509:03d} checksum=stable."
        for i in range(lines)
    )
    return (
        "Reference context (ignore unless asked directly; answer only the final question concisely):\n"
        + body
        + "\n\nFinal question: "
    )


def normalize_base_url(url: str) -> str:
    u = url.rstrip("/")
    return u if u.endswith("/v1") else f"{u}/v1"


def fetch_served_models(base_url: str) -> set[str]:
    with urllib.request.urlopen(f"{base_url}/models", timeout=30.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m}


def call_chat(
    base_url: str,
    *,
    model: str,
    prompt: str,
    thinking: bool,
    json_mode: bool,
    with_logprobs: bool,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"thinking": thinking},
    }
    if seed is not None:
        payload["seed"] = seed
    if json_mode:
        payload["response_format"] = STRICT_ANSWER_SCHEMA
    if with_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 5
    else:
        # Keeps Sampler.get_logprobs_dims(...) == None so _verify_greedily / _verify_coupled run!
        payload["return_token_ids"] = True

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    full_text = f"<think>{reasoning}</think>{content}" if reasoning else content

    token_ids = choice.get("token_ids")
    top_margins: list[float | None] = []
    if with_logprobs:
        lp_content = ((choice.get("logprobs") or {}).get("content")) or []
        if token_ids is None:
            token_ids = [entry.get("token_id", entry.get("token")) for entry in lp_content]
        for entry in lp_content:
            tops = entry.get("top_logprobs") or []
            if len(tops) >= 2 and tops[0].get("logprob") is not None and tops[1].get("logprob") is not None:
                top_margins.append(round(float(tops[0]["logprob"]) - float(tops[1]["logprob"]), 6))
            else:
                top_margins.append(None)

    return {
        "response_id": body.get("id"),
        "finish_reason": choice.get("finish_reason"),
        "token_ids": list(token_ids) if isinstance(token_ids, list) else None,
        "text": full_text,
        "content": content,
        "reasoning": reasoning,
        "completion_tokens": (body.get("usage") or {}).get("completion_tokens"),
        "top_margins": top_margins,
    }


def first_diff_index(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int | None:
    limit = min(len(seq_a), len(seq_b))
    for i in range(limit):
        if seq_a[i] != seq_b[i]:
            return i
    if len(seq_a) != len(seq_b):
        return limit
    return None


def responses_equal(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, int | None, str]:
    if a.get("token_ids") is not None and b.get("token_ids") is not None:
        idx = first_diff_index(a["token_ids"], b["token_ids"])
        return idx is None and a["text"] == b["text"], idx, "token_ids"
    idx = first_diff_index(a["text"], b["text"])
    return idx is None, idx, "text"


def scenario_params(name: str) -> dict[str, Any]:
    if name == "plain_nothink":
        return dict(thinking=False, json_mode=False, with_logprobs=False, shared_prefix=False, mixed=False, max_tokens=2048)
    if name == "plain_nothink_logprobs":
        return dict(thinking=False, json_mode=False, with_logprobs=True, shared_prefix=False, mixed=False, max_tokens=2048)
    if name == "plain_think":
        return dict(thinking=True, json_mode=False, with_logprobs=False, shared_prefix=False, mixed=False, max_tokens=4096)
    if name == "json_nothink":
        return dict(thinking=False, json_mode=True, with_logprobs=False, shared_prefix=False, mixed=False, max_tokens=2048)
    if name == "json_think":
        return dict(thinking=True, json_mode=True, with_logprobs=False, shared_prefix=False, mixed=False, max_tokens=4096)
    if name == "shared_prefix":
        return dict(thinking=False, json_mode=False, with_logprobs=False, shared_prefix=True, mixed=False, max_tokens=2048)
    if name == "mixed_sampled":
        return dict(thinking=False, json_mode=False, with_logprobs=False, shared_prefix=False, mixed=True, max_tokens=2048)
    raise ValueError(f"unknown scenario {name!r}")


def run_live_gate(args: argparse.Namespace, *, emit_summary: bool = True) -> tuple[int, dict[str, Any]]:
    base_url = normalize_base_url(args.url)
    served = fetch_served_models(base_url)
    model = args.model or "deepseek-v4.1-flash"
    has_lite = "deepseek-v4.1-flash-lite" in served

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    for s in scenarios:
        scenario_params(s)

    prefix_str = build_shared_prefix(args.shared_prefix_tokens)
    mismatch_dir = Path(args.mismatch_dir) if args.mismatch_dir else None
    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    rng = random.Random(args.seed)

    total_solo_pairs = 0
    total_batch_compared = 0
    total_solo_mismatches = 0
    total_batch_mismatches = 0
    total_truncated = 0
    scenario_summaries: dict[str, dict[str, Any]] = {}
    saved_mismatches: list[str] = []
    logprob_margins_by_prompt: dict[str, list[float | None]] = {}

    def save_mismatch(kind: str, scenario: str, pid: str, prompt: str, solo: dict, other: dict,
                      diff_idx: int | None, compare_basis: str, repeat: int, pos: int) -> None:
        nonlocal mismatch_dir
        if mismatch_dir is None:
            mismatch_dir = Path("results/private/determinism/invariance-mismatches")
        mismatch_dir.mkdir(parents=True, exist_ok=True)
        margins = solo.get("top_margins") or logprob_margins_by_prompt.get(pid) or []
        margin_at_diff = margins[diff_idx] if (diff_idx is not None and diff_idx < len(margins)) else None
        rec = {
            "model": model,
            "kind": kind,
            "scenario": scenario,
            "prompt_id": pid,
            "prompt": prompt,
            "repeat": repeat,
            "burst_position": pos,
            "compare_basis": compare_basis,
            "first_diff_index": diff_idx,
            "top_logprob_margin_at_diff": margin_at_diff,
            "solo_finish_reason": solo.get("finish_reason"),
            "other_finish_reason": other.get("finish_reason"),
            "solo_tokens": solo.get("token_ids"),
            "other_tokens": other.get("token_ids"),
            "solo_text": solo.get("text"),
            "other_text": other.get("text"),
        }
        fname = f"{model_tag}-{scenario}-{kind}-r{repeat:02d}-pos{pos:02d}-{pid}.json"
        fpath = mismatch_dir / fname
        fpath.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        saved_mismatches.append(str(fpath))

    for sname in scenarios:
        cfg = scenario_params(sname)
        prompts = [
            (pid, (prefix_str + text) if cfg["shared_prefix"] else text)
            for pid, text in PROMPTS_16[: args.num_prompts]
        ]

        # 1. Solo pass 1 & solo pass 2 (c=1)
        solo_1: dict[str, dict[str, Any]] = {}
        solo_2: dict[str, dict[str, Any]] = {}
        s_solo_mismatches = 0
        s_truncated = 0
        for pid, ptext in prompts:
            r1 = call_chat(
                base_url,
                model=model,
                prompt=ptext,
                thinking=cfg["thinking"],
                json_mode=cfg["json_mode"],
                with_logprobs=cfg["with_logprobs"],
                max_tokens=cfg["max_tokens"],
            )
            solo_1[pid] = r1
            if cfg["with_logprobs"] and r1.get("top_margins"):
                logprob_margins_by_prompt[pid] = r1["top_margins"]
            if r1.get("finish_reason") != "stop":
                s_truncated += 1

        for pid, ptext in prompts:
            r2 = call_chat(
                base_url,
                model=model,
                prompt=ptext,
                thinking=cfg["thinking"],
                json_mode=cfg["json_mode"],
                with_logprobs=cfg["with_logprobs"],
                max_tokens=cfg["max_tokens"],
            )
            solo_2[pid] = r2
            if r2.get("finish_reason") != "stop":
                s_truncated += 1
            total_solo_pairs += 1
            eq, diff_idx, basis = responses_equal(solo_1[pid], r2)
            if not eq:
                s_solo_mismatches += 1
                save_mismatch("solo_vs_solo", sname, pid, ptext, solo_1[pid], r2, diff_idx, basis, 0, 0)

        # 2. Shuffled c=N bursts (plus background T>0 / lite streams in mixed_sampled!)
        s_batch_mismatches = 0
        s_batch_compared = 0
        for rep in range(args.repeats):
            order = list(prompts)
            rng.shuffle(order)
            bg_workers = 6 if cfg["mixed"] else 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(order) + bg_workers) as ex:
                bg_futs = []
                if cfg["mixed"]:
                    for bi in range(4):
                        bg_futs.append(
                            ex.submit(
                                call_chat,
                                base_url,
                                model=model,
                                prompt=f"Write a 6-sentence technical paragraph on network topic #{rep * 10 + bi}.",
                                thinking=False,
                                json_mode=False,
                                with_logprobs=False,
                                max_tokens=220,
                                temperature=0.8,
                                seed=9000 + rep * 10 + bi,
                            )
                        )
                    if has_lite:
                        for li in range(2):
                            bg_futs.append(
                                ex.submit(
                                    call_chat,
                                    base_url,
                                    model="deepseek-v4.1-flash-lite",
                                    prompt=f"List 12 prime numbers above {100 + rep * 10 + li}.",
                                    thinking=False,
                                    json_mode=False,
                                    with_logprobs=False,
                                    max_tokens=180,
                                    temperature=0.0 if li == 0 else 0.7,
                                    seed=None if li == 0 else (7000 + rep),
                                )
                            )
                futs = [
                    (
                        pos,
                        pid,
                        ptext,
                        ex.submit(
                            call_chat,
                            base_url,
                            model=model,
                            prompt=ptext,
                            thinking=cfg["thinking"],
                            json_mode=cfg["json_mode"],
                            with_logprobs=cfg["with_logprobs"],
                            max_tokens=cfg["max_tokens"],
                        ),
                    )
                    for pos, (pid, ptext) in enumerate(order)
                ]
                for pos, pid, ptext, fut in futs:
                    rb = fut.result()
                    s_batch_compared += 1
                    total_batch_compared += 1
                    if rb.get("finish_reason") != "stop":
                        s_truncated += 1
                    eq, diff_idx, basis = responses_equal(solo_1[pid], rb)
                    if not eq:
                        s_batch_mismatches += 1
                        save_mismatch("solo_vs_batch", sname, pid, ptext, solo_1[pid], rb, diff_idx, basis, rep, pos)
                for bf in bg_futs:
                    _ = bf.result()

        total_solo_mismatches += s_solo_mismatches
        total_batch_mismatches += s_batch_mismatches
        total_truncated += s_truncated
        digest = hashlib.sha256(
            json.dumps(
                [(pid, solo_1[pid].get("token_ids"), solo_1[pid].get("text")) for pid, _ in prompts],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        row = {
            "scenario": sname,
            "prompts": len(prompts),
            "repeats": args.repeats,
            "solo_mismatches": s_solo_mismatches,
            "batch_mismatches": s_batch_mismatches,
            "truncated_count": s_truncated,
            "batch_compared": s_batch_compared,
            "solo_sha256": digest,
        }
        scenario_summaries[sname] = {
            "solo_mismatches": s_solo_mismatches,
            "batch_mismatches": s_batch_mismatches,
            "truncated_count": s_truncated,
        }
        print(json.dumps(row, sort_keys=True), flush=True)

    identical = (total_solo_mismatches == 0 and total_batch_mismatches == 0 and total_truncated == 0)
    summary = {
        "summary": "temperature-0 batch invariance",
        "identical": identical,
        "repeats": args.repeats,
        "prompts_per_scenario": min(args.num_prompts, len(PROMPTS_16)),
        "solo_mismatches": total_solo_mismatches,
        "batch_mismatches": total_batch_mismatches,
        "truncated_count": total_truncated,
        "total_solo_pairs": total_solo_pairs,
        "total_batch_compared": total_batch_compared,
        "scenarios": scenario_summaries,
        "saved_mismatches": saved_mismatches,
    }
    if emit_summary:
        print(json.dumps(summary, sort_keys=True), flush=True)
    return (0 if identical else 1), summary


def load_sonar_model_outputs(path: Path) -> dict[str, str]:
    raw = gzip.decompress(path.read_bytes()) if path.name.endswith(".gz") else path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    items = data.get("responses") or data.get("results") or data.get("items") or data.get("prompts") or []
    out: dict[str, str] = {}
    if isinstance(items, dict):
        for k, v in items.items():
            out[str(k)] = v["text"] if isinstance(v, dict) and "text" in v else json.dumps(v, sort_keys=True)
    elif isinstance(items, list):
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            key = str(item.get("id") or item.get("prompt_id") or item.get("index") or idx)
            text = (
                item.get("text")
                or item.get("output")
                or item.get("response")
                or item.get("content")
                or ""
            )
            reasoning = item.get("reasoning_content") or item.get("reasoning") or ""
            out[key] = f"<think>{reasoning}</think>{text}" if reasoning else str(text)
    if not out:
        raise ValueError(f"no model responses found in {path}")
    return out


def compare_sonar_model_runs(paths: list[str], mismatch_dir: str | None) -> int:
    if len(paths) < 3:
        raise SystemExit("--compare-sonar-model requires at least SOLO1 SOLO2 BATCH1")
    p_solo1, p_solo2, *p_batches = [Path(p) for p in paths]
    solo1 = load_sonar_model_outputs(p_solo1)
    solo2 = load_sonar_model_outputs(p_solo2)
    if set(solo1) != set(solo2):
        raise ValueError("SOLO1 and SOLO2 prompt sets differ")

    solo_diffs = []
    for k in sorted(solo1):
        if solo1[k] != solo2[k]:
            solo_diffs.append({"prompt_id": k, "first_char_diff": first_diff_index(solo1[k], solo2[k])})

    batch_reports = []
    total_batch_diffs = 0
    total_compared = 0
    out_dir = Path(mismatch_dir) if mismatch_dir else None

    for bi, bp in enumerate(p_batches):
        bmap = load_sonar_model_outputs(bp)
        if set(bmap) != set(solo1):
            raise ValueError(f"{bp} prompt set differs from SOLO1")
        diffs = []
        for k in sorted(solo1):
            total_compared += 1
            if bmap[k] != solo1[k]:
                diff_pos = first_diff_index(solo1[k], bmap[k])
                diffs.append({"prompt_id": k, "first_char_diff": diff_pos})
                if out_dir is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f"sonar-model-b{bi}-{k}.json").write_text(
                        json.dumps(
                            {
                                "batch_file": str(bp),
                                "prompt_id": k,
                                "first_char_diff": diff_pos,
                                "solo_text": solo1[k],
                                "batch_text": bmap[k],
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
        total_batch_diffs += len(diffs)
        batch_reports.append({"file": str(bp), "prompts": len(bmap), "mismatches": len(diffs), "diffs": diffs})

    ok = not solo_diffs and total_batch_diffs == 0
    report = {
        "identical": ok,
        "prompts_per_run": len(solo1),
        "solo_mismatches": len(solo_diffs),
        "solo_diffs": solo_diffs,
        "total_batch_compared": total_compared,
        "total_batch_mismatches": total_batch_diffs,
        "batches": batch_reports,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url", nargs="?", help="Serving base URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument(
        "--models",
        default=None,
        help="Comma-separated target models; runs the full gate once per model "
        "(overrides --model). The release gate passes stock and lite so the "
        "lite endpoint is verified as a target, not only as background traffic.",
    )
    ap.add_argument("--repeats", type=int, default=10, help="Shuffled burst repeats per scenario (default 10)")
    ap.add_argument("--num-prompts", type=int, default=16, help="Prompts per burst (1..16, default 16)")
    ap.add_argument("--shared-prefix-tokens", type=int, default=4096)
    ap.add_argument("--scenarios", default=",".join(ALL_SCENARIOS))
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--mismatch-dir", default=None, help="Directory to write forensic mismatch JSON files")
    ap.add_argument(
        "--compare-sonar-model",
        nargs="+",
        metavar="RUN_JSON",
        help="Offline comparator: SOLO1 SOLO2 BATCH1 [BATCH2 ...] from scripts/sonar_model.py --no-score",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.compare_sonar_model:
        return compare_sonar_model_runs(args.compare_sonar_model, args.mismatch_dir)
    if not args.url:
        ap.error("url is required unless --compare-sonar-model is given")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from spark_ds41f import api_key

    api_key.install()
    if args.models is not None:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        if not models:
            ap.error("--models must name at least one target model")
        seen_tags: dict[str, str] = {}
        for model in models:
            model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
            if model_tag in seen_tags:
                ap.error(
                    f"--models targets {seen_tags[model_tag]!r} and {model!r} collide: "
                    f"both sanitize to mismatch-file tag {model_tag!r}; "
                    "rename one target or run them in separate invocations"
                )
            seen_tags[model_tag] = model
        worst = 0
        per_model: list[dict[str, Any]] = []
        for model in models:
            args.model = model
            print(json.dumps({"gate_model": model}, sort_keys=True), flush=True)
            code, summary = run_live_gate(args, emit_summary=False)
            worst = max(worst, code)
            per_model.append({"model": model, **summary})
        # One aggregate summary record for the whole invocation: the evidence
        # consumers (candidate.parse_determinism, functional_evidence.evaluate)
        # read exactly one summary per gate output, so per-model summaries
        # would hide an earlier model's failure behind a later pass in one and
        # read as ambiguous in the other. Every model's own verdict and totals
        # stay preserved under "models".
        aggregate = {
            "summary": "temperature-0 batch invariance",
            "identical": all(s["identical"] for s in per_model),
            "models": per_model,
            "repeats": args.repeats,
            "prompts_per_scenario": per_model[0]["prompts_per_scenario"],
            "solo_mismatches": sum(s["solo_mismatches"] for s in per_model),
            "batch_mismatches": sum(s["batch_mismatches"] for s in per_model),
            "truncated_count": sum(s["truncated_count"] for s in per_model),
            "total_solo_pairs": sum(s["total_solo_pairs"] for s in per_model),
            "total_batch_compared": sum(s["total_batch_compared"] for s in per_model),
            "scenarios": {
                name: {
                    "solo_mismatches": sum(s["scenarios"][name]["solo_mismatches"] for s in per_model),
                    "batch_mismatches": sum(s["scenarios"][name]["batch_mismatches"] for s in per_model),
                    "truncated_count": sum(s["scenarios"][name]["truncated_count"] for s in per_model),
                }
                for name in per_model[0]["scenarios"]
            },
            "saved_mismatches": [path for s in per_model for path in s["saved_mismatches"]],
        }
        print(json.dumps(aggregate, sort_keys=True), flush=True)
        return worst
    code, _summary = run_live_gate(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
