#!/usr/bin/env python3
"""Compare decode top-20 logprobs cold vs. after a prefix-cache hit under bounded replay.

Use one run ID for two independent boots. Exact repeats pair within a boot.
Donor cases swap the cold and warm prompts across boots. See README.md for
the request matrix, commands and interpretation of the API fields.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_MAX_TOKENS = 64
DEFAULT_TOP_LOGPROBS = 20
DEFAULT_TIMEOUT_S = 300.0
BLOCK_SIZE = 256
REPLAY_WINDOW = 128


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    kind: str  # "donor" or "repeat"
    shared_prefix: int
    target_tail: int
    donor_tail: int | None

    def plan(self, boot: int) -> tuple[tuple[str, str], ...]:
        if self.kind == "repeat":
            return (("A", "cold"), ("A", "warm"))
        if boot == 1:
            return (("A", "cold"), ("B", "warm"))
        return (("B", "cold"), ("A", "warm"))


CASES = (
    CaseSpec("repeat_inside_16", "repeat", 1536, 16, None),
    CaseSpec("repeat_inside_64", "repeat", 1536, 64, None),
    CaseSpec("repeat_outside_192", "repeat", 1536, 192, None),
    CaseSpec("multiturn_boundary_128", "donor", 1536, 128, 16),
    CaseSpec("multiturn_outside_192", "donor", 1536, 192, 16),
    CaseSpec("multiturn_outside_512", "donor", 1536, 512, 16),
    CaseSpec("sparse_repeat_inside_48", "repeat", 4096, 48, None),
    CaseSpec("sparse_multiturn_192", "donor", 4096, 192, 16),
    CaseSpec("ret8k_donor_boundary_128", "donor", 8192, 128, 320),
    CaseSpec("ret8k_donor_outside_192", "donor", 8192, 192, 320),
    CaseSpec("ret8k_donor_outside_512", "donor", 8192, 512, 320),
    CaseSpec("ret8k_repeat_inside_32", "repeat", 8192, 32, None),
)

# Deterministic natural-language sentence components so prompts stay realistic
# (avoiding degenerate repetition that collapses attention or triggers CopyDrafter).
_TOPICS = (
    "harbor hydrology",
    "railway signaling",
    "alpine glaciology",
    "ceramic kiln chemistry",
    "coastal cartography",
    "timber truss mechanics",
    "astronomical chronometry",
    "botanical taxonomy",
    "acoustic chamber design",
    "geothermal metallurgy",
    "maritime meteorology",
    "textile dye fermentation",
)
_VERBS = (
    "recorded",
    "calibrated",
    "reconstructed",
    "compared",
    "verified",
    "tabulated",
    "inspected",
    "estimated",
    "documented",
    "measured",
)
_REGIONS = (
    "northern basin",
    "eastern ridge",
    "lower estuary",
    "central archive",
    "western quarry",
    "upper terrace",
    "southern jetty",
    "inner courtyard",
)
_ARTIFACTS = (
    "pressure ledger",
    "survey notebook",
    "calibration log",
    "field bulletin",
    "station register",
    "specimen index",
    "dispatch summary",
    "inspection memo",
)
# Short single-token English words used only for fine single-token length calibration.
_PAD_WORDS = (
    "red",
    "blue",
    "pine",
    "oak",
    "iron",
    "salt",
    "clay",
    "mist",
    "fern",
    "moss",
    "slate",
    "birch",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with gzip.open(path, "wb", compresslevel=9) as fh:
            fh.write(raw)
    else:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error talking to {url}: {exc}") from exc


def _sentence(seed_key: str, index: int) -> str:
    digest = hashlib.sha256(f"{seed_key}:{index}".encode("utf-8")).digest()
    topic = _TOPICS[digest[0] % len(_TOPICS)]
    verb = _VERBS[digest[1] % len(_VERBS)]
    region = _REGIONS[digest[2] % len(_REGIONS)]
    artifact = _ARTIFACTS[digest[3] % len(_ARTIFACTS)]
    year = 1880 + (int.from_bytes(digest[4:6], "big") % 140)
    reading = 100 + (int.from_bytes(digest[6:8], "big") % 890)
    code = digest[8:11].hex()
    return (
        f"Entry {index:04d} ({code}): the {year} {artifact} for the {region} "
        f"{verb} {topic} at index {reading}."
    )


def _lcp_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    for idx in range(limit):
        if a[idx] != b[idx]:
            return idx
    return limit


class EndpointClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        thinking: bool = False,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.thinking = thinking
        self.timeout = timeout
        self._one_tok_word: str | None = None

    def list_models(self) -> list[str]:
        data = _http_json(f"{self.base_url}/v1/models", timeout=self.timeout)
        return [item["id"] for item in data.get("data", []) if isinstance(item, dict) and "id" in item]

    def tokenize_user_prompt(self, content: str) -> list[int]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"thinking": self.thinking},
        }
        data = _http_json(f"{self.base_url}/tokenize", payload, timeout=self.timeout)
        tokens = data.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
            raise RuntimeError(f"Unexpected /tokenize response: {data!r}")
        return tokens

    def _single_token_unit(self, prefix_sample: str) -> str:
        """Find a space-prefixed word that reliably adds exactly 1 token."""
        if self._one_tok_word is not None:
            return self._one_tok_word
        base_len = len(self.tokenize_user_prompt(prefix_sample))
        for word in _PAD_WORDS:
            unit = f" {word}"
            one = len(self.tokenize_user_prompt(prefix_sample + unit)) - base_len
            two = len(self.tokenize_user_prompt(prefix_sample + unit + unit)) - base_len
            if one == 1 and two == 2:
                self._one_tok_word = unit
                return unit
        raise RuntimeError("Could not find a 1-token calibration word for this tokenizer")

    def build_exact_prefix(self, seed_key: str, target_lcp: int) -> str:
        """Align the first differing token of the Target and Donor suffixes."""
        header = f"Study {seed_key}. Read the archival notes below carefully.\n"

        def make_text(n_lines: int) -> str:
            lines = [header]
            lines.extend(_sentence(seed_key, i) for i in range(n_lines))
            return "\n".join(lines)

        def measure_lcp(prefix_text: str) -> int:
            tok_a = self.tokenize_user_prompt(prefix_text + "\nTarget: summarize the first entry.")
            tok_b = self.tokenize_user_prompt(prefix_text + "\nDonor: list the final reading.")
            return _lcp_len(tok_a, tok_b)

        lo, hi = 0, 1
        while measure_lcp(make_text(hi)) < target_lcp:
            lo = hi
            hi *= 2
            if hi > 4096:
                raise RuntimeError(f"Prefix calibration exceeded line bound for target_lcp={target_lcp}")

        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if measure_lcp(make_text(mid)) <= target_lcp:
                lo = mid
            else:
                hi = mid

        base = make_text(lo)
        cur = measure_lcp(base)
        if cur == target_lcp:
            return base

        # Leave room for the "\nPad:" line before adding 1-token units.
        while lo > 0 and measure_lcp(make_text(lo) + "\nPad:") > target_lcp:
            lo -= 1
        base = make_text(lo) + "\nPad:"
        cur = measure_lcp(base)
        if cur > target_lcp:
            raise RuntimeError(f"Prefix header alone exceeds target_lcp={target_lcp} (got {cur})")

        unit = self._single_token_unit(base)
        needed = target_lcp - cur
        candidate = base + (unit * needed)
        actual = measure_lcp(candidate)

        # Fine-tune if the newline/Pad boundary shifted by a token or two.
        for _ in range(16):
            if actual == target_lcp:
                return candidate
            needed += target_lcp - actual
            if needed < 0:
                raise RuntimeError(f"Prefix calibration undershot target_lcp={target_lcp}")
            candidate = base + (unit * needed)
            actual = measure_lcp(candidate)
        raise RuntimeError(f"Failed to calibrate prefix to exact lcp={target_lcp} (got {actual})")

    def build_exact_prompt(
        self,
        prefix: str,
        seed_key: str,
        *,
        shared_prefix: int,
        tail_tokens: int,
        role_tag: str,
    ) -> tuple[str, list[int]]:
        """Append a distinct suffix so total templated prompt length == shared_prefix + tail_tokens."""
        target_total = shared_prefix + tail_tokens
        lead = f"\n{role_tag}:"

        def make_full(n_lines: int) -> str:
            if n_lines == 0:
                return prefix + lead
            body = "\n".join(_sentence(f"{seed_key}:{role_tag}", i) for i in range(n_lines))
            return prefix + lead + " " + body

        base_len = len(self.tokenize_user_prompt(make_full(0)))
        if base_len > target_total:
            raise RuntimeError(
                f"Suffix lead alone exceeds target_total={target_total} (got {base_len})"
            )

        lo, hi = 0, 1
        while len(self.tokenize_user_prompt(make_full(hi))) < target_total:
            lo = hi
            hi *= 2
            if hi > 1024:
                raise RuntimeError(f"Suffix calibration exceeded line bound for tail={tail_tokens}")

        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if len(self.tokenize_user_prompt(make_full(mid))) <= target_total:
                lo = mid
            else:
                hi = mid

        base = make_full(lo)
        cur = len(self.tokenize_user_prompt(base))
        if cur == target_total:
            return base, self.tokenize_user_prompt(base)

        unit = self._single_token_unit(base)
        needed = target_total - cur
        candidate = base + (unit * needed)
        tokens = self.tokenize_user_prompt(candidate)
        for _ in range(16):
            if len(tokens) == target_total:
                return candidate, tokens
            needed += target_total - len(tokens)
            if needed < 0:
                raise RuntimeError(f"Suffix calibration undershot target_total={target_total}")
            candidate = base + (unit * needed)
            tokens = self.tokenize_user_prompt(candidate)
        raise RuntimeError(
            f"Failed to calibrate prompt to exact length {target_total} (got {len(tokens)})"
        )

    def complete(
        self,
        content: str,
        *,
        max_tokens: int,
        top_logprobs: int,
        on_response: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "return_token_ids": True,
            "chat_template_kwargs": {"thinking": self.thinking},
        }
        t0 = time.monotonic()
        resp = _http_json(f"{self.base_url}/v1/chat/completions", payload, timeout=self.timeout)
        elapsed_s = time.monotonic() - t0
        if on_response is not None:
            on_response(resp)
        choices = resp.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices in completion response: {resp!r}")
        choice = choices[0]
        usage = resp.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = details.get("cached_tokens")
        if cached_tokens is None:
            raise RuntimeError("Missing usage.prompt_tokens_details.cached_tokens")
        lp_block = (choice.get("logprobs") or {}).get("content")
        if not isinstance(lp_block, list) or len(lp_block) != max_tokens:
            got = None if lp_block is None else len(lp_block)
            raise RuntimeError(
                f"Expected {max_tokens} logprob steps, got {got} (finish_reason={choice.get('finish_reason')!r})"
            )

        steps = []
        for entry in lp_block:
            top = [
                {
                    "token": item["token"],
                    "logprob": float(item["logprob"]),
                    "bytes": item.get("bytes"),
                }
                for item in (entry.get("top_logprobs") or [])
            ]
            steps.append(
                {
                    "token": entry["token"],
                    "logprob": float(entry["logprob"]),
                    "bytes": entry.get("bytes"),
                    "top_logprobs": top,
                }
            )

        token_ids = choice.get("token_ids")
        if not isinstance(token_ids, list) or len(token_ids) != max_tokens:
            raise RuntimeError(f"Expected {max_tokens} token IDs")

        return {
            "elapsed_s": round(elapsed_s, 4),
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens", -1)),
            "completion_tokens": int(usage.get("completion_tokens", -1)),
            "cached_tokens": int(cached_tokens),
            "token_ids": token_ids,
            "steps": steps,
        }


def _select_cases(selected: list[str] | None) -> list[CaseSpec]:
    if not selected:
        return list(CASES)
    by_id = {c.case_id: c for c in CASES}
    unknown = [name for name in selected if name not in by_id]
    if unknown:
        raise SystemExit(f"Unknown case(s): {', '.join(unknown)}. Valid: {', '.join(by_id)}")
    if len(selected) != len(set(selected)):
        raise SystemExit("Duplicate case selection")
    return [by_id[name] for name in selected]


def _prompt_digest(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens).encode("utf-8")).hexdigest()[:16]


def cmd_run(args: argparse.Namespace) -> int:
    cases = _select_cases(args.cases)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.is_symlink():
        raise SystemExit(f"Receipt already exists: {out}. Choose a new --out path.")
    try:
        # Reserve the path before any request so concurrent runs cannot share it.
        os.close(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
    except (FileExistsError, IsADirectoryError, PermissionError):
        if out.exists() or out.is_symlink():
            raise SystemExit(f"Receipt already exists: {out}. Choose a new --out path.") from None
        raise
    receipt = {
        "schema_version": 1,
        "run_id": args.run_id,
        "boot": args.boot,
        "label": args.label,
        "model": args.model,
        "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "top_logprobs": args.top_logprobs,
        "block_size_assumed": BLOCK_SIZE,
        "replay_window_assumed": REPLAY_WINDOW,
        "records": [],
    }
    attempts = []

    def save(**extra: Any) -> None:
        # Replace only a fully written checkpoint, including the gzip footer.
        receipt["captured_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with TemporaryDirectory(dir=out.parent) as directory:
            tmp = Path(directory) / out.name
            _write_json(tmp, {**receipt, **extra})
            tmp.replace(out)

    try:
        save(status="in_progress", attempts=attempts)
    except BaseException:
        try:
            out.unlink()
        except OSError:
            pass
        raise
    client = EndpointClient(
        args.url,
        args.model,
        thinking=args.thinking,
        timeout=args.timeout,
    )

    def complete(spec: CaseSpec, variant: str, arm: str, text: str, tokens: list[int]) -> dict:
        attempt = {"case_id": spec.case_id, "variant": variant, "arm": arm,
                   "prompt_sha256_16": _prompt_digest(tokens), "status": "in_progress"}
        attempts.append(attempt)
        save(status="in_progress", attempts=attempts)

        def checkpoint(response: dict) -> None:
            attempt["response"] = response
            attempt["status"] = "complete"
            save(status="in_progress", attempts=attempts)

        return client.complete(
            text, max_tokens=4 if arm == "donor" else args.max_tokens,
            top_logprobs=1 if arm == "donor" else args.top_logprobs, on_response=checkpoint,
        )

    try:
        served = client.list_models()
        receipt["served_models"] = served
        if args.model not in served:
            raise SystemExit(f"Model {args.model!r} not in /v1/models ({served})")
        _run_cases(args, cases, client, complete, receipt["records"])
        _index_boot(receipt, cases)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        # Do not put the private endpoint URL from HTTP errors in a receipt.
        error = str(exc).replace(client.base_url, "<endpoint>")
        save(status="failed", attempts=attempts, error=f"{type(exc).__name__}: {error}")
        raise
    save()
    print(f"Wrote {out}", flush=True)
    return 0


def _run_cases(
    args: argparse.Namespace,
    cases: list[CaseSpec],
    client: EndpointClient,
    complete: Callable[[CaseSpec, str, str, str, list[int]], dict],
    records: list[dict],
) -> None:
    print(
        f"Running boot {args.boot} (run_id={args.run_id}, model={args.model}, "
        f"max_tokens={args.max_tokens}, top_logprobs={args.top_logprobs}, cases={len(cases)})",
        flush=True,
    )

    for spec in cases:
        if spec.kind == "repeat":
            variant = "A"
            seed = f"{args.run_id}:{spec.case_id}:{variant}"
            prefix = client.build_exact_prefix(seed, spec.shared_prefix)
            prompt_text, prompt_tokens = client.build_exact_prompt(
                prefix,
                seed,
                shared_prefix=spec.shared_prefix,
                tail_tokens=spec.target_tail,
                role_tag="Prompt",
            )
            prompt_hash = _prompt_digest(prompt_tokens)

            cold = complete(spec, variant, "cold", prompt_text, prompt_tokens)
            if cold["prompt_tokens"] != len(prompt_tokens):
                raise RuntimeError(
                    f"{spec.case_id} cold prompt_tokens={cold['prompt_tokens']} != /tokenize {len(prompt_tokens)}"
                )
            if cold["cached_tokens"] != 0:
                raise RuntimeError(
                    f"{spec.case_id} expected cold cached_tokens=0, got {cold['cached_tokens']} "
                    f"(use a fresh --run-id or restart the cluster)"
                )

            warm = complete(spec, variant, "warm", prompt_text, prompt_tokens)
            if warm["cached_tokens"] != spec.shared_prefix or warm["prompt_tokens"] != len(prompt_tokens):
                raise RuntimeError(
                    f"{spec.case_id} expected repeat hit of {spec.shared_prefix} / {len(prompt_tokens)}, "
                    f"got {warm['cached_tokens']} / {warm['prompt_tokens']}"
                )

            for arm, obs in (("cold", cold), ("warm", warm)):
                records.append(
                    {
                        "case_id": spec.case_id,
                        "kind": spec.kind,
                        "variant": variant,
                        "arm": arm,
                        "boot": args.boot,
                        "shared_prefix": spec.shared_prefix,
                        "target_tail": spec.target_tail,
                        "donor_tail": None,
                        "prompt_sha256_16": prompt_hash,
                        "observation": obs,
                    }
                )
            print(
                f"  {spec.case_id:26s} [repeat A] len={cold['prompt_tokens']} "
                f"cold_cached={cold['cached_tokens']} warm_cached={warm['cached_tokens']} "
                f"warm_uncached={warm['prompt_tokens'] - warm['cached_tokens']}",
                flush=True,
            )
            continue

        # Balanced crossover for donor-hit cases:
        # Boot 1: variant A is cold, variant B is donor-warm.
        # Boot 2: variant B is cold, variant A is donor-warm.
        for variant, arm in spec.plan(args.boot):
            seed = f"{args.run_id}:{spec.case_id}:{variant}"
            prefix = client.build_exact_prefix(seed, spec.shared_prefix)
            target_text, target_tokens = client.build_exact_prompt(
                prefix,
                seed,
                shared_prefix=spec.shared_prefix,
                tail_tokens=spec.target_tail,
                role_tag="Target",
            )
            assert spec.donor_tail is not None
            donor_text, donor_tokens = client.build_exact_prompt(
                prefix,
                seed,
                shared_prefix=spec.shared_prefix,
                tail_tokens=spec.donor_tail,
                role_tag="Donor",
            )
            actual_lcp = _lcp_len(donor_tokens, target_tokens)
            if actual_lcp != spec.shared_prefix:
                raise RuntimeError(
                    f"{spec.case_id}[{variant}] LCP mismatch: got {actual_lcp}, expected {spec.shared_prefix}"
                )
            prompt_hash = _prompt_digest(target_tokens)
            donor_obs = None

            if arm == "warm":
                # Keep donor generation short; we only need its prompt KV cached.
                donor_obs = complete(spec, variant, "donor", donor_text, donor_tokens)
                if donor_obs["prompt_tokens"] != len(donor_tokens):
                    raise RuntimeError(f"{spec.case_id}[{variant}] donor length differs from /tokenize")
                if donor_obs["cached_tokens"] != 0:
                    raise RuntimeError(
                        f"{spec.case_id}[{variant}] expected donor cached_tokens=0, got {donor_obs['cached_tokens']} "
                        f"(restart the cluster before boot {args.boot} or pick a new --run-id)"
                    )

            obs = complete(spec, variant, arm, target_text, target_tokens)
            if obs["prompt_tokens"] != len(target_tokens):
                raise RuntimeError(
                    f"{spec.case_id}[{variant}] prompt_tokens={obs['prompt_tokens']} != /tokenize {len(target_tokens)}"
                )
            if arm == "cold" and obs["cached_tokens"] != 0:
                raise RuntimeError(
                    f"{spec.case_id}[{variant}] expected cold cached_tokens=0, got {obs['cached_tokens']}"
                )
            if arm == "warm" and obs["cached_tokens"] != spec.shared_prefix:
                raise RuntimeError(
                    f"{spec.case_id}[{variant}] expected warm cached_tokens={spec.shared_prefix} after donor, got {obs['cached_tokens']}"
                )

            records.append(
                {
                    "case_id": spec.case_id,
                    "kind": spec.kind,
                    "variant": variant,
                    "arm": arm,
                    "boot": args.boot,
                    "shared_prefix": spec.shared_prefix,
                    "target_tail": spec.target_tail,
                    "donor_tail": spec.donor_tail,
                    "verified_lcp": actual_lcp,
                    "prompt_sha256_16": prompt_hash,
                    "donor_prompt_tokens": None if donor_obs is None else donor_obs["prompt_tokens"],
                    "donor_cached_tokens": None if donor_obs is None else donor_obs["cached_tokens"],
                    "observation": obs,
                }
            )
            print(
                f"  {spec.case_id:26s} [{arm:4s} {variant}] len={obs['prompt_tokens']} "
                f"cached={obs['cached_tokens']} uncached={obs['prompt_tokens'] - obs['cached_tokens']}",
                flush=True,
            )


def _ranked_logprobs(step: dict[str, Any]) -> dict:
    # Different vocabulary IDs can decode to identical text and bytes. Keep
    # every occurrence, in rank order, even when the API labels coincide.
    counts = Counter()
    ranked = {}
    for entry in step["top_logprobs"]:
        key = (entry["token"], tuple(entry.get("bytes") or ()))
        counts[key] += 1
        ranked[key, counts[key]] = entry["logprob"]
    return ranked


def compare_observations(cold: dict[str, Any], warm: dict[str, Any]) -> dict[str, Any]:
    cold_steps = cold["steps"]
    warm_steps = warm["steps"]
    n_steps = len(cold_steps)
    cold_ids = cold["token_ids"]
    warm_ids = warm["token_ids"]
    token_mismatches = 0
    first_token_mismatch: int | None = None

    top20_set_mismatches = 0
    top20_order_mismatches = 0
    step0_max_abs: float | None = None
    all_diffs: list[float] = []
    top1_diffs: list[float] = []

    for idx in range(n_steps):
        c_step = cold_steps[idx]
        w_step = warm_steps[idx]
        if cold_ids[idx] != warm_ids[idx]:
            token_mismatches += 1
            if first_token_mismatch is None:
                first_token_mismatch = idx
        else:
            top1_diffs.append(abs(float(c_step["logprob"]) - float(w_step["logprob"])))

        c_map = _ranked_logprobs(c_step)
        w_map = _ranked_logprobs(w_step)
        if c_map.keys() != w_map.keys():
            top20_set_mismatches += 1
        if list(c_map) != list(w_map):
            top20_order_mismatches += 1

        shared_keys = c_map.keys() & w_map.keys()
        step_diffs = [abs(c_map[k] - w_map[k]) for k in shared_keys]
        if step_diffs:
            all_diffs.extend(step_diffs)
            if idx == 0:
                step0_max_abs = max(step_diffs)

    max_abs: float | None = max(all_diffs) if all_diffs else None
    mean_abs: float | None = statistics.fmean(all_diffs) if all_diffs else None
    max_top1: float | None = max(top1_diffs) if top1_diffs else None

    return {
        "steps_compared": n_steps,
        "token_mismatches": token_mismatches,
        "first_token_mismatch": first_token_mismatch,
        "top20_set_mismatches": top20_set_mismatches,
        "top20_order_mismatches": top20_order_mismatches,
        "step0_max_abs_logprob_diff": step0_max_abs,
        "max_abs_logprob_diff": max_abs,
        "mean_abs_logprob_diff": mean_abs,
        "max_top1_abs_logprob_diff": max_top1,
        "exact_logprobs": (
            token_mismatches == 0
            and top20_set_mismatches == 0
            and top20_order_mismatches == 0
            and max_top1 == 0.0
            and max_abs == 0.0
        ),
    }


def _index_boot(receipt: dict, cases: list[CaseSpec]) -> dict:
    boot = receipt["boot"]
    expected = {}
    for spec in cases:
        for variant, arm in spec.plan(boot):
            expected[spec.case_id, variant, arm] = spec

    records = {}
    size = receipt["max_tokens"]
    for rec in receipt["records"]:
        key = (rec["case_id"], rec["variant"], rec["arm"])
        if key not in expected or key in records:
            raise SystemExit(f"Boot {boot}: unexpected or duplicate record {key}")
        spec = expected[key]
        warm = rec["arm"] == "warm"
        obs = rec["observation"]
        if (rec["boot"] != boot or rec["kind"] != spec.kind
                or rec["shared_prefix"] != spec.shared_prefix
                or rec["target_tail"] != spec.target_tail or rec["donor_tail"] != spec.donor_tail
                or obs["prompt_tokens"] != spec.shared_prefix + spec.target_tail
                or obs["cached_tokens"] != (spec.shared_prefix if warm else 0)):
            raise SystemExit(f"Boot {boot} {key}: incorrect cache boundary or prompt geometry")
        if spec.kind == "donor":
            if (rec["verified_lcp"] != spec.shared_prefix
                    or rec["donor_cached_tokens"] != (0 if warm else None)
                    or rec["donor_prompt_tokens"] != (spec.shared_prefix + spec.donor_tail if warm else None)):
                raise SystemExit(f"Boot {boot} {key}: incorrect donor")
        ids = obs.get("token_ids")
        if (obs["completion_tokens"] != size or len(obs["steps"]) != size
                or not isinstance(ids, list) or len(ids) != size
                or not all(type(i) is int for i in ids)):
            raise SystemExit(f"Boot {boot} {key}: incomplete decode or missing token IDs")
        for idx, step in enumerate(obs["steps"]):
            top = step["top_logprobs"]
            if len(top) != DEFAULT_TOP_LOGPROBS or not all(
                math.isfinite(entry["logprob"]) for entry in [step, *top]
            ):
                raise SystemExit(f"Boot {boot} {key} step {idx}: invalid top-20 logprobs")
        records[key] = rec
    if missing := expected.keys() - records.keys():
        raise SystemExit(f"Boot {boot}: missing records {sorted(missing)}")
    return records


def cmd_compare(args: argparse.Namespace) -> int:
    receipts = [_read_json(Path(p)) for p in args.receipts]
    for receipt in receipts:
        if receipt.get("status", "complete") != "complete":
            raise SystemExit(f"Cannot compare incomplete receipt ({receipt['status']})")
    receipts.sort(key=lambda r: r["boot"])
    if [r["boot"] for r in receipts] != [1, 2]:
        raise SystemExit("Expected one receipt each for boots 1 and 2")
    first, second = receipts
    for field in ("run_id", "model", "label", "thinking", "max_tokens"):
        if first[field] != second[field]:
            raise SystemExit(f"Receipts differ in {field}")
    for receipt in receipts:
        if (receipt["schema_version"] != 1 or receipt["model"] not in receipt["served_models"]
                or receipt["max_tokens"] <= 0 or receipt["top_logprobs"] != DEFAULT_TOP_LOGPROBS
                or receipt["block_size_assumed"] != BLOCK_SIZE
                or receipt["replay_window_assumed"] != REPLAY_WINDOW):
            raise SystemExit(f"Boot {receipt['boot']}: incompatible probe settings")

    cases = _select_cases(args.cases)
    boots = [_index_boot(r, cases) for r in receipts]
    comparisons = []
    boot_controls = []
    for spec in sorted(cases, key=lambda case: case.case_id):
        case_id = spec.case_id
        if spec.kind == "repeat":
            colds = [boot[case_id, "A", "cold"] for boot in boots]
            pairs = [(cold, boot[case_id, "A", "warm"]) for cold, boot in zip(colds, boots)]
            if colds[0]["prompt_sha256_16"] != colds[1]["prompt_sha256_16"]:
                raise SystemExit(f"Cold control prompt mismatch for {case_id}")
            boot_controls.append({
                "case_id": case_id,
                "variant": "A",
                "boot_a": 1,
                "boot_b": 2,
                **compare_observations(colds[0]["observation"], colds[1]["observation"]),
            })
        else:
            pairs = [
                (boots[0][case_id, "A", "cold"], boots[1][case_id, "A", "warm"]),
                (boots[1][case_id, "B", "cold"], boots[0][case_id, "B", "warm"]),
            ]
        for cold, warm in pairs:
            if not cold["prompt_sha256_16"] or cold["prompt_sha256_16"] != warm["prompt_sha256_16"]:
                raise SystemExit(f"Prompt mismatch for {case_id} variant {cold['variant']}")
            c, w = cold["observation"], warm["observation"]
            comparisons.append({
                "case_id": case_id,
                "variant": cold["variant"],
                "kind": spec.kind,
                "cold_boot": cold["boot"],
                "warm_boot": warm["boot"],
                "prompt_tokens": c["prompt_tokens"],
                "shared_prefix": spec.shared_prefix,
                "target_tail": spec.target_tail,
                "cold_cached_tokens": c["cached_tokens"],
                "warm_cached_tokens": w["cached_tokens"],
                "warm_uncached_tokens": w["prompt_tokens"] - w["cached_tokens"],
                **compare_observations(c, w),
            })

    def _fmt_diff(val: float | None) -> str:
        return "n/a" if val is None else f"{val:.3e}"

    print("| Case | Var | Boots (C->W) | Len | Warm cached | Uncached | Tok diffs | Top20 set/ord | Step-0 max abs | All max abs | Mean abs |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in comparisons:
        print(
            f"| `{row['case_id']}` | {row['variant']} | {row['cold_boot']}->{row['warm_boot']} "
            f"| {row['prompt_tokens']} | {row['warm_cached_tokens']} | {row['warm_uncached_tokens']} "
            f"| {row['token_mismatches']} | {row['top20_set_mismatches']}/{row['top20_order_mismatches']} "
            f"| {_fmt_diff(row['step0_max_abs_logprob_diff'])} | {_fmt_diff(row['max_abs_logprob_diff'])} "
            f"| {_fmt_diff(row['mean_abs_logprob_diff'])} |"
        )

    if boot_controls:
        print("\nCold Boot-1 vs Boot-2 controls:")
        for ctrl in boot_controls:
            print(
                f"  {ctrl['case_id']} ({ctrl['variant']}): tok_diffs={ctrl['token_mismatches']} "
                f"top20_set/ord={ctrl['top20_set_mismatches']}/{ctrl['top20_order_mismatches']} "
                f"max_|dLP|={_fmt_diff(ctrl['max_abs_logprob_diff'])}"
            )

    any_drift = any(not row["exact_logprobs"] for row in comparisons)
    known_max = [r["max_abs_logprob_diff"] for r in comparisons if r["max_abs_logprob_diff"] is not None]
    summary = {
        "schema_version": 1,
        "run_id": first["run_id"],
        "receipts": [str(Path(p).name) for p in args.receipts],
        "exact_across_all_pairs": not any_drift,
        "max_abs_logprob_diff_overall": max(known_max) if known_max else None,
        "total_token_mismatches": sum(r["token_mismatches"] for r in comparisons),
        "comparisons": comparisons,
        "boot_controls": boot_controls,
    }
    if args.out:
        out_path = Path(args.out)
        _write_json(out_path, summary)
        print(f"\nWrote {out_path}")

    return int(any_drift or any(not ctrl["exact_logprobs"] for ctrl in boot_controls))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Execute one boot's cold/warm requests and save a receipt.")
    p_run.add_argument("url", help="Base URL of the serving endpoint, e.g. http://127.0.0.1:8000")
    p_run.add_argument("--boot", type=int, choices=(1, 2), required=True, help="Boot number (1 or 2)")
    p_run.add_argument("--run-id", required=True, help="Shared salt across boot 1 and boot 2")
    p_run.add_argument("--out", required=True, help="Output JSON receipt path")
    p_run.add_argument("--model", default=DEFAULT_MODEL, help=f"Served model name (default: {DEFAULT_MODEL})")
    p_run.add_argument("--label", default="tp4-ring", help="Short topology/profile label for the receipt")
    p_run.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p_run.add_argument("--thinking", action="store_true", help="Enable thinking mode (default: off)")
    p_run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p_run.add_argument("--cases", nargs="+", help="Optional subset of case IDs to run")
    p_run.set_defaults(func=cmd_run, top_logprobs=DEFAULT_TOP_LOGPROBS)

    p_cmp = sub.add_parser("compare", help="Compare boot receipts and report top-20 logprob drift.")
    p_cmp.add_argument("receipts", nargs=2, help="Boot 1 and 2 receipt JSON files")
    p_cmp.add_argument("--cases", nargs="+", help="Require this subset instead of the full matrix")
    p_cmp.add_argument("--out", help="Optional normalized results JSON output path")
    p_cmp.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
