# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ``verify_and_finish_shard_kernel`` greedy bonus writes
when ``kernel_steps < num_drafts`` (``stop_pos == steps < end - start - 1``)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

_REJECTION_PY = (
    Path(__file__).resolve().parents[3]
    / "spark_ds41"
    / "sampling"
    / "tilelang_rejection.py"
)


def _extract_finish_shard_bonus_guard() -> ast.expr:
    tree = ast.parse(_REJECTION_PY.read_text(encoding="utf-8"), str(_REJECTION_PY))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "verify_and_finish_shard":
            for inner in ast.walk(node):
                if not isinstance(inner, ast.If):
                    continue
                writes_stop_pos = any(
                    isinstance(stmt, ast.Assign)
                    and any(
                        isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Name)
                        and t.value.id == "sampled"
                        and isinstance(t.slice, ast.Tuple)
                        and len(t.slice.elts) == 2
                        and isinstance(t.slice.elts[1], ast.Name)
                        and t.slice.elts[1].id == "stop_pos"
                        for t in stmt.targets
                    )
                    for stmt in inner.body
                )
                if writes_stop_pos:
                    return inner.test
    raise AssertionError("sampled[req, stop_pos] guard not found in verify_and_finish_shard")


def _eval_tilelang_guard(expr: ast.expr, env: dict[str, Any]) -> bool:
    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "T"
                and node.func.attr == "float32"
            ):
                return float(_eval(node.args[0]))
            raise AssertionError(f"unexpected call in guard: {ast.dump(node)}")
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.BitOr):
                return bool(left) | bool(right)
            if isinstance(node.op, ast.BitAnd):
                return bool(left) & bool(right)
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Add):
                return left + right
            raise AssertionError(f"unexpected binop: {ast.dump(node)}")
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = _eval(node.left), _eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
            if isinstance(op, ast.Lt):
                return left < right
            if isinstance(op, ast.LtE):
                return left <= right
            if isinstance(op, ast.Gt):
                return left > right
            if isinstance(op, ast.GtE):
                return left >= right
        raise AssertionError(f"unsupported AST node: {ast.dump(node)}")

    return bool(_eval(expr))


def _simulate_tx0_commit(
    guard_expr: ast.expr,
    *,
    temp: float,
    steps: int,
    drafts: list[int],
    targets: list[int],
    stop_row_winner: int,
    dead_row_cut: int | None = None,
    stale_sentinel: int = -999,
) -> tuple[list[int], int, int]:
    """Simulate verify_and_finish_shard_kernel tx == 0 verification + bonus commit."""
    start = 0
    num_drafts = len(drafts)
    end = start + num_drafts + 1
    sampled = [stale_sentinel] * (steps + 1)

    greedy = int(temp == 0.0)
    accepted = 0
    verifying = 1
    for i in range(steps):
        if i < num_drafts:
            live_draft = (i < dead_row_cut) if dead_row_cut is not None else True
            drafted = drafts[i] if live_draft else -1
            valid = int(drafted >= 0)
            token = max(drafted, 0)
            if greedy == 0:
                verifying = verifying & valid
            if verifying != 0:
                if greedy != 0:
                    hit = int(targets[i] == token) & valid
                    sampled[i] = token if hit != 0 else targets[i]
                    accepted += hit
                    verifying = hit
                else:
                    accepted = i + 1
                    sampled[i] = token

    stop_pos = accepted
    num_sampled = (
        min(stop_pos + 1, dead_row_cut + 1)
        if dead_row_cut is not None
        else stop_pos + 1
    )
    stop_row = start + stop_pos
    should_write = _eval_tilelang_guard(
        guard_expr,
        {
            "temp": float(temp),
            "stop_row": stop_row,
            "end": end,
            "stop_pos": stop_pos,
            "steps": steps,
        },
    )
    if should_write:
        sampled[stop_pos] = stop_row_winner
    last_tok = sampled[stop_pos]
    return sampled[:num_sampled], num_sampled, last_tok


def test_verify_and_finish_shard_greedy_stop_pos_steps_guard() -> None:
    """When kernel_steps < num_drafts and a greedy request accepts all kernel_steps
    drafts (stop_pos == steps < num_drafts, stop_row < end - 1), sampled[req, steps]
    and last_tok_s[0] must commit the stop_row winner rather than stale ring state."""
    old_guard = ast.parse(
        "(temp != T.float32(0)) | (stop_row == end - 1)", mode="eval"
    ).body
    stale_committed, stale_count, stale_last = _simulate_tx0_commit(
        old_guard,
        temp=0.0,
        steps=5,
        drafts=[10, 11, 12, 13, 14] + [0] * 11,
        targets=[10, 11, 12, 13, 14] + [0] * 11,
        stop_row_winner=95000,
    )
    assert stale_count == 6 and stale_committed[-1] == -999 and stale_last == -999

    guard = _extract_finish_shard_bonus_guard()

    # Case 1 (the bug): greedy, steps=5 < num_drafts=16, all 5 drafts accepted.
    committed, count, last_tok = _simulate_tx0_commit(
        guard,
        temp=0.0,
        steps=5,
        drafts=[10, 11, 12, 13, 14] + [0] * 11,
        targets=[10, 11, 12, 13, 14] + [0] * 11,
        stop_row_winner=95000,
    )
    assert count == 6
    assert committed == [10, 11, 12, 13, 14, 95000]
    assert last_tok == 95000

    # Same with dead_row_cut >= steps (e.g. cut=8, steps=5 < num_drafts=16).
    committed_cut, count_cut, last_tok_cut = _simulate_tx0_commit(
        guard,
        temp=0.0,
        steps=5,
        drafts=[10, 11, 12, 13, 14] + [0] * 11,
        targets=[10, 11, 12, 13, 14] + [0] * 11,
        stop_row_winner=95000,
        dead_row_cut=8,
    )
    assert count_cut == 6
    assert committed_cut == [10, 11, 12, 13, 14, 95000]
    assert last_tok_cut == 95000

    # Case 2: greedy rejection before steps (mismatch at step 2 -> stop_pos=2 < 5)
    # keeps target_s[2] written by the verification loop without overwriting it.
    committed_rej, count_rej, last_tok_rej = _simulate_tx0_commit(
        guard,
        temp=0.0,
        steps=5,
        drafts=[10, 11, 99, 13, 14] + [0] * 11,
        targets=[10, 11, 42, 13, 14] + [0] * 11,
        stop_row_winner=77777,
    )
    assert count_rej == 3
    assert committed_rej == [10, 11, 42]
    assert last_tok_rej == 42

    # Case 3: greedy dead_row_cut < steps (cut=3 < steps=5) stops at step 3 via
    # target_s[3] and caps num_sampled at cut + 1 = 4.
    committed_clamp, count_clamp, last_tok_clamp = _simulate_tx0_commit(
        guard,
        temp=0.0,
        steps=5,
        drafts=[10, 11, 12, 13, 14] + [0] * 11,
        targets=[10, 11, 12, 88, 14] + [0] * 11,
        stop_row_winner=77777,
        dead_row_cut=3,
    )
    assert count_clamp == 4
    assert committed_clamp == [10, 11, 12, 88]
    assert last_tok_clamp == 88

    # Case 4: greedy with num_drafts <= steps (all 3 drafts accepted -> stop_row == end - 1).
    committed_end, count_end, last_tok_end = _simulate_tx0_commit(
        guard,
        temp=0.0,
        steps=5,
        drafts=[10, 11, 12],
        targets=[10, 11, 12],
        stop_row_winner=64000,
    )
    assert count_end == 4
    assert committed_end == [10, 11, 12, 64000]
    assert last_tok_end == 64000


def _cuda_tilelang_ready() -> bool:
    try:
        import torch
        import tilelang  # noqa: F401
        import vllm  # noqa: F401
    except Exception:
        return False
    return bool(torch.cuda.is_available())


@pytest.mark.skipif(not _cuda_tilelang_ready(), reason="requires CUDA, TileLang, and vLLM")
@pytest.mark.parametrize("tp_size", [1, 3])
@pytest.mark.parametrize("with_cut", [False, True])
def test_verify_and_finish_shard_cuda_greedy_kernel_steps_lt_num_drafts(
    tp_size: int, with_cut: bool
) -> None:
    import torch
    from spark_ds41.sampling import tilelang_rejection as tlr

    device = torch.device("cuda")
    vocab_size = 129280
    num_speculative_steps = 16
    kernel_steps = 5
    rows = num_speculative_steps + 1  # 17 rows -> num_drafts = 16 > kernel_steps = 5

    full_logits = torch.full((rows, vocab_size), -10.0, dtype=torch.bfloat16, device=device)
    draft_tokens = [100, 45000, 90000, 12000, 110000]
    for step_idx, tok_id in enumerate(draft_tokens):
        full_logits[step_idx, tok_id] = 20.0
    # Row 5 (stop_row when all 5 verified drafts match): top-1 = 95000, top-2 = 20000.
    full_logits[kernel_steps, 95000] = 30.0
    full_logits[kernel_steps, 20000] = 25.0
    full_logits[kernel_steps, 5000] = 20.0

    draft_sampled = torch.zeros(rows, dtype=torch.int32, device=device)
    for step_idx, tok_id in enumerate(draft_tokens):
        draft_sampled[step_idx + 1] = tok_id

    cu_num_logits = torch.tensor([0, rows], dtype=torch.int32, device=device)
    pos = torch.arange(rows, dtype=torch.int64, device=device)
    idx_mapping = torch.tensor([0], dtype=torch.int64, device=device)
    expanded_idx = torch.zeros(rows, dtype=torch.int64, device=device)
    expanded_local = torch.arange(rows, dtype=torch.int32, device=device)
    temperature = torch.zeros(4, dtype=torch.float32, device=device)
    seed = torch.zeros(4, dtype=torch.int64, device=device)
    cut = torch.tensor([8], dtype=torch.int32, device=device) if with_cut else None

    per_rank = -(-vocab_size // tp_size)
    shards = []
    for r in range(tp_size):
        s0 = r * per_rank
        s1 = min(vocab_size, s0 + per_rank)
        shard = torch.full((rows, per_rank), -10.0, dtype=torch.bfloat16, device=device)
        shard[:, : s1 - s0] = full_logits[:, s0:s1]
        shards.append((s0, shard))

    # Poison persistent ring buffers so any unwritten sampled[0, 5] surfaces immediately.
    bufs = tlr._get_shard_buffers(shards[0][1].device)
    _ = bufs.get_sampled(0, 1, num_speculative_steps + 1)
    bufs.sampled_rings[num_speculative_steps + 1].fill_(-999)

    def _gather_packets(rank0_pkt: torch.Tensor, fn_builder: Any) -> torch.Tensor:
        pkts = [rank0_pkt]
        for r in range(1, tp_size):
            s0, shard = shards[r]
            pkts.append(fn_builder(s0, shard))
        return torch.cat(pkts, dim=-1)

    num_candidates_no_alt = 1
    stride_no_alt = tlr._packet_block_stride(num_candidates_no_alt)
    local_blocks = -(-per_rank // tlr.STATS_BLOCK)

    def _build_pkt_no_alt(s0: int, shard: torch.Tensor) -> torch.Tensor:
        pkt = torch.empty(
            (rows, local_blocks * stride_no_alt), dtype=torch.float32, device=device
        )
        tlr.prepare_shard_packet(
            local_packet=pkt,
            logits=shard,
            draft_sampled=draft_sampled,
            cu_num_logits=cu_num_logits,
            expanded_idx_mapping=expanded_idx,
            temperature=temperature,
            seed=seed,
            pos=pos,
            num_speculative_steps=kernel_steps,
            vocab_start=s0,
            num_candidates=num_candidates_no_alt,
            dead_row_cut=cut,
        )
        return pkt

    sampled, num_sampled = tlr.verify_and_resample_from_shards(
        target_logits=shards[0][1],
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local,
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_speculative_steps,
        vocab_start=0,
        vocab_size=vocab_size,
        tp_size=tp_size,
        all_gather_fn=(
            (lambda p: _gather_packets(p, _build_pkt_no_alt)) if tp_size > 1 else None
        ),
        dead_row_cut=cut,
        kernel_steps=kernel_steps,
    )
    assert num_sampled.tolist() == [6]
    assert sampled[0, :6].tolist() == [*draft_tokens, 95000]

    # Also test verify_resample_and_alternates_from_shards (last_tok_s[0] masking).
    num_alts = 2
    num_cands_alt = num_alts + 1
    stride_alt = tlr._packet_block_stride(num_cands_alt)
    bufs.sampled_rings[num_speculative_steps + 1].fill_(-999)

    def _build_pkt_alt(s0: int, shard: torch.Tensor) -> torch.Tensor:
        pkt = torch.empty(
            (rows, local_blocks * stride_alt), dtype=torch.float32, device=device
        )
        tlr.prepare_shard_packet(
            local_packet=pkt,
            logits=shard,
            draft_sampled=draft_sampled,
            cu_num_logits=cu_num_logits,
            expanded_idx_mapping=expanded_idx,
            temperature=temperature,
            seed=seed,
            pos=pos,
            num_speculative_steps=kernel_steps,
            vocab_start=s0,
            num_candidates=num_cands_alt,
            dead_row_cut=cut,
        )
        return pkt

    sampled_a, num_sampled_a, alternates = tlr.verify_resample_and_alternates_from_shards(
        target_logits=shards[0][1],
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local,
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_speculative_steps,
        vocab_start=0,
        vocab_size=vocab_size,
        tp_size=tp_size,
        num_alternates=num_alts,
        all_gather_fn=(
            (lambda p: _gather_packets(p, _build_pkt_alt)) if tp_size > 1 else None
        ),
        dead_row_cut=cut,
        kernel_steps=kernel_steps,
    )
    assert num_sampled_a.tolist() == [6]
    assert sampled_a[0, :6].tolist() == [*draft_tokens, 95000]
    assert alternates[0].tolist() == [20000, 5000]
