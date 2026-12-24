# SPDX-License-Identifier: Apache-2.0
"""Guarded near-tie greedy speculative verification for ``lite`` requests.

Consumes the single-collective ``row_topk`` tensor (``[rows, tp_size * 2 * k]`` FP32)
from ``vocab_parallel_topk_from_head``:

- Stock or steered requests in the same batch (``lite_marks[slot] == 0``) verify
  with strict ``draft == target_argmax`` (0-ULP bit-exact).
- Marked ``lite`` requests (``lite_marks[slot] != 0``) accept ``draft`` when
  ``draft == target_argmax`` OR all four quality guards hold:
  1. ``draft`` is in the exact global top-``relax_top_k`` across all TP shards;
  2. ``z_max - z_draft <= gap_limit`` (``think_relax_max_gap`` inside ``<think>``,
     ``relax_max_gap`` in answer text);
  3. neither ``draft`` nor ``target_argmax`` is EOS or a special/control/image/DSML
     token, and the sequence is not inside a DSML tool-call block;
  4. accepting ``draft`` does not repeat a bigram within the last 32 tokens or a
     trigram within the last ``anti_repeat_window`` tokens.
"""

# No `from __future__ import annotations`: TileLang reads prim_func annotations
# eagerly and symbolic dimensions must resolve at definition time.
from collections.abc import Sequence
from functools import cache

import torch

from vllm.tilelang_utils import T, tilelang
from spark_ds41.tilelang import prepare

_PASS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
_DTYPES = {torch.int32: "int32", torch.int64: "int64"}
_NO_INDEX = 0x7FFFFFFF
_BIGRAM_REPEAT_WINDOW = 32
# Prompt tokens scanned for an open <think> or DSML block, on top of every token
# generated since: a tool call's payload carries no marker of its own.
_PROMPT_SCAN_WINDOW = 2048
DEFAULT_THINK_START_ID = 128798
DEFAULT_THINK_END_ID = 128799
DEFAULT_DSML_TOKEN_ID = 128825
DEFAULT_SPECIAL_ID_FLOOR = 128798
DEFAULT_EOS_TOKEN_ID = 1


def lite_greedy_verify_reference(
    row_topk: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
    seq_lens: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    lite_marks: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_lens: torch.Tensor,
    *,
    k: int,
    relax_top_k: int = 4,
    relax_max_gap: float = 0.75,
    think_relax_max_gap: float = 0.35,
    anti_repeat_window: int = 512,
    think_start_id: int = DEFAULT_THINK_START_ID,
    think_end_id: int = DEFAULT_THINK_END_ID,
    dsml_token_id: int = DEFAULT_DSML_TOKEN_ID,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
    special_id_floor: int = DEFAULT_SPECIAL_ID_FLOOR,
    dead_row_cut: torch.Tensor | None = None,
    num_alternates: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pure-PyTorch reference matching ``lite_greedy_rejection_kernel``."""
    device = row_topk.device
    num_reqs = int(cu_num_logits.shape[0]) - 1
    sampled = torch.zeros(
        (num_reqs, num_speculative_steps + 1), dtype=torch.int64, device=device
    )
    num_sampled = torch.zeros((num_reqs,), dtype=torch.int32, device=device)
    num_rejected = torch.zeros((num_reqs,), dtype=torch.int32, device=device)
    with_alts = num_alternates > 0 and k > 0
    alternates = (
        torch.full((num_reqs, num_alternates), -1, dtype=torch.int64, device=device)
        if with_alts
        else None
    )
    if num_reqs == 0:
        return sampled, num_sampled, num_rejected, alternates

    pair_width = 2 * k
    ranks = int(row_topk.shape[1]) // pair_width

    for req in range(num_reqs):
        start = int(cu_num_logits[req].item())
        end = int(cu_num_logits[req + 1].item())
        num_rows = min(max(end - start, 0), num_speculative_steps + 1)
        num_drafts = max(num_rows - 1, 0)
        # A draft past the cut has no live row after it, so relaxing it saves
        # nothing: the last live row gives its own target instead.
        live_drafts = num_drafts
        if dead_row_cut is not None:
            live_drafts = max(min(num_drafts, int(dead_row_cut[req].item())), 0)
        slot = int(idx_mapping[req].item())
        is_lite = int(lite_marks[slot].item()) != 0
        hist_len = max(int(total_lens[slot].item()), 0)
        scan_start = max(
            0, min(int(prefill_len[slot].item()), hist_len) - _PROMPT_SCAN_WINDOW
        )
        hist = [int(x) for x in all_token_ids[slot, scan_start:hist_len].tolist()]

        last_think_start = -1
        last_think_end = -1
        for idx_h, tok in enumerate(hist):
            if tok == think_start_id:
                last_think_start = idx_h
            elif tok == think_end_id:
                last_think_end = idx_h
        in_think = last_think_start >= 0 and last_think_end < last_think_start
        dsml_floor = max(0, last_think_end + 1)
        in_dsml = any(tok == dsml_token_id for tok in hist[dsml_floor:])

        targets: list[int] = []
        target_vals: list[float] = []
        for pos in range(num_rows):
            row = row_topk[start + pos]
            best_val = float(row[0].item())
            best_idx = int(row[k].item())
            for r in range(1, ranks):
                val = float(row[r * pair_width].item())
                idx = int(row[r * pair_width + k].item())
                v_nan = val != val
                b_nan = best_val != best_val
                if (v_nan and (not b_nan or idx < best_idx)) or (
                    not v_nan
                    and not b_nan
                    and (val > best_val or (val == best_val and idx < best_idx))
                ):
                    best_val = val
                    best_idx = idx
            targets.append(best_idx)
            target_vals.append(best_val)

        accepted = 0
        committed_hist = list(hist)
        for i in range(live_drafts):
            draft = int(draft_sampled[start + i + 1].item())
            target_id = targets[i]
            z_max = target_vals[i]
            take_draft = False
            if draft >= 0 and draft == target_id:
                take_draft = True
            elif (
                is_lite
                and not in_dsml
                and draft >= 0
                and draft != eos_token_id
                and target_id != eos_token_id
                and draft < special_id_floor
                and target_id < special_id_floor
                and z_max == z_max
            ):
                row = row_topk[start + i]
                found = False
                z_draft = float("-inf")
                higher = 0
                all_cands: list[tuple[float, int]] = []
                for r in range(ranks):
                    for c in range(k):
                        cv = float(row[r * pair_width + c].item())
                        ci = int(row[r * pair_width + k + c].item())
                        all_cands.append((cv, ci))
                        if ci == draft and not found:
                            found = True
                            z_draft = cv
                if found and z_draft == z_draft:
                    for cv, _ in all_cands:
                        if cv == cv and cv > z_draft:
                            higher += 1
                    global_rank = 1 + higher
                    gap_limit = think_relax_max_gap if in_think else relax_max_gap
                    if global_rank <= relax_top_k and (z_max - z_draft) <= gap_limit:
                        repeated = False
                        if anti_repeat_window > 0 and len(committed_hist) >= 1:
                            prev_1 = committed_hist[-1]
                            bi_win = min(_BIGRAM_REPEAT_WINDOW, anti_repeat_window)
                            tail_bi = committed_hist[max(0, len(committed_hist) - bi_win) :]
                            for p in range(len(tail_bi) - 1):
                                if tail_bi[p] == prev_1 and tail_bi[p + 1] == draft:
                                    repeated = True
                                    break
                            if not repeated and len(committed_hist) >= 2:
                                prev_2 = committed_hist[-2]
                                tail_tri = committed_hist[
                                    max(0, len(committed_hist) - anti_repeat_window) :
                                ]
                                for p in range(len(tail_tri) - 2):
                                    if (
                                        tail_tri[p] == prev_2
                                        and tail_tri[p + 1] == prev_1
                                        and tail_tri[p + 2] == draft
                                    ):
                                        repeated = True
                                        break
                        if not repeated:
                            take_draft = True

            if take_draft:
                sampled[req, i] = draft
                accepted += 1
                committed_hist.append(draft)
                if draft == think_end_id:
                    in_think = False
                elif draft == think_start_id:
                    in_think = True
                if draft == dsml_token_id:
                    in_dsml = True
            else:
                sampled[req, i] = target_id
                break

        if accepted == live_drafts and num_rows > live_drafts:
            sampled[req, live_drafts] = targets[live_drafts]

        active = 1 if int(seq_lens[req].item()) >= int(prefill_len[slot].item()) else 0
        count = accepted + 1
        if dead_row_cut is not None:
            count = min(count, int(dead_row_cut[req].item()) + 1)
        final_sampled = active * count
        num_sampled[req] = final_sampled
        num_rejected[req] = active * ((num_drafts + 1) - count)

        if with_alts and alternates is not None:
            last_pos = max(final_sampled - 1, 0)
            bonus_row = start + last_pos
            last_tok = int(sampled[req, last_pos].item())
            row = row_topk[bonus_row]
            picked: set[int] = set()
            for alt_rank in range(num_alternates):
                best_score = float("-inf")
                best_j = -1
                for j in range(ranks * k):
                    if j in picked:
                        continue
                    r = j // k
                    c = j % k
                    cv = float(row[r * pair_width + c].item())
                    ci = int(row[r * pair_width + k + c].item())
                    if ci == last_tok or cv != cv:
                        continue
                    if cv > best_score:
                        best_score = cv
                        best_j = j
                if best_j >= 0 and best_score != float("-inf"):
                    picked.add(best_j)
                    r = best_j // k
                    c = best_j % k
                    alternates[req, alt_rank] = int(row[r * pair_width + k + c].item())

    return sampled, num_sampled, num_rejected, alternates


@tilelang.jit(pass_configs=_PASS)
def lite_greedy_rejection_kernel(
    width: int,
    drafts_dtype: str,
    ranks: int,
    k: int,
    idx_dtype: str,
    dead_rows: bool = False,
    num_alternates: int = 0,
):
    rows, num_reqs, offsets_len = T.dynamic("rows, num_reqs, offsets_len")
    drafts_len, seq_lens_len, idx_len, cut_len = T.dynamic(
        "drafts_len, seq_lens_len, idx_len, cut_len"
    )
    prefill_len_n, lite_marks_n, total_lens_n = T.dynamic(
        "prefill_len_n, lite_marks_n, total_lens_n"
    )
    history_rows = T.dynamic("history_rows")
    history_cols = T.dynamic("history_cols")
    history_stride = T.dynamic("history_stride")

    pair_width = 2 * k
    candidates = ranks * k
    with_alts = num_alternates > 0 and k > 0
    alt_cols = max(num_alternates, 1)

    @T.prim_func
    def lite_greedy_rejection(
        sampled: T.Tensor((num_reqs, width), T.int64),
        num_sampled: T.Tensor((num_reqs,), T.int32),
        num_rejected: T.Tensor((num_reqs,), T.int32),
        alternates: T.Tensor((num_reqs, alt_cols), T.int64),
        row_topk: T.Tensor((rows, ranks * pair_width), T.float32),
        draft_sampled: T.Tensor((drafts_len,), drafts_dtype),
        cu_num_logits: T.Tensor((offsets_len,), T.int32),
        seq_lens: T.Tensor((seq_lens_len,), T.int32),
        idx_mapping: T.Tensor((idx_len,), idx_dtype),
        prefill_len: T.Tensor((prefill_len_n,), T.int32),
        dead_cut: T.Tensor((cut_len,), T.int32),
        lite_marks: T.Tensor((lite_marks_n,), T.int32),
        all_token_ids: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        total_lens: T.Tensor((total_lens_n,), T.int32),
        relax_top_k: T.int32,
        relax_max_gap: T.float32,
        think_relax_max_gap: T.float32,
        anti_repeat_window: T.int32,
        think_start_id: T.int32,
        think_end_id: T.int32,
        dsml_token_id: T.int32,
        eos_token_id: T.int32,
        special_id_floor: T.int32,
    ):
        with T.Kernel(num_reqs, threads=32) as req:
            tx = T.get_thread_binding()
            targets = T.alloc_shared((width,), T.int64)
            target_vals = T.alloc_shared((width,), T.float32)
            drafts = T.alloc_shared((width,), T.int64)
            s_last_think_start = T.alloc_shared((32,), T.int32)
            s_last_think_end = T.alloc_shared((32,), T.int32)
            s_dsml_pos = T.alloc_shared((32,), T.int32)
            s_bonus_row = T.alloc_shared((1,), T.int32)
            s_last = T.alloc_shared((1,), T.int64)

            start = T.cast(cu_num_logits[req], T.int64)
            end = T.cast(cu_num_logits[req + 1], T.int64)
            num_rows = T.min(T.max(end - start, T.int64(0)), T.int64(width))
            num_drafts = T.max(num_rows - T.int64(1), T.int64(0))
            live_drafts = T.alloc_var(T.int64, init=num_drafts)
            if dead_rows:
                live_drafts = T.max(
                    T.min(num_drafts, T.cast(dead_cut[req], T.int64)), T.int64(0)
                )
            state_slot = idx_mapping[req]
            is_lite = lite_marks[state_slot] != 0
            hist_len = T.max(total_lens[state_slot], 0)
            scan_start = T.max(
                0, T.min(prefill_len[state_slot], hist_len) - _PROMPT_SCAN_WINDOW
            )
            scan_count = hist_len - scan_start

            # 1. Parallel warp scan of the prompt's tail and everything generated since
            # for <think>, </think>, and DSML tool-call markers.
            local_ts = T.alloc_var(T.int32, init=-1)
            local_te = T.alloc_var(T.int32, init=-1)
            local_dsml = T.alloc_var(T.int32, init=-1)
            if is_lite:
                for step_h in T.serial(T.ceildiv(scan_count, 32)):
                    off = step_h * 32 + tx
                    if off < scan_count:
                        tok = all_token_ids[state_slot, scan_start + off]
                        if tok == think_start_id:
                            local_ts = off
                        elif tok == think_end_id:
                            local_te = off
                        elif tok == dsml_token_id:
                            local_dsml = off
            s_last_think_start[tx] = local_ts
            s_last_think_end[tx] = local_te
            s_dsml_pos[tx] = local_dsml

            # 2. Each lane pos < num_rows computes exact target argmax across TP ranks.
            for step_p in T.serial(T.ceildiv(width, 32)):
                pos = step_p * 32 + tx
                if T.cast(pos, T.int64) < num_rows:
                    b_val = T.alloc_var(
                        T.float32, init=row_topk[start + pos, 0]
                    )
                    b_idx = T.alloc_var(
                        T.int64, init=T.cast(row_topk[start + pos, k], T.int64)
                    )
                    for r in T.serial(1, ranks):
                        rv = row_topk[start + pos, r * pair_width]
                        ri = T.cast(row_topk[start + pos, r * pair_width + k], T.int64)
                        rv_nan = T.isnan(rv)
                        bv_nan = T.isnan(b_val)
                        take_r = (rv_nan & ((~bv_nan) | (ri < b_idx))) | (
                            (~rv_nan)
                            & (~bv_nan)
                            & ((rv > b_val) | ((rv == b_val) & (ri < b_idx)))
                        )
                        if take_r:
                            b_val = rv
                            b_idx = ri
                    targets[pos] = b_idx
                    target_vals[pos] = b_val
                    if T.cast(pos, T.int64) < num_drafts:
                        drafts[pos] = T.cast(draft_sampled[start + pos + 1], T.int64)
            T.sync_threads()

            # 3. Sequential block verification with guarded near-tie relaxation.
            if tx == 0:
                last_ts = T.alloc_var(T.int32, init=-1)
                last_te = T.alloc_var(T.int32, init=-1)
                last_ds = T.alloc_var(T.int32, init=-1)
                if is_lite:
                    for lane in T.unroll(32):
                        if s_last_think_start[lane] > last_ts:
                            last_ts = s_last_think_start[lane]
                        if s_last_think_end[lane] > last_te:
                            last_te = s_last_think_end[lane]
                        if s_dsml_pos[lane] > last_ds:
                            last_ds = s_dsml_pos[lane]
                in_think = T.alloc_var(
                    T.int32,
                    init=T.if_then_else((last_ts >= 0) & (last_te < last_ts), 1, 0),
                )
                in_dsml = T.alloc_var(
                    T.int32,
                    init=T.if_then_else((last_ds >= 0) & (last_ds > last_te), 1, 0),
                )
                accepted = T.alloc_var(T.int64, init=T.int64(0))
                verifying = T.alloc_var(T.int32, init=1)

                for i in T.serial(width - 1):
                    if (T.cast(i, T.int64) < live_drafts) & (verifying != 0):
                        d_tok = drafts[i]
                        t_tok = targets[i]
                        z_max = target_vals[i]
                        take_d = T.alloc_var(T.int32, init=0)
                        if (d_tok >= 0) & (d_tok == t_tok):
                            take_d = 1
                        elif (
                            is_lite
                            & (in_dsml == 0)
                            & (d_tok >= 0)
                            & (d_tok != T.cast(eos_token_id, T.int64))
                            & (t_tok != T.cast(eos_token_id, T.int64))
                            & (d_tok < T.cast(special_id_floor, T.int64))
                            & (t_tok < T.cast(special_id_floor, T.int64))
                            & (~T.isnan(z_max))
                        ):
                            found = T.alloc_var(T.int32, init=0)
                            z_draft = T.alloc_var(
                                T.float32, init=-T.infinity(T.float32)
                            )
                            for r in T.serial(ranks):
                                for c in T.serial(k):
                                    ci = T.cast(
                                        row_topk[start + i, r * pair_width + k + c],
                                        T.int64,
                                    )
                                    if (ci == d_tok) & (found == 0):
                                        found = 1
                                        z_draft = row_topk[
                                            start + i, r * pair_width + c
                                        ]
                            if (found != 0) & (~T.isnan(z_draft)):
                                higher = T.alloc_var(T.int32, init=0)
                                for r in T.serial(ranks):
                                    for c in T.serial(k):
                                        cv = row_topk[start + i, r * pair_width + c]
                                        if (~T.isnan(cv)) & (cv > z_draft):
                                            higher = higher + 1
                                gap_lim = T.if_then_else(
                                    in_think != 0,
                                    think_relax_max_gap,
                                    relax_max_gap,
                                )
                                if (1 + higher <= relax_top_k) & (
                                    (z_max - z_draft) <= gap_lim
                                ):
                                    repeated = T.alloc_var(T.int32, init=0)
                                    cur_len = hist_len + i
                                    if (anti_repeat_window > 0) & (cur_len >= 1):
                                        prev_1 = T.if_then_else(
                                            i >= 1,
                                            T.cast(sampled[req, T.max(i - 1, 0)], T.int32),
                                            all_token_ids[
                                                state_slot, T.max(hist_len - 1, 0)
                                            ],
                                        )
                                        bi_win = T.min(
                                            _BIGRAM_REPEAT_WINDOW, anti_repeat_window
                                        )
                                        bi_start = T.max(0, cur_len - bi_win)
                                        for p in T.serial(_BIGRAM_REPEAT_WINDOW):
                                            pos_a = bi_start + p
                                            if pos_a + 1 < cur_len:
                                                tok_a = T.if_then_else(
                                                    pos_a < hist_len,
                                                    all_token_ids[state_slot, pos_a],
                                                    T.cast(
                                                        sampled[
                                                            req,
                                                            T.min(
                                                                T.max(pos_a - hist_len, 0),
                                                                width - 1,
                                                            ),
                                                        ],
                                                        T.int32,
                                                    ),
                                                )
                                                tok_b = T.if_then_else(
                                                    pos_a + 1 < hist_len,
                                                    all_token_ids[state_slot, pos_a + 1],
                                                    T.cast(
                                                        sampled[
                                                            req,
                                                            T.min(
                                                                T.max(
                                                                    pos_a + 1 - hist_len, 0
                                                                ),
                                                                width - 1,
                                                            ),
                                                        ],
                                                        T.int32,
                                                    ),
                                                )
                                                if (tok_a == prev_1) & (
                                                    tok_b == T.cast(d_tok, T.int32)
                                                ):
                                                    repeated = 1
                                        if (repeated == 0) & (cur_len >= 2):
                                            prev_2 = T.if_then_else(
                                                i >= 2,
                                                T.cast(
                                                    sampled[req, T.max(i - 2, 0)], T.int32
                                                ),
                                                T.if_then_else(
                                                    i == 1,
                                                    all_token_ids[
                                                        state_slot, T.max(hist_len - 1, 0)
                                                    ],
                                                    all_token_ids[
                                                        state_slot, T.max(hist_len - 2, 0)
                                                    ],
                                                ),
                                            )
                                            tri_start = T.max(
                                                0, cur_len - anti_repeat_window
                                            )
                                            tri_steps = cur_len - tri_start - 2
                                            for p in T.serial(tri_steps):
                                                pos_a = tri_start + p
                                                tok_0 = T.if_then_else(
                                                    pos_a < hist_len,
                                                    all_token_ids[state_slot, pos_a],
                                                    T.cast(
                                                        sampled[
                                                            req,
                                                            T.min(
                                                                T.max(pos_a - hist_len, 0),
                                                                width - 1,
                                                            ),
                                                        ],
                                                        T.int32,
                                                    ),
                                                )
                                                tok_1 = T.if_then_else(
                                                    pos_a + 1 < hist_len,
                                                    all_token_ids[state_slot, pos_a + 1],
                                                    T.cast(
                                                        sampled[
                                                            req,
                                                            T.min(
                                                                T.max(
                                                                    pos_a + 1 - hist_len, 0
                                                                ),
                                                                width - 1,
                                                            ),
                                                        ],
                                                        T.int32,
                                                    ),
                                                )
                                                tok_2 = T.if_then_else(
                                                    pos_a + 2 < hist_len,
                                                    all_token_ids[state_slot, pos_a + 2],
                                                    T.cast(
                                                        sampled[
                                                            req,
                                                            T.min(
                                                                T.max(
                                                                    pos_a + 2 - hist_len, 0
                                                                ),
                                                                width - 1,
                                                            ),
                                                        ],
                                                        T.int32,
                                                    ),
                                                )
                                                if (
                                                    (tok_0 == prev_2)
                                                    & (tok_1 == prev_1)
                                                    & (tok_2 == T.cast(d_tok, T.int32))
                                                ):
                                                    repeated = 1
                                    if repeated == 0:
                                        take_d = 1

                        if take_d != 0:
                            sampled[req, i] = d_tok
                            accepted = accepted + T.int64(1)
                            if d_tok == T.cast(think_end_id, T.int64):
                                in_think = 0
                            elif d_tok == T.cast(think_start_id, T.int64):
                                in_think = 1
                            if d_tok == T.cast(dsml_token_id, T.int64):
                                in_dsml = 1
                        else:
                            sampled[req, i] = t_tok
                            verifying = 0

                if accepted == live_drafts:
                    sampled[req, live_drafts] = targets[live_drafts]
                active = T.cast(seq_lens[req] >= prefill_len[state_slot], T.int32)
                count = T.alloc_var(T.int32, init=T.cast(accepted + 1, T.int32))
                if dead_rows:
                    count = T.min(count, dead_cut[req] + 1)
                final_sampled = active * count
                num_sampled[req] = final_sampled
                num_rejected[req] = active * (T.cast(num_drafts + 1, T.int32) - count)
                if with_alts:
                    last_pos = T.max(final_sampled - 1, 0)
                    s_bonus_row[0] = T.cast(start, T.int32) + last_pos
                    s_last[0] = sampled[req, last_pos]

            if with_alts:
                T.sync_threads()
                picked = T.alloc_shared((alt_cols,), T.int32)
                s_scores = T.alloc_shared((32,), T.float32)
                s_j = T.alloc_shared((32,), T.int32)
                bonus_row = T.alloc_var(T.int32, init=s_bonus_row[0])
                last_tok = T.alloc_var(T.int64, init=s_last[0])
                for alt_rank in T.unroll(num_alternates):
                    my_best = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                    my_j = T.alloc_var(T.int32, init=_NO_INDEX)
                    for step_c in T.serial(T.ceildiv(candidates, 32)):
                        j = step_c * 32 + tx
                        if j < candidates:
                            val = row_topk[bonus_row, (j // k) * 2 * k + j % k]
                            idx = T.cast(
                                row_topk[bonus_row, (j // k) * 2 * k + k + j % k],
                                T.int64,
                            )
                            free = T.alloc_var(T.int32, init=1)
                            for prev_r in T.serial(alt_rank):
                                free = free & T.cast(picked[prev_r] != j, T.int32)
                            if (
                                (free != 0)
                                & (idx != last_tok)
                                & (~T.isnan(val))
                                & ((val > my_best) | ((val == my_best) & (j < my_j)))
                            ):
                                my_best = val
                                my_j = j
                    s_scores[tx] = my_best
                    s_j[tx] = my_j
                    T.sync_threads()
                    if tx == 0:
                        win_score = T.alloc_var(T.float32, init=-T.infinity(T.float32))
                        win_j = T.alloc_var(T.int32, init=_NO_INDEX)
                        for lane in T.unroll(32):
                            ls = s_scores[lane]
                            lj = s_j[lane]
                            if (lj != _NO_INDEX) & (
                                (ls > win_score) | ((ls == win_score) & (lj < win_j))
                            ):
                                win_score = ls
                                win_j = lj
                        picked[alt_rank] = win_j
                        if (win_j == _NO_INDEX) | (win_score == -T.infinity(T.float32)):
                            alternates[req, alt_rank] = T.int64(-1)
                        else:
                            alternates[req, alt_rank] = T.cast(
                                row_topk[
                                    bonus_row,
                                    (win_j // k) * 2 * k + k + win_j % k,
                                ],
                                T.int64,
                            )
                    T.sync_threads()

    return lite_greedy_rejection


def lite_greedy_key(
    width: int,
    drafts_dtype: torch.dtype,
    ranks: int,
    k: int,
    idx_dtype: torch.dtype,
    dead_rows: bool,
    num_alternates: int,
) -> tuple:
    return (
        int(width),
        _DTYPES[drafts_dtype],
        int(ranks),
        int(k),
        _DTYPES[idx_dtype],
        bool(dead_rows),
        int(num_alternates) if k > 0 else 0,
    )


@cache
def _bound_lite_greedy(
    width: int,
    drafts_dtype_str: str,
    ranks: int,
    k: int,
    idx_dtype_str: str,
    dead_rows: bool,
    num_alternates: int,
):
    return lite_greedy_rejection_kernel(
        width,
        drafts_dtype_str,
        ranks,
        k,
        idx_dtype_str,
        dead_rows=dead_rows,
        num_alternates=num_alternates,
    )


def declare_lite_greedy_kernels(
    *,
    step_widths: Sequence[int],
    tp_size: int,
    k: int,
    num_alternates: int = 0,
    draft_dtypes: Sequence[torch.dtype] = (torch.int32, torch.int64),
    idx_dtypes: Sequence[torch.dtype] = (torch.int32, torch.int64),
) -> None:
    """Declare ``lite_greedy_rejection_kernel`` variants for boot JIT warmup:
    ``draft_dtypes`` and ``idx_dtypes`` are those of the launches' drafts and row
    mapping."""
    widths = tuple(dict.fromkeys(int(s) + 1 for s in step_widths))
    alts = (0, int(num_alternates)) if num_alternates > 0 else (0,)
    prepare.declare(
        lambda: [
            prepare.call(
                lite_greedy_rejection_kernel,
                w,
                drafts_dt,
                int(tp_size),
                int(k),
                idx_dt,
                dead_rows=dead,
                num_alternates=alt,
            )
            for w in widths
            for drafts_dt in (_DTYPES[dtype] for dtype in draft_dtypes)
            for idx_dt in (_DTYPES[dtype] for dtype in idx_dtypes)
            for dead in (False, True)
            for alt in alts
        ]
    )


def lite_greedy_rejection_sample_fused(
    row_topk: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
    seq_lens: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    lite_marks: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_lens: torch.Tensor,
    *,
    k: int,
    relax_top_k: int = 4,
    relax_max_gap: float = 0.75,
    think_relax_max_gap: float = 0.35,
    anti_repeat_window: int = 512,
    think_start_id: int = DEFAULT_THINK_START_ID,
    think_end_id: int = DEFAULT_THINK_END_ID,
    dsml_token_id: int = DEFAULT_DSML_TOKEN_ID,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
    special_id_floor: int = DEFAULT_SPECIAL_ID_FLOOR,
    dead_row_cut: torch.Tensor | None = None,
    num_alternates: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run guarded near-tie greedy verification over gathered ``row_topk``."""
    if not row_topk.is_cuda:
        return lite_greedy_verify_reference(
            row_topk,
            draft_sampled,
            cu_num_logits,
            num_speculative_steps,
            seq_lens,
            idx_mapping,
            prefill_len,
            lite_marks,
            all_token_ids,
            total_lens,
            k=k,
            relax_top_k=relax_top_k,
            relax_max_gap=relax_max_gap,
            think_relax_max_gap=think_relax_max_gap,
            anti_repeat_window=anti_repeat_window,
            think_start_id=think_start_id,
            think_end_id=think_end_id,
            dsml_token_id=dsml_token_id,
            eos_token_id=eos_token_id,
            special_id_floor=special_id_floor,
            dead_row_cut=dead_row_cut,
            num_alternates=num_alternates,
        )

    num_reqs = int(cu_num_logits.shape[0]) - 1
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    num_rejected = sampled.new_empty(num_reqs, dtype=torch.int32)
    with_alts = num_alternates > 0 and k > 0
    alternates = (
        sampled.new_empty(num_reqs, num_alternates, dtype=torch.int64)
        if with_alts
        else None
    )
    if num_reqs == 0:
        return sampled, num_sampled, num_rejected, alternates

    pair_width = 2 * k
    if row_topk.shape[1] % pair_width:
        raise ValueError(
            f"{row_topk.shape[1]} top-k columns are not divisible by 2 * k ({pair_width})"
        )
    ranks = int(row_topk.shape[1]) // pair_width
    key = lite_greedy_key(
        num_speculative_steps + 1,
        draft_sampled.dtype,
        ranks,
        k,
        idx_mapping.dtype,
        dead_row_cut is not None,
        num_alternates if with_alts else 0,
    )
    kernel = _bound_lite_greedy(*key)
    kernel(
        sampled,
        num_sampled,
        num_rejected,
        alternates
        if alternates is not None
        else sampled.view(-1)[:num_reqs].view(num_reqs, 1),
        row_topk,
        draft_sampled,
        cu_num_logits,
        seq_lens,
        idx_mapping,
        prefill_len,
        dead_row_cut if dead_row_cut is not None else num_sampled,
        lite_marks,
        all_token_ids,
        total_lens,
        int(relax_top_k),
        float(relax_max_gap),
        float(think_relax_max_gap),
        int(anti_repeat_window),
        int(think_start_id),
        int(think_end_id),
        int(dsml_token_id),
        int(eos_token_id),
        int(special_id_floor),
    )
    return sampled, num_sampled, num_rejected, alternates


__all__ = [
    "DEFAULT_DSML_TOKEN_ID",
    "DEFAULT_EOS_TOKEN_ID",
    "DEFAULT_SPECIAL_ID_FLOOR",
    "DEFAULT_THINK_END_ID",
    "DEFAULT_THINK_START_ID",
    "declare_lite_greedy_kernels",
    "lite_greedy_key",
    "lite_greedy_rejection_kernel",
    "lite_greedy_rejection_sample_fused",
    "lite_greedy_verify_reference",
]
