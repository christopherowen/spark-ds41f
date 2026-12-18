# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OEA (Online Expert Affinity) multi-session expert pooling for DeepSeek-V4.1.

Defaults completely OFF (``SPARK_DS41F_OEA=""``) so ``profile=exact`` allocates
zero state, compiles zero extra kernels, and runs bit-identically to stock.

When enabled (e.g. ``SPARK_DS41F_OEA="2,24,9"`` -> ``k0=2, kp=24, min_rows=9``),
multi-session decode batches (``num_reqs >= 2`` and ``live_rows >= min_rows``)
pool routed experts across tokens in each target MoE layer (``num_experts=384,
top_k=6``; never drafter ``128/3``):

  - Scoring is exact DeepSeek-V4.1 ``sqrt(softplus(x))`` (not sigmoid), with
    exact vision ``bias_vl`` (sentinel ``129264``), lowest-ID tie-breaking, and
    unbiased renormalization ``* routed_scaling_factor`` (1.5).
  - Each non-bypass token keeps its exact top-``k0`` anchor experts and marks
    them in a 384-bit consensus mask ``cmask[12]``. Exact-bypass tokens
    (``in_dsml`` when ``SPARK_DS41F_OEA_DSML_EXACT=1``, or ``in_think`` when
    ``live_rows <= SPARK_DS41F_OEA_THINK_MAX_ROWS``) keep exact top-6 routing
    and mark their 6 chosen experts in ``cmask[12]``.
  - Remaining ``top_k - k0`` slots of each pooled token prefer experts within
    its own top-``kp`` biased-score candidates whose bit is set in ``cmask``,
    falling back in exact score order when fewer than ``top_k - k0`` candidates
    match.
  - When ``meta[0] == 0`` (solo request, prefill, or ``live_rows < min_rows``),
    the OEA kernels execute the exact stock top-6 routing bit-for-bit, allowing
    a single CUDA graph per batch size to serve both solo and multi-session.
"""

# No `from __future__ import annotations`: TileLang reads prim_func annotations
# eagerly so symbolic tensor shapes resolve at trace time.
from dataclasses import dataclass
from functools import cache
import os
from typing import Any, Optional

import tilelang
import tilelang.language as T
import torch
from vllm.logger import init_logger

from . import pdl

logger = init_logger(__name__)

OEA_NUM_EXPERTS = 384
OEA_TOP_K = 6
OEA_CMASK_WORDS = OEA_NUM_EXPERTS // 32  # 12 uint32 words = 384 bits
OEA_SMALL_MAX_ROWS = 32
OEA_LARGE_MAX_ROWS = 256

# Bit flags in OEAState.row_flags[row]
OEA_FLAG_IN_THINK = 1
OEA_FLAG_IN_DSML = 2

# DeepSeek-V4.1-Flash tokenizer IDs (verified from tokenizer.json)
TOKEN_EOS = 1
TOKEN_LT = 30  # '<'
TOKEN_LT_SLASH = 1718  # '</'
TOKEN_DSML_CALLS = 10699  # 'Ġcalls'
TOKEN_DSML_FUNCTION = 2019  # 'Ġfunction'
TOKEN_DSML_FUNCTION_NS = 8701  # 'function'
TOKEN_DSML_TOOL = 4105  # 'Ġtool'
TOKEN_DSML_ALLS = 12548  # 'alls'
TOKEN_USER = 128803  # '<｜User｜>'
TOKEN_ASSISTANT = 128804  # '<｜Assistant｜>'
TOKEN_TOOL_CALLS_BEGIN = 128806  # '<｜tool▁calls▁begin｜>'
TOKEN_TOOL_CALLS_END = 128807  # '<｜tool▁calls▁end｜>'
TOKEN_THINK_START = 128821  # '<think>'
TOKEN_THINK_END = 128822  # '</think>'
TOKEN_DSML_ATOM = 128825  # '｜DSML｜'
TOKEN_DSML_OPEN = 128840  # '<dsml:'
TOKEN_DSML_CLOSE = 128841  # '</dsml:'

_WARP = 32
_VECTOR = 4
_PREP_THREADS = 256
_FIRST_SCAN_WINDOW = 8192
_DTYPES = {torch.int32: "int32", torch.int64: "int64"}


@dataclass(frozen=True)
class OEAConfig:
    k0: int
    kp: int
    min_rows: int
    dsml_exact: bool = True
    think_max_rows: int = 16


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw, 0)
    except ValueError:
        logger.warning("[oea] ignoring invalid %s=%r (default %d)", name, raw, default)
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    logger.warning("[oea] ignoring invalid %s=%r (default %s)", name, raw, default)
    return default


def oea_config() -> Optional[OEAConfig]:
    """Parse ``SPARK_DS41F_OEA`` (e.g. ``"2,24,9"``), returning ``None`` when off."""
    raw = os.environ.get("SPARK_DS41F_OEA", "").strip()
    if not raw or raw.lower() in ("0", "off", "false", "none"):
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        logger.warning(
            "[oea] ignoring malformed SPARK_DS41F_OEA=%r (expected 'k0,kp,min_rows')",
            raw,
        )
        return None
    try:
        k0, kp, min_rows = (int(p) for p in parts)
    except ValueError:
        logger.warning("[oea] ignoring non-integer SPARK_DS41F_OEA=%r", raw)
        return None
    if not (1 <= k0 <= OEA_TOP_K and OEA_TOP_K <= kp <= OEA_NUM_EXPERTS and min_rows >= 1):
        logger.warning(
            "[oea] ignoring out-of-range SPARK_DS41F_OEA=%r "
            "(need 1<=k0<=%d, %d<=kp<=%d, min_rows>=1)",
            raw,
            OEA_TOP_K,
            OEA_TOP_K,
            OEA_NUM_EXPERTS,
        )
        return None
    dsml_exact = _env_bool("SPARK_DS41F_OEA_DSML_EXACT", True)
    think_max_rows = max(0, _env_int("SPARK_DS41F_OEA_THINK_MAX_ROWS", 16))
    return OEAConfig(
        k0=k0,
        kp=kp,
        min_rows=min_rows,
        dsml_exact=dsml_exact,
        think_max_rows=think_max_rows,
    )


# ---------------------------------------------------------------------------
# Single-launch OEA State Preparation Kernel (zero CPU-GPU sync)
# ---------------------------------------------------------------------------


@T.macro
def _oea_step_token(tok, prev_tok, has_nxt, nxt, st):
    """Update ``st = [think, dsml, hold_back]`` for one token with flat nesting."""
    if tok == TOKEN_THINK_START:
        st[0] = 1
        st[1] = 0
    if tok == TOKEN_THINK_END:
        st[0] = 0
    if (tok == TOKEN_USER) | (tok == TOKEN_ASSISTANT) | (tok == TOKEN_EOS):
        st[0] = 0
        st[1] = 0
    if (tok == TOKEN_TOOL_CALLS_BEGIN) | (tok == TOKEN_DSML_OPEN):
        st[1] = 1
    if (tok == TOKEN_TOOL_CALLS_END) | (tok == TOKEN_DSML_CLOSE):
        st[1] = 0
    if tok == TOKEN_DSML_ATOM:
        is_close_name = (
            (nxt == TOKEN_DSML_CALLS)
            | (nxt == TOKEN_DSML_FUNCTION)
            | (nxt == TOKEN_DSML_FUNCTION_NS)
            | (nxt == TOKEN_DSML_TOOL)
            | (nxt == TOKEN_DSML_ALLS)
        )
        if prev_tok == TOKEN_LT_SLASH:
            if has_nxt != 0:
                if is_close_name:
                    st[1] = 0
            else:
                st[2] = 1
        else:
            st[1] = 1


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def prepare_oea_state_kernel(idx_dtype: str = "int64", ids_dtype: str = "int32"):
    """Single-CTA kernel updating ``OEAState`` in place with zero CPU-GPU sync.

    In one launch:
      1. Zeroes ``cmask_all[0..num_layers-1, 0..11]`` for all target MoE layers.
      2. Counts ``live_rows`` across ``0..num_tokens_padded-1`` excluding ``is_padding``
         and writes ``meta[0] = (allow_oea != 0 and live_rows >= min_rows)`` and
         ``meta[1] = live_rows``.
      3. Advances per-request committed ``(scan_pos, in_think, in_dsml)`` over
         ``all_token_ids[req_idx, scan_pos .. num_computed_tokens[req_idx]]``.
      4. Populates ``row_flags[t]`` for every live row ``t`` using local state
         advanced over the step's ``input_ids`` (never mutating committed state
         with unverified draft tokens), zeroing padding rows.
    """
    flags_len = T.dynamic("flags_len")
    num_layers = T.dynamic("num_layers")
    num_reqs = T.dynamic("num_reqs")
    starts_len = T.dynamic("starts_len")
    ids_len = T.dynamic("ids_len")
    pad_len = T.dynamic("pad_len")
    max_reqs = T.dynamic("max_reqs")
    history_rows = T.dynamic("history_rows")
    history_cols = T.dynamic("history_cols")
    history_stride = T.dynamic("history_stride")

    @T.prim_func
    def prepare_oea_state(
        row_flags: T.Tensor((flags_len,), T.int32),
        meta: T.Tensor((2,), T.int32),
        cmask_all: T.Tensor((num_layers, OEA_CMASK_WORDS), T.uint32),
        scan_pos: T.Tensor((max_reqs,), T.int32),
        in_think: T.Tensor((max_reqs,), T.int32),
        in_dsml: T.Tensor((max_reqs,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        input_ids: T.Tensor((ids_len,), ids_dtype),
        is_padding: T.Tensor((pad_len,), T.bool),
        num_computed_tokens: T.Tensor((max_reqs,), T.int32),
        all_token_ids: T.StridedTensor(
            (history_rows, history_cols), (history_stride, 1), T.int32
        ),
        num_tokens_padded: T.int32,
        allow_oea: T.int32,
        min_rows: T.int32,
        has_padding: T.int32,
    ):
        with T.Kernel(1, threads=_PREP_THREADS):
            tx = T.get_thread_binding()
            warp = tx // _WARP
            lane = tx % _WARP
            warp_counts = T.alloc_shared((_PREP_THREADS // _WARP,), T.int32)

            # 1. Clear all layers' consensus masks in parallel.
            total_cmask = num_layers * OEA_CMASK_WORDS
            c_idx = T.alloc_var(T.int32, init=tx)
            while c_idx < total_cmask:
                cmask_all[c_idx // OEA_CMASK_WORDS, c_idx % OEA_CMASK_WORDS] = T.uint32(0)
                c_idx += _PREP_THREADS

            # 2. Clear row_flags and count live (non-padding) rows in [0, num_tokens_padded).
            sched_end = T.alloc_var(
                T.int32,
                init=T.if_then_else(num_reqs > 0, query_start_loc[num_reqs], 0),
            )
            my_live = T.alloc_var(T.int32, init=0)
            t_idx = T.alloc_var(T.int32, init=tx)
            while t_idx < num_tokens_padded:
                row_flags[t_idx] = 0
                if t_idx < sched_end:
                    if has_padding == 0:
                        my_live += 1
                    elif not is_padding[t_idx]:
                        my_live += 1
                t_idx += _PREP_THREADS

            # Block-wide sum of my_live across 256 threads (8 warps).
            my_live = T.warp_reduce_sum(my_live)
            if lane == 0:
                warp_counts[warp] = my_live
            T.sync_threads()
            if tx == 0:
                total_live = T.alloc_var(T.int32, init=0)
                for w in T.unroll(_PREP_THREADS // _WARP):
                    total_live += warp_counts[w]
                meta[1] = total_live
                meta[0] = T.if_then_else(
                    (allow_oea != 0) & (total_live >= min_rows), 1, 0
                )

            # 3 & 4. Per-request incremental state scan + step row_flags assignment.
            st = T.alloc_local((3,), T.int32)
            cur_st = T.alloc_local((3,), T.int32)
            r_idx = T.alloc_var(T.int32, init=tx)
            while r_idx < num_reqs:
                req = T.cast(idx_mapping[r_idx], T.int32)
                if (req >= 0) & (req < max_reqs):
                    pos = T.alloc_var(T.int32, init=scan_pos[req])
                    st[0] = in_think[req]
                    st[1] = in_dsml[req]
                    st[2] = 0
                    end_pos = T.alloc_var(T.int32, init=num_computed_tokens[req])
                    if end_pos > history_cols:
                        end_pos = history_cols
                    if pos < 0:
                        pos = 0
                    if pos > end_pos:
                        pos = 0
                        st[0] = 0
                        st[1] = 0
                    if (pos == 0) & (end_pos > _FIRST_SCAN_WINDOW):
                        pos = end_pos - _FIRST_SCAN_WINDOW

                    prev_tok = T.alloc_var(
                        T.int32,
                        init=T.if_then_else(
                            pos > 0, all_token_ids[req, T.max(pos - 1, 0)], -1
                        ),
                    )
                    p = T.alloc_var(T.int32, init=pos)
                    while p < end_pos:
                        tok = all_token_ids[req, p]
                        has_nxt = T.if_then_else(p + 1 < end_pos, 1, 0)
                        nxt = T.if_then_else(
                            p + 1 < end_pos,
                            all_token_ids[req, T.min(p + 1, end_pos - 1)],
                            -1,
                        )
                        _oea_step_token(tok, prev_tok, has_nxt, nxt, st)
                        prev_tok = tok
                        p += 1

                    new_scan = T.if_then_else(
                        st[2] != 0, T.max(end_pos - 2, 0), end_pos
                    )
                    scan_pos[req] = new_scan
                    in_think[req] = st[0]
                    in_dsml[req] = st[1]

                    # Propagate local flags across this step's scheduled tokens.
                    q0 = query_start_loc[r_idx]
                    q1 = query_start_loc[r_idx + 1]
                    cur_st[0] = st[0]
                    cur_st[1] = st[1]
                    cur_st[2] = 0
                    cur_prev = T.alloc_var(T.int32, init=prev_tok)
                    q_lim = T.min(q1, num_tokens_padded)
                    q = T.alloc_var(T.int32, init=q0)
                    while q < q_lim:
                        is_pad_q = T.alloc_var(T.int32, init=0)
                        if has_padding != 0:
                            if is_padding[q]:
                                is_pad_q = 1
                        if is_pad_q == 0:
                            tok_q = T.cast(input_ids[q], T.int32)
                            has_nq = T.if_then_else(q + 1 < q_lim, 1, 0)
                            nxt_q = T.if_then_else(
                                q + 1 < q_lim,
                                T.cast(input_ids[T.min(q + 1, q_lim - 1)], T.int32),
                                -1,
                            )
                            _oea_step_token(tok_q, cur_prev, has_nq, nxt_q, cur_st)
                            row_flags[q] = (cur_st[0] & 1) | ((cur_st[1] & 1) << 1)
                            cur_prev = tok_q
                        q += 1
                r_idx += _PREP_THREADS

    return prepare_oea_state


@cache
def _bound_prepare_kernel(idx_dtype: str, ids_dtype: str):
    return prepare_oea_state_kernel(idx_dtype, ids_dtype)


class OEAState:
    """Persistent GPU state owned by ``DeepseekV41ModelState`` for OEA routing."""

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        *,
        num_layers: int = 40,
        device: torch.device,
        config: OEAConfig,
    ) -> None:
        self.max_num_reqs = int(max_num_reqs)
        self.max_num_tokens = int(max_num_tokens)
        self.num_layers = int(num_layers)
        self.device = device
        self.config = config

        self.row_flags = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device=device
        )
        self.meta = torch.zeros(2, dtype=torch.int32, device=device)
        self.cmask_all = torch.zeros(
            (self.num_layers, OEA_CMASK_WORDS), dtype=torch.uint32, device=device
        )
        self.scan_pos = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.in_think = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.in_dsml = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self._no_pad = torch.zeros(1, dtype=torch.bool, device=device)

    def reset_request(self, req_index: int) -> None:
        """Stream-ordered reset of per-request OEA scanner state on ``add_request``."""
        if 0 <= req_index < self.max_num_reqs:
            self.scan_pos[req_index : req_index + 1].zero_()
            self.in_think[req_index : req_index + 1].zero_()
            self.in_dsml[req_index : req_index + 1].zero_()

    def prepare_dummy(self, num_tokens: int) -> None:
        """Zero step state for CUDA graph capture (one graph serves solo & multi-session)."""
        self.meta.zero_()
        n = min(max(int(num_tokens), 0), self.max_num_tokens)
        if n > 0:
            self.row_flags[:n].zero_()
        self.cmask_all.zero_()

    def prepare_step(self, input_batch: Any, req_states: Any) -> None:
        """Launch single-CTA GPU state update in ``prepare_inputs`` (zero CPU-GPU sync)."""
        num_reqs = int(input_batch.num_reqs)
        num_tokens_padded = min(
            int(input_batch.num_tokens_after_padding), self.max_num_tokens
        )
        if num_tokens_padded <= 0:
            self.meta.zero_()
            return
        allow_oea = (
            1
            if (not getattr(input_batch, "has_prefill", False) and num_reqs >= 2)
            else 0
        )
        idx_mapping = input_batch.idx_mapping[:num_reqs]
        query_start_loc = input_batch.query_start_loc[: num_reqs + 1]
        input_ids = input_batch.input_ids[:num_tokens_padded]
        is_padding = getattr(input_batch, "is_padding", None)
        has_padding = 1 if is_padding is not None else 0
        pad_tensor = (
            is_padding[:num_tokens_padded] if is_padding is not None else self._no_pad
        )
        num_computed = req_states.num_computed_tokens.gpu
        all_token_ids = req_states.all_token_ids.gpu

        kernel = _bound_prepare_kernel(
            _DTYPES[idx_mapping.dtype], _DTYPES[input_ids.dtype]
        )
        kernel(
            self.row_flags,
            self.meta,
            self.cmask_all,
            self.scan_pos,
            self.in_think,
            self.in_dsml,
            idx_mapping,
            query_start_loc,
            input_ids,
            pad_tensor,
            num_computed,
            all_token_ids,
            num_tokens_padded,
            allow_oea,
            self.config.min_rows,
            has_padding,
        )


# ---------------------------------------------------------------------------
# Shared Warp Helpers for Two-Tier OEA Routing Kernels (E=384, top_k=6)
# ---------------------------------------------------------------------------


@T.macro
def _warp_pick_best(scores, ids, per_lane):
    """Pick highest biased score across 32 lanes with lowest-ID tie-break and mask it out."""
    best_score = T.alloc_var(T.float32, init=-T.infinity(T.float32))
    best_idx = T.alloc_var(T.int32, init=-1)
    for i in T.unroll(0, per_lane):
        if scores[i] > best_score:
            best_score = scores[i]
            best_idx = ids[i]
    bits = T.reinterpret(best_score, T.int32)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    top = T.warp_reduce_max(key)
    winner = T.warp_reduce_min(T.if_then_else(key == top, best_idx, 0x7FFFFFFF))
    for i in T.unroll(0, per_lane):
        if ids[i] == winner:
            scores[i] = -T.infinity(T.float32)
    return winner


@T.macro
def _load_and_score_row(
    P,
    bias,
    image_bias,
    image_token_mask,
    unbiased,
    bias_local,
    scores,
    ids,
    row,
    token,
    lane,
    shards,
    num_experts,
    per_lane,
    image_mask,
    image_ids,
    image_lo,
    image_count,
):
    """Sum split-K partials in shard order, check finiteness, score via sqrt(softplus)."""
    finite = T.alloc_var(T.bool, init=True)
    is_image = T.alloc_var(T.bool, init=False)
    if image_mask and image_ids is not None:
        is_image = (image_token_mask[row] >= image_lo) & (
            image_token_mask[row] < image_lo + image_count
        )
    elif image_mask:
        is_image = image_token_mask[row]
    else:
        is_image = False

    T.fill(ids, -1)
    T.fill(scores, -T.infinity(T.float32))
    T.fill(bias_local, 0.0)
    for i in T.unroll(0, per_lane // _VECTOR):
        start = i * _VECTOR * _WARP + lane * _VECTOR
        if start < num_experts:
            for j in T.vectorized(_VECTOR):
                scores[i * _VECTOR + j] = P[0, row, start + j]
                bias_local[i * _VECTOR + j] = (
                    image_bias[start + j] if is_image else bias[start + j]
                )
            for s in T.serial(1, shards):
                for j in T.vectorized(_VECTOR):
                    scores[i * _VECTOR + j] += P[s, row, start + j]
            for j in T.unroll(_VECTOR):
                if not T.isfinite(scores[i * _VECTOR + j]):
                    finite = False
    row_finite = T.warp_reduce_min(T.if_then_else(finite, 1, 0))
    if row_finite != 0:
        for i in T.unroll(0, T.ceildiv(num_experts, _VECTOR * _WARP)):
            start = i * _VECTOR * _WARP + lane * _VECTOR
            if start < num_experts:
                for j in T.unroll(_VECTOR):
                    x = scores[i * _VECTOR + j]
                    scores[i * _VECTOR + j] = T.sqrt(
                        T.Select(x > 20.0, x, T.log1p(T.exp(x)))
                    )
                for j in T.vectorized(_VECTOR):
                    unbiased[token, start + j] = scores[i * _VECTOR + j]
                    scores[i * _VECTOR + j] += bias_local[i * _VECTOR + j]
                    ids[i * _VECTOR + j] = start + j
        T.sync_warp()
    return row_finite


@T.macro
def _write_renormalized(
    unbiased,
    topk_idx,
    topk_weights,
    row,
    token,
    lane,
    chosen_idx,
    num_topk,
    routed_scaling_factor,
):
    """Exact unbiased score renormalization * routed_scaling_factor (router.py:1079-1088)."""
    chosen_score = T.alloc_var(T.float32, init=0.0)
    if lane < num_topk:
        chosen_score = unbiased[token, chosen_idx]
    total = T.alloc_var(T.float32, init=chosen_score)
    for i in T.unroll(0, 5):
        total += T.shfl_xor(total, 1 << (4 - i))
    total += 1e-20
    if lane < num_topk:
        topk_idx[row, lane] = chosen_idx
        topk_weights[row, lane] = chosen_score / total * routed_scaling_factor


# ---------------------------------------------------------------------------
# Tier 1: route_partials_oea_small (9 <= M <= 32, single CTA, 32 warps = 1024 threads)
# ---------------------------------------------------------------------------


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def route_partials_oea_small(
    num_topk: int,
    num_experts: int,
    shards: int,
    image_mask: bool,
    routing_mask: bool,
    k0: int = 2,
    kp: int = 24,
    dsml_exact: bool = True,
    think_max_rows: int = 16,
    image_ids: Optional[str] = None,
    image_lo: int = 0,
    image_count: int = 0,
    padding: bool = False,
):
    """Single-CTA OEA router for ``M <= 32`` (``warps=32, threads=1024``).

    Uses ``__shared__ cmask[12]`` and a ``row_valid`` predicate with zero early
    returns so all 1024 threads reach ``T.sync_threads()`` deadlock-free.
    When ``meta[0] == 0``, matches stock ``route_partials`` bit-for-bit.
    """
    assert num_experts == OEA_NUM_EXPERTS and num_topk == OEA_TOP_K
    assert 1 <= k0 <= num_topk <= kp <= num_experts
    warps = 32
    threads = warps * _WARP
    per_lane = tilelang.cdiv(tilelang.cdiv(num_experts, _WARP), _VECTOR) * _VECTOR
    rows, image_len, mask_len, flags_len = T.dynamic(
        "rows, image_len, mask_len, flags_len"
    )
    image_dtype = image_ids if image_ids is not None else T.bool

    @T.prim_func
    def router_partials_oea_small(
        P: T.Tensor((shards, rows, num_experts), T.float32),
        bias: T.Tensor((num_experts,), T.float32),
        image_bias: T.Tensor((num_experts,), T.float32),
        image_token_mask: T.Tensor((image_len,), image_dtype),
        route_mask: T.Tensor((mask_len,), T.bool),
        row_flags: T.Tensor((flags_len,), T.int32),
        meta: T.Tensor((2,), T.int32),
        topk_idx: T.Tensor((rows, num_topk), T.int64),
        topk_weights: T.Tensor((rows, num_topk), T.float32),
        routed_scaling_factor: T.float32,
    ):
        with T.Kernel(1, threads=threads):
            pdl.chain()
            thread = T.get_thread_binding()
            token = thread // _WARP
            row = token
            lane = thread % _WARP

            unbiased = T.alloc_shared((warps, num_experts), T.float32)
            cmask = T.alloc_shared((OEA_CMASK_WORDS,), T.uint32)
            bias_local = T.alloc_local((per_lane,), T.float32)
            scores = T.alloc_local((per_lane,), T.float32)
            ids = T.alloc_local((per_lane,), T.int32)

            if thread < OEA_CMASK_WORDS:
                cmask[thread] = T.uint32(0)
            T.sync_threads()

            oea_active = T.alloc_var(T.int32, init=meta[0])
            live_rows = T.alloc_var(T.int32, init=meta[1])
            row_valid = T.alloc_var(T.bool, init=(row < rows))
            row_exact = T.alloc_var(T.bool, init=True)
            chosen_idx = T.alloc_var(T.int64, init=-1)
            fallback_idx = T.alloc_var(T.int32, init=-1)
            picked = T.alloc_var(T.int32, init=0)
            fb_count = T.alloc_var(T.int32, init=0)

            if row_valid:
                if routing_mask and route_mask[row] == padding:
                    if lane < num_topk:
                        topk_idx[row, lane] = -1
                        topk_weights[row, lane] = 0.0
                    row_valid = False

            if row_valid:
                row_finite = _load_and_score_row(
                    P,
                    bias,
                    image_bias,
                    image_token_mask,
                    unbiased,
                    bias_local,
                    scores,
                    ids,
                    row,
                    token,
                    lane,
                    shards,
                    num_experts,
                    per_lane,
                    image_mask,
                    image_ids,
                    image_lo,
                    image_count,
                )
                if row_finite == 0:
                    if lane < num_topk:
                        topk_idx[row, lane] = -1
                        topk_weights[row, lane] = 0.0
                    row_valid = False

            if row_valid:
                if oea_active == 0:
                    row_exact = True
                else:
                    flags = row_flags[row]
                    is_dsml = (flags & OEA_FLAG_IN_DSML) != 0
                    is_think = (flags & OEA_FLAG_IN_THINK) != 0
                    row_exact = (dsml_exact and is_dsml) or (
                        think_max_rows > 0 and is_think and (live_rows <= think_max_rows)
                    )

                if row_exact:
                    for k in T.unroll(num_topk):
                        winner = _warp_pick_best(scores, ids, per_lane)
                        if lane == k:
                            chosen_idx = T.cast(winner, T.int64)
                    _write_renormalized(
                        unbiased,
                        topk_idx,
                        topk_weights,
                        row,
                        token,
                        lane,
                        chosen_idx,
                        num_topk,
                        routed_scaling_factor,
                    )
                    if oea_active != 0 and lane < num_topk:
                        e_id = T.cast(chosen_idx, T.int32)
                        T.call_extern(
                            "uint32",
                            "atomicOr",
                            T.address_of(cmask[e_id >> 5]),
                            T.shift_left(T.uint32(1), T.cast(e_id & 31, T.uint32)),
                        )
                else:
                    for k in T.unroll(k0):
                        winner = _warp_pick_best(scores, ids, per_lane)
                        if lane == k:
                            chosen_idx = T.cast(winner, T.int64)
                    if lane < k0:
                        e_id = T.cast(chosen_idx, T.int32)
                        T.call_extern(
                            "uint32",
                            "atomicOr",
                            T.address_of(cmask[e_id >> 5]),
                            T.shift_left(T.uint32(1), T.cast(e_id & 31, T.uint32)),
                        )

            # All 1024 threads reach this barrier deadlock-free.
            T.sync_threads()

            if row_valid and (oea_active != 0) and (not row_exact):
                picked = k0
                fb_count = 0
                for _ in T.serial(kp - k0):
                    if picked < num_topk:
                        winner = _warp_pick_best(scores, ids, per_lane)
                        in_pool = T.cast(
                            (
                                cmask[winner >> 5]
                                >> T.cast(winner & 31, T.uint32)
                            )
                            & T.uint32(1),
                            T.int32,
                        )
                        if in_pool != 0:
                            if lane == picked:
                                chosen_idx = T.cast(winner, T.int64)
                            picked += 1
                        else:
                            if fb_count < num_topk - k0:
                                if lane == k0 + fb_count:
                                    fallback_idx = winner
                                fb_count += 1
                src_lane = T.max(0, T.min(31, k0 + lane - picked))
                fb_val = T.shfl_sync(fallback_idx, src_lane)
                if lane >= picked and lane < num_topk:
                    chosen_idx = T.cast(fb_val, T.int64)
                _write_renormalized(
                    unbiased,
                    topk_idx,
                    topk_weights,
                    row,
                    token,
                    lane,
                    chosen_idx,
                    num_topk,
                    routed_scaling_factor,
                )

    return router_partials_oea_small


# ---------------------------------------------------------------------------
# Tier 2: route_partials_oea_pass1 + route_partials_oea_pass2 (33 <= M <= 256)
# ---------------------------------------------------------------------------


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def route_partials_oea_pass1(
    num_topk: int,
    num_experts: int,
    shards: int,
    image_mask: bool,
    routing_mask: bool,
    k0: int = 2,
    dsml_exact: bool = True,
    think_max_rows: int = 16,
    warps: int = 4,
    image_ids: Optional[str] = None,
    image_lo: int = 0,
    image_count: int = 0,
    padding: bool = False,
):
    """Multi-CTA OEA Pass 1 for ``33 <= M <= 256`` (``warps=4, threads=128``).

    Writes exact routing for solo (``meta[0]==0``), masked, non-finite, and
    exact-bypass rows, and ORs anchor/exact expert bits into ``cmask_all[layer_idx]``.
    Uses ``pdl.wait()`` at entry and triggers dependents ONLY after ``T.sync_threads()``
    at the very end so Pass 2 never observes incomplete ``atomicOr`` updates.
    """
    assert num_experts == OEA_NUM_EXPERTS and num_topk == OEA_TOP_K
    assert 1 <= k0 <= num_topk
    per_lane = tilelang.cdiv(tilelang.cdiv(num_experts, _WARP), _VECTOR) * _VECTOR
    rows, image_len, mask_len, flags_len, num_layers = T.dynamic(
        "rows, image_len, mask_len, flags_len, num_layers"
    )
    image_dtype = image_ids if image_ids is not None else T.bool

    @T.prim_func
    def router_partials_oea_p1(
        P: T.Tensor((shards, rows, num_experts), T.float32),
        bias: T.Tensor((num_experts,), T.float32),
        image_bias: T.Tensor((num_experts,), T.float32),
        image_token_mask: T.Tensor((image_len,), image_dtype),
        route_mask: T.Tensor((mask_len,), T.bool),
        row_flags: T.Tensor((flags_len,), T.int32),
        meta: T.Tensor((2,), T.int32),
        cmask_all: T.Tensor((num_layers, OEA_CMASK_WORDS), T.uint32),
        topk_idx: T.Tensor((rows, num_topk), T.int64),
        topk_weights: T.Tensor((rows, num_topk), T.float32),
        routed_scaling_factor: T.float32,
        layer_idx: T.int32,
    ):
        with T.Kernel(T.ceildiv(rows, warps), threads=warps * _WARP) as pid:
            # Wait for gate partials; DO NOT trigger Pass 2 before atomicOr completes!
            pdl.wait()
            thread = T.get_thread_binding()
            token = thread // _WARP
            row = token + pid * warps
            lane = thread % _WARP

            unbiased = T.alloc_shared((warps, num_experts), T.float32)
            bias_local = T.alloc_local((per_lane,), T.float32)
            scores = T.alloc_local((per_lane,), T.float32)
            ids = T.alloc_local((per_lane,), T.int32)

            oea_active = T.alloc_var(T.int32, init=meta[0])
            live_rows = T.alloc_var(T.int32, init=meta[1])
            row_valid = T.alloc_var(T.bool, init=(row < rows))
            chosen_idx = T.alloc_var(T.int64, init=-1)

            if row_valid:
                if routing_mask and route_mask[row] == padding:
                    if lane < num_topk:
                        topk_idx[row, lane] = -1
                        topk_weights[row, lane] = 0.0
                    row_valid = False

            if row_valid:
                row_finite = _load_and_score_row(
                    P,
                    bias,
                    image_bias,
                    image_token_mask,
                    unbiased,
                    bias_local,
                    scores,
                    ids,
                    row,
                    token,
                    lane,
                    shards,
                    num_experts,
                    per_lane,
                    image_mask,
                    image_ids,
                    image_lo,
                    image_count,
                )
                if row_finite == 0:
                    if lane < num_topk:
                        topk_idx[row, lane] = -1
                        topk_weights[row, lane] = 0.0
                    row_valid = False

            if row_valid:
                row_exact = T.alloc_var(T.bool, init=True)
                if oea_active == 0:
                    row_exact = True
                else:
                    flags = row_flags[row]
                    is_dsml = (flags & OEA_FLAG_IN_DSML) != 0
                    is_think = (flags & OEA_FLAG_IN_THINK) != 0
                    row_exact = (dsml_exact and is_dsml) or (
                        think_max_rows > 0 and is_think and (live_rows <= think_max_rows)
                    )

                if row_exact:
                    for k in T.unroll(num_topk):
                        winner = _warp_pick_best(scores, ids, per_lane)
                        if lane == k:
                            chosen_idx = T.cast(winner, T.int64)
                    _write_renormalized(
                        unbiased,
                        topk_idx,
                        topk_weights,
                        row,
                        token,
                        lane,
                        chosen_idx,
                        num_topk,
                        routed_scaling_factor,
                    )
                    if oea_active != 0 and lane < num_topk:
                        e_id = T.cast(chosen_idx, T.int32)
                        T.atomic_or(
                            cmask_all[layer_idx, e_id >> 5],
                            T.shift_left(T.uint32(1), T.cast(e_id & 31, T.uint32)),
                        )
                else:
                    for k in T.unroll(k0):
                        winner = _warp_pick_best(scores, ids, per_lane)
                        if lane == k:
                            chosen_idx = T.cast(winner, T.int64)
                    if lane < k0:
                        e_id = T.cast(chosen_idx, T.int32)
                        T.atomic_or(
                            cmask_all[layer_idx, e_id >> 5],
                            T.shift_left(T.uint32(1), T.cast(e_id & 31, T.uint32)),
                        )

            # All warps finish atomicOr + stores before signaling dependents.
            T.sync_threads()
            pdl.trigger()

    return router_partials_oea_p1


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def route_partials_oea_pass2(
    num_topk: int,
    num_experts: int,
    shards: int,
    image_mask: bool,
    routing_mask: bool,
    k0: int = 2,
    kp: int = 24,
    dsml_exact: bool = True,
    think_max_rows: int = 16,
    warps: int = 4,
    image_ids: Optional[str] = None,
    image_lo: int = 0,
    image_count: int = 0,
    padding: bool = False,
):
    """Multi-CTA OEA Pass 2 for ``33 <= M <= 256`` (``warps=4, threads=128``).

    Reads the completed ``cmask_all[layer_idx]`` after ``pdl.chain()`` and routes
    each pooled (non-exact) row with top-``k0`` anchors + top-``kp`` consensus hits
    + exact fallback + unbiased renormalization. Immediate no-op when ``meta[0]==0``.
    """
    assert num_experts == OEA_NUM_EXPERTS and num_topk == OEA_TOP_K
    assert 1 <= k0 <= num_topk <= kp <= num_experts
    per_lane = tilelang.cdiv(tilelang.cdiv(num_experts, _WARP), _VECTOR) * _VECTOR
    rows, image_len, mask_len, flags_len, num_layers = T.dynamic(
        "rows, image_len, mask_len, flags_len, num_layers"
    )
    image_dtype = image_ids if image_ids is not None else T.bool

    @T.prim_func
    def router_partials_oea_p2(
        P: T.Tensor((shards, rows, num_experts), T.float32),
        bias: T.Tensor((num_experts,), T.float32),
        image_bias: T.Tensor((num_experts,), T.float32),
        image_token_mask: T.Tensor((image_len,), image_dtype),
        route_mask: T.Tensor((mask_len,), T.bool),
        row_flags: T.Tensor((flags_len,), T.int32),
        meta: T.Tensor((2,), T.int32),
        cmask_all: T.Tensor((num_layers, OEA_CMASK_WORDS), T.uint32),
        topk_idx: T.Tensor((rows, num_topk), T.int64),
        topk_weights: T.Tensor((rows, num_topk), T.float32),
        routed_scaling_factor: T.float32,
        layer_idx: T.int32,
    ):
        with T.Kernel(T.ceildiv(rows, warps), threads=warps * _WARP) as pid:
            pdl.chain()
            if meta[0] == 0:
                T.thread_return()
            thread = T.get_thread_binding()
            token = thread // _WARP
            row = token + pid * warps
            lane = thread % _WARP
            if row >= rows:
                T.thread_return()
            if routing_mask and route_mask[row] == padding:
                T.thread_return()

            live_rows = meta[1]
            flags = row_flags[row]
            is_dsml = (flags & OEA_FLAG_IN_DSML) != 0
            is_think = (flags & OEA_FLAG_IN_THINK) != 0
            if (dsml_exact and is_dsml) or (
                think_max_rows > 0 and is_think and (live_rows <= think_max_rows)
            ):
                # Already routed exactly by Pass 1.
                T.thread_return()

            unbiased = T.alloc_shared((warps, num_experts), T.float32)
            bias_local = T.alloc_local((per_lane,), T.float32)
            scores = T.alloc_local((per_lane,), T.float32)
            ids = T.alloc_local((per_lane,), T.int32)
            chosen_idx = T.alloc_var(T.int64, init=-1)
            fallback_idx = T.alloc_var(T.int32, init=-1)
            picked = T.alloc_var(T.int32, init=k0)
            fb_count = T.alloc_var(T.int32, init=0)

            row_finite = _load_and_score_row(
                P,
                bias,
                image_bias,
                image_token_mask,
                unbiased,
                bias_local,
                scores,
                ids,
                row,
                token,
                lane,
                shards,
                num_experts,
                per_lane,
                image_mask,
                image_ids,
                image_lo,
                image_count,
            )
            if row_finite == 0:
                T.thread_return()

            # Phase A: top-k0 anchor experts
            for k in T.unroll(k0):
                winner = _warp_pick_best(scores, ids, per_lane)
                if lane == k:
                    chosen_idx = T.cast(winner, T.int64)

            # Phase B: top-(kp - k0) consensus hits + exact fallback
            for _ in T.serial(kp - k0):
                if picked < num_topk:
                    winner = _warp_pick_best(scores, ids, per_lane)
                    in_pool = T.cast(
                        (
                            cmask_all[layer_idx, winner >> 5]
                            >> T.cast(winner & 31, T.uint32)
                        )
                        & T.uint32(1),
                        T.int32,
                    )
                    if in_pool != 0:
                        if lane == picked:
                            chosen_idx = T.cast(winner, T.int64)
                        picked += 1
                    else:
                        if fb_count < num_topk - k0:
                            if lane == k0 + fb_count:
                                fallback_idx = winner
                            fb_count += 1
            src_lane = T.max(0, T.min(31, k0 + lane - picked))
            fb_val = T.shfl_sync(fallback_idx, src_lane)
            if lane >= picked and lane < num_topk:
                chosen_idx = T.cast(fb_val, T.int64)

            _write_renormalized(
                unbiased,
                topk_idx,
                topk_weights,
                row,
                token,
                lane,
                chosen_idx,
                num_topk,
                routed_scaling_factor,
            )

    return router_partials_oea_p2


__all__ = [
    "OEAConfig",
    "OEAState",
    "OEA_CMASK_WORDS",
    "OEA_FLAG_IN_DSML",
    "OEA_FLAG_IN_THINK",
    "OEA_LARGE_MAX_ROWS",
    "OEA_NUM_EXPERTS",
    "OEA_SMALL_MAX_ROWS",
    "OEA_TOP_K",
    "TOKEN_ASSISTANT",
    "TOKEN_DSML_ATOM",
    "TOKEN_DSML_CALLS",
    "TOKEN_DSML_CLOSE",
    "TOKEN_DSML_FUNCTION",
    "TOKEN_DSML_FUNCTION_NS",
    "TOKEN_DSML_OPEN",
    "TOKEN_DSML_TOOL",
    "TOKEN_EOS",
    "TOKEN_LT",
    "TOKEN_LT_SLASH",
    "TOKEN_THINK_END",
    "TOKEN_THINK_START",
    "TOKEN_TOOL_CALLS_BEGIN",
    "TOKEN_TOOL_CALLS_END",
    "TOKEN_USER",
    "oea_config",
    "prepare_oea_state_kernel",
    "route_partials_oea_pass1",
    "route_partials_oea_pass2",
    "route_partials_oea_small",
]
