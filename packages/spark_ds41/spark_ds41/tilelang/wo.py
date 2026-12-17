# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang output projection of the DeepSeek-V4.1 attention, as DeepSeek's
reference computes it::

    o[..., -64:] = inverse_rope(o[..., -64:])          (BF16, in place)
    o = act_quant(o, 32, "ue8m0", inplace=True)        (MXFP8 values, back in BF16)
    a = wo_a(o.view(T, groups, -1))                    (grouped, block-32 FP8, BF16 out)
    out = wo_b(a.flatten(1))                           (block-32 FP8, BF16 out)

The first two lines run in the sparse MLA kernels' output store (``sparse_mla.
wo_input``, since the reference's 2026-10-12 revision for both V4.1 Flash
checkpoints), once per row: ``o`` arrives as WO-A's input. Quantizing there instead
of in WO-A's tile loads keeps the GEMM from redoing it for every column tile (the
release on 1017 measured 3% of prefill, 2026-10-17). WO-A is the BF16 einsum on the
weights ``convert.py`` dequantizes: one launch of the grouped W8A16 GEMM expands each
FP8 weight tile exactly to BF16 and accumulates in FP32.
WO-B is the ordinary block-32 projection with MXFP8 activations (DeepSeek's E4M3 and
one UE8M0 scale per 32), as the reference's ``linear`` quantizes them. WO-A's last
kernel (the GEMM's epilogue, or the split-K reduce at decode) rounds ``a`` to BF16 and
applies that cast itself, so ``a`` never reaches memory in BF16: the bytes are those
of ``per_token_cast`` on the BF16 ``a``. The checkpoint tensors are read in place.

Under sequence-parallel prefill on encoder layers, each rank runs WO-A once on all
``T`` rows into its native MXFP8 ``(xq, sf)`` buffers, exchanges those narrower
``o_lora`` rows across ranks while projecting its own WO-B shard on the ``L`` local
rows, and then projects each peer rank's WO-B shard on the ``L`` local rows into
``parts`` (``[world, L, hidden]`` BF16), keeping every rank shard's BF16 rounding and
the rank-order FP32 sum identical to the full-row path.
"""

import contextlib
from contextvars import ContextVar

import torch
from torch import nn

_DEFERRED_WOB_SLOT: ContextVar[list | None] = ContextVar(
    "spark_ds41_deferred_wob_slot", default=None
)


@contextlib.contextmanager
def defer_sp_full_wob_half():
    """Allow ``project_sp_full_heads`` to defer Half B of WO-B for AB_FFN overlap."""
    slot: list = []
    token = _DEFERRED_WOB_SLOT.set(slot)
    try:
        yield slot
    finally:
        _DEFERRED_WOB_SLOT.reset(token)

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
)
from vllm.v1.worker.workspace import current_preallocated_workspace

from spark_ds41.model import l2_prefetch
from . import prepare
from .gemm import (
    SPLIT_FP8,
    TILE_CONTIGUOUS_FP8,
    TILE_WEIGHT_K,
    fp8_prefill_config,
    fp8w_bf16_gemm_cast,
    fp8w_bf16_gemm_partials,
    mxfp8_gemm,
    pack_weight_tiles,
    scale_words,
    splitk_reduce_cast,
    unpack_weight_tiles,
)
from .linear import (
    _activation_specs,
    _block32_gemm,
    _block32_scale_words,
    _calls,
    _declare_block32,
    _launch,
    _scratch,
)

# WO-A's W8A16 GEMM sums K in _WO_A_SHARDS shards at every row count, each from zero,
# added in shard order, so a row's bits do not depend on the path. A bucket either
# splits the shards over CTAs (FP32 partials, then splitk_reduce: the SMs a narrow grid
# leaves idle at decode) or adds them inside the kernel (no partials to write and read
# back). Path and tile per bucket keep bit-identity across all rows:
# - 1..16 rows stay split with block_K=256 (fewer K-loop barriers while overlapping
#   1-CTA 200 ns L2 prefetch);
# - 17..128 rows retain the baseline 64-col, two-stage split tiles (avoiding
#   in-kernel shard accumulation overhead at M=36..96 on live tp4-ring);
# - >128 keeps 96x64x64 in-kernel prefill.
_WO_A_SHARDS = 4
_WO_A_TILES = {
    16: dict(split=True, block_M=16, block_K=256),
    32: dict(split=True, block_M=32),
    64: dict(split=True, block_M=64),
    96: dict(split=True, block_M=96),
    128: dict(split=True, block_M=128),
    None: dict(split=False, block_M=96),
}
_WO_A_COMMON = dict(block_N=64, num_stages=2)


def _wo_a_tile(bucket: int | None, groups: int, k: int) -> dict:
    """Resolve the bit-exact WO-A tile for ``(bucket, groups, k)``.

    Every path sums ``k`` in ``_WO_A_SHARDS`` shards in shard order, so all
    buckets and group counts remain bit-identical across ``block_K`` and
    split vs. in-kernel shard accumulation:
    - ``groups == 1`` (TP8 / narrow ranks): 16 N-tiles need split-K occupancy;
      only bucket 32 widens ``block_K`` to 128 (bucket 16 keeps 256).
    - ``groups == 2`` (TP4): bucket 16 keeps split-K ``block_K=256``; buckets
      32 (``block_K=256, num_stages=2``), 64 (``block_K=128, num_stages=3``),
      and 96 (``block_K=128, num_stages=2``) run in-kernel shard accumulation;
      bucket 128 keeps split-K ``block_K=128``.
    - ``groups >= 3`` (TP3/TP2/TP1): ``>= 48`` N-tiles saturate all SMs at
      buckets 96/128 without split-K partials, so buckets 96/128 run in-kernel
      shard accumulation with ``block_K=128``; bucket 32 uses split-K
      ``block_K=256`` and bucket 64 uses split-K ``block_K=128``.
    - Prefill (``bucket is None``, ``rows > 128``) keeps 96x64x64 for 2 CTAs/SM.
    """
    tile = dict(_WO_A_TILES[bucket])
    if bucket == 32:
        if groups >= 2 and k % (256 * _WO_A_SHARDS) == 0:
            tile["block_K"] = 256
            if groups == 2:
                tile["split"] = False
        elif k % (128 * _WO_A_SHARDS) == 0:
            tile["block_K"] = 128
    elif bucket in (64, 96, 128) and groups >= 2:
        if k % (128 * _WO_A_SHARDS) == 0:
            tile["block_K"] = 128
        if groups == 2 and bucket in (64, 96):
            tile["split"] = False
            if bucket == 64 and tile.get("block_K") == 128:
                tile["num_stages"] = 3
        elif bucket in (96, 128) and groups >= 3:
            tile["split"] = False
    return tile


class _Weight:
    """A block-32 FP8 weight and its scales; weak-referenceable for the custom op."""

    def __init__(self, layer: nn.Module, groups: int):
        self.weight = layer.weight.detach()
        self.weight_scale_inv = layer.weight_scale_inv.detach()
        self.groups = groups
        _block32_scale_words(self)

    def declare_kernels(self) -> None:
        """Declare the GEMMs; the caller hands them MXFP8 activations, so there is
        no per-token cast to prepare."""
        _declare_block32(self, self.groups, cast=False)
        # Verification steps stay on decode tiles to 128 rows: one 96-row tile to 96
        # and one 128-row tile for 97..128 rows (WIDE_DECODE).
        self.tilelang_decode_rows = 128


class _PeerWeight:
    """A peer TP rank's WO-B shard and its prepared prefill GEMM."""

    __slots__ = (
        "weight",
        "tilelang_weight",
        "tilelang_weight_sf",
        "tilelang_prefill",
    )

    def __init__(
        self,
        weight: torch.Tensor,
        tilelang_weight_sf: torch.Tensor,
        tilelang_prefill,
        *,
        tilelang_weight: torch.Tensor | None = None,
    ) -> None:
        self.weight = weight
        if tilelang_weight is not None:
            self.tilelang_weight = tilelang_weight
        elif tuple(weight.shape) in TILE_CONTIGUOUS_FP8:
            self.tilelang_weight = weight.view(
                weight.shape[0] * (weight.shape[1] // TILE_WEIGHT_K),
                TILE_WEIGHT_K,
            )
        else:
            self.tilelang_weight = weight
        self.tilelang_weight_sf = tilelang_weight_sf
        self.tilelang_prefill = tilelang_prefill


class _GroupedBF16:
    """WO-A for the W8A16 GEMM: the FP8 weight, its UE8M0 exponents (also what the L2
    prefetch reads beside it, as ``tilelang_weight_sf``) and one kernel per row tile."""

    def __init__(self, layer: nn.Module, groups: int):
        self.weight = layer.weight.detach()
        self.tilelang_weight_sf = layer.weight_scale_inv.detach().view(torch.uint8)
        self.columns = self.weight.shape[0]
        self.groups = groups
        k = self.weight.shape[1]
        self._tiles = {
            bucket: _wo_a_tile(bucket, groups, k) for bucket in _WO_A_TILES
        }

    def _kernels(self) -> dict:
        """Every kernel of WO-A, as calls: one per row bucket, and the split path's
        reduce."""
        n, k = self.weight.shape
        groups = self.groups
        kernels = {}
        for bucket, tile in self._tiles.items():
            cfg = {**_WO_A_COMMON, **{m: v for m, v in tile.items() if m != "split"}}
            kernels[bucket] = (
                prepare.call(
                    fp8w_bf16_gemm_partials,
                    n // groups,
                    k,
                    groups,
                    _WO_A_SHARDS,
                    **cfg,
                )
                if tile["split"]
                else prepare.call(
                    fp8w_bf16_gemm_cast,
                    n // groups,
                    k,
                    groups,
                    shards=_WO_A_SHARDS,
                    **cfg,
                )
            )
        return {
            "kernels": kernels,
            "reduce": prepare.call(splitk_reduce_cast, n, _WO_A_SHARDS),
        }

    def declare_kernels(self) -> None:
        """Declare WO-A's kernels, bound as ``kernels`` and ``reduce``."""
        if self.groups == 0 or self.columns == 0:
            from . import columns

            prepare.declare(lambda: [prepare.call(columns.zero_packs_kernel)])
            return
        kernels = self._kernels()

        def bind() -> None:
            for name, kernel in _launch(kernels).items():
                setattr(self, name, kernel)

        prepare.declare(lambda: _calls(kernels), bind=bind)

    @staticmethod
    def bucket(rows: int):
        return next((b for b in _WO_A_TILES if b is not None and rows <= b), None)

    def partial_specs(self, rows: int):
        """The split path's FP32 partials (nothing for the in-kernel path)."""
        if self.columns == 0 or not self._tiles[self.bucket(rows)]["split"]:
            return ()
        return (((_WO_A_SHARDS, rows, self.columns), torch.float32),)

    def __call__(self, x, xq, sf, partials=None) -> None:
        """WO-A of ``x``, cast as the reference's ``act_quant`` into ``xq`` (E4M3) and
        ``sf`` (UE8M0 bytes); ``partials`` from ``partial_specs`` on the split path."""
        bucket = self.bucket(x.shape[0])
        if not self._tiles[bucket]["split"]:
            self.kernels[bucket](x, self.weight, self.tilelang_weight_sf, xq, sf)
            return
        self.kernels[bucket](x, self.weight, self.tilelang_weight_sf, partials)
        self.reduce(partials, xq, sf)


class TileLangWOProjection:
    """WO-A and WO-B of one attention layer (built after loading; its layer declares
    the kernels with ``declare_kernels``)."""

    def __init__(
        self,
        wo_a: nn.Module,
        wo_b: nn.Module,
        *,
        groups: int,
        rank_width: int | None = None,
    ):
        self.a = _GroupedBF16(wo_a, groups)
        self.b = _Weight(wo_b, 1)
        if SPLIT_FP8.get(tuple(self.b.weight.shape)):
            raise ValueError("WO-B takes WO-A's MXFP8 output: no split-K path")
        self.hidden = wo_b.weight.shape[0]
        self.rank_width = (
            int(rank_width)
            if rank_width is not None
            else (
                self.a.columns // groups
                if groups
                else int(getattr(wo_a, "o_lora_rank", 1024))
            )
        )
        self.sp_rank_groups: tuple[int, ...] = ()
        self.sp_shards: tuple[_Weight | _PeerWeight, ...] | None = None
        self.sp_full_heads: bool = False
        self.sp_full_groups: int = 0
        self.sp_full_a_weight: torch.Tensor | None = None
        self.sp_full_a_sf: torch.Tensor | None = None
        self.sp_full_a_kernel = None
        self.sp_full_b_weight: torch.Tensor | None = None
        self.sp_full_b_sf: torch.Tensor | None = None
        self.sp_full_b_kernel = None

    def enable_sp(
        self, rank_groups: tuple[int, ...], *, full_heads: bool = False
    ) -> None:
        """Record every TP rank's trimmed WO group count for SP local projection."""
        self.sp_rank_groups = tuple(int(g) for g in rank_groups)
        world = len(self.sp_rank_groups)
        full_groups = sum(self.sp_rank_groups)
        full_cols = full_groups * self.rank_width
        group_width = int(self.a.weight.shape[1])
        self.sp_full_heads = bool(
            full_heads
            and world >= 2
            and len(set(self.sp_rank_groups)) == 1
            and self.sp_rank_groups[0] > 0
            and full_cols % (128 * world) == 0
            and group_width % (64 * _WO_A_SHARDS) == 0
        )
        self.sp_full_groups = full_groups if self.sp_full_heads else 0

    def _sp_full_head_calls(
        self,
    ) -> tuple[prepare.TileLangCall, prepare.TileLangCall] | None:
        if not self.sp_full_heads:
            return None
        world = len(self.sp_rank_groups)
        full_groups = self.sp_full_groups
        full_cols = full_groups * self.rank_width
        group_width = int(self.a.weight.shape[1])
        swizzle = fp8_prefill_config(self.hidden, full_cols, 1)["swizzle_panel"]
        wo_a_swizzle = fp8_prefill_config(
            self.rank_width, group_width, full_groups
        )["swizzle_panel"]
        wo_a_call = prepare.call(
            fp8w_bf16_gemm_cast,
            self.rank_width,
            group_width,
            full_groups,
            shards=_WO_A_SHARDS,
            block_M=128,
            swizzle_panel=0,
            group_outer=True,
            **_WO_A_COMMON,
        )
        wo_b_call = prepare.call(
            mxfp8_gemm,
            self.hidden,
            full_cols,
            block_M=128,
            block_N=128,
            block_K=128,
            num_stages=2,
            threads=256,
            swizzle_panel=swizzle,
            groups=1,
            shards=world,
            round_shards=True,
        )
        return wo_a_call, wo_b_call

    def _sp_prefill_calls(self) -> dict[int, prepare.TileLangCall]:
        if not self.sp_rank_groups:
            return {}
        rank_width = self.rank_width
        calls: dict[int, prepare.TileLangCall] = {}
        for groups in dict.fromkeys(self.sp_rank_groups):
            if groups <= 0:
                continue
            cols = groups * rank_width
            tile_kw = (
                {"tile_contiguous": True}
                if (self.hidden, cols) in TILE_CONTIGUOUS_FP8
                else {}
            )
            calls[cols] = prepare.call(
                mxfp8_gemm,
                self.hidden,
                cols,
                **fp8_prefill_config(self.hidden, cols, 1),
                groups=1,
                **tile_kw,
            )
        return calls

    def declare_kernels(self) -> None:
        """Declare WO-A's and WO-B's kernels, plus SP peer WO-B shards when enabled."""
        self.a.declare_kernels()
        self.b.declare_kernels()
        if not self.sp_rank_groups:
            return
        from . import collectives, columns

        sp_calls = self._sp_prefill_calls()
        full_calls = self._sp_full_head_calls()
        world = len(self.sp_rank_groups)
        extra_calls = [
            *sp_calls.values(),
            *(full_calls if full_calls is not None else ()),
            prepare.call(columns.zero_packs_kernel),
            prepare.call(collectives.rank_order_sum_kernel, world),
        ]

        def bind() -> None:
            # Decode and non-SP steps retain their original TP shard and kernels.
            # SP encoder layers gather peer WO-B shards once before memory profiling
            # and reuse this rank's own shard in place.
            rank = get_tensor_model_parallel_rank()
            rank_width = self.rank_width
            max_cols = max(self.sp_rank_groups) * rank_width
            max_sf_words = scale_words(max_cols)
            device = self.b.weight.device
            w = self.b.weight
            if getattr(self.b, "tilelang_weight_packed", False):
                w = unpack_weight_tiles(
                    self.b.tilelang_weight, self.hidden, w.shape[1]
                )
            if w.shape[1] < max_cols:
                padded_w = torch.zeros(
                    (self.hidden, max_cols), dtype=w.dtype, device=device
                )
                padded_w[:, : w.shape[1]].copy_(w)
            else:
                padded_w = w
            sf = self.b.tilelang_weight_sf
            if sf.shape[1] < max_sf_words:
                padded_sf = torch.zeros(
                    (self.hidden // 32, max_sf_words), dtype=sf.dtype, device=device
                )
                padded_sf[:, : sf.shape[1]].copy_(sf)
            else:
                padded_sf = sf
            if world > 1 and torch.distributed.is_initialized():
                from vllm.distributed import get_tp_group, model_parallel_is_initialized

                # Ranks arrive out of _prepare_kernels at different compilation
                # speeds; align on the host CPU group before the 10s RoCE gather.
                if model_parallel_is_initialized():
                    torch.distributed.barrier(group=get_tp_group().cpu_group)
            gathered_w = tensor_model_parallel_all_gather(padded_w, dim=0).view(
                world, self.hidden, max_cols
            )
            gathered_sf = tensor_model_parallel_all_gather(padded_sf, dim=0).view(
                world, self.hidden // 32, max_sf_words
            )
            prefill_by_cols = {
                cols: prepare.launch(call) for cols, call in sp_calls.items()
            }
            shards: list[_Weight | _PeerWeight] = []
            for peer, peer_groups in enumerate(self.sp_rank_groups):
                if peer == rank:
                    shards.append(self.b)
                    continue
                cols = peer_groups * rank_width
                sf_words = scale_words(cols)
                peer_w = gathered_w[peer, :, :cols].contiguous()
                peer_sf = gathered_sf[peer, :, :sf_words].contiguous()
                if (self.hidden, cols) in TILE_CONTIGUOUS_FP8:
                    packed_peer = pack_weight_tiles(peer_w)
                    shards.append(
                        _PeerWeight(
                            packed_peer.view(self.hidden, cols),
                            peer_sf,
                            prefill_by_cols.get(cols),
                            tilelang_weight=packed_peer,
                        )
                    )
                else:
                    shards.append(
                        _PeerWeight(
                            peer_w,
                            peer_sf,
                            prefill_by_cols.get(cols),
                        )
                    )
            self.sp_shards = tuple(shards)
            if full_calls is not None:
                cols = self.sp_rank_groups[0] * rank_width
                sf_words = scale_words(cols)
                self.sp_full_b_weight = (
                    gathered_w[:, :, :cols]
                    .permute(1, 0, 2)
                    .reshape(self.hidden, world * cols)
                    .contiguous()
                )
                self.sp_full_b_sf = (
                    gathered_sf[:, :, :sf_words]
                    .permute(1, 0, 2)
                    .reshape(self.hidden // 32, world * sf_words)
                    .contiguous()
                )
                self.sp_full_a_weight = tensor_model_parallel_all_gather(
                    self.a.weight.contiguous(), dim=0
                ).contiguous()
                self.sp_full_a_sf = tensor_model_parallel_all_gather(
                    self.a.tilelang_weight_sf.contiguous(), dim=0
                ).contiguous()
                self.sp_full_a_kernel = prepare.launch(full_calls[0])
                self.sp_full_b_kernel = prepare.launch(full_calls[1])

        prepare.declare(lambda: extra_calls, bind=bind)

    def l2_segments(self) -> list:
        """The bytes both GEMMs read at decode, WO-A first: each weight and its scale words."""
        return l2_prefetch.linear_segments(
            "wo_a", self.a
        ) + l2_prefetch.linear_segments("wo_b", self.b)

    def can_project_sp(self, sp_rows) -> bool:
        """Whether SP local WO-B shards are bound for ``sp_rows``."""
        return (
            self.sp_shards is not None
            and len(self.sp_shards) == sp_rows.world_size
            and 0 <= sp_rows.rank < sp_rows.world_size
        )

    def can_project_sp_full_heads(self, sp_rows) -> bool:
        """Whether full-head local SP WO-A/WO-B weights and kernels are bound."""
        return (
            self.sp_full_heads
            and self.sp_full_a_weight is not None
            and self.sp_full_a_sf is not None
            and self.sp_full_a_kernel is not None
            and self.sp_full_b_weight is not None
            and self.sp_full_b_sf is not None
            and self.sp_full_b_kernel is not None
            and len(self.sp_rank_groups) == sp_rows.world_size
            and 0 <= sp_rows.rank < sp_rows.world_size
        )

    def project_sp_full_heads(
        self, o_local: torch.Tensor, sp_rows, *, then=None
    ) -> torch.Tensor:
        """Project local full-head attention output ``o_local`` (``[real, full_heads,
        head_dim]`` BF16) through full WO-A and single-pass rank-order-rounded WO-B
        without any collective exchange, returning ``[local, hidden]`` BF16."""
        from . import columns

        if not self.can_project_sp_full_heads(sp_rows):
            raise RuntimeError(
                "SP full-head WO weights must be bound before project_sp_full_heads"
            )
        local = sp_rows.local_rows
        real = sp_rows.real_rows
        is_mxfp8 = isinstance(o_local, tuple)
        o_rows = o_local[0].shape[0] if is_mxfp8 else o_local.shape[0]
        device = o_local[0].device if is_mxfp8 else o_local.device
        if o_rows != real:
            raise ValueError(
                f"V4.1 SP full-head WO expects {real} local rows, got {o_rows}"
            )
        out = torch.empty(
            (local, self.hidden), dtype=torch.bfloat16, device=device
        )
        if real:
            full_cols = self.sp_full_groups * self.rank_width
            xq = torch.empty(
                (real, full_cols),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            sf = torch.empty(
                (real, 4 * scale_words(full_cols)),
                dtype=torch.uint8,
                device=device,
            )
            if is_mxfp8:
                from . import prefill_sm121

                o_q, o_s = o_local
                prefill_sm121.woa_mxfp8_rowmajor(
                    o_q,
                    o_s,
                    self.sp_full_a_weight,
                    self.sp_full_a_sf,
                    xq,
                    sf,
                    groups=self.sp_full_groups,
                )
            else:
                self.sp_full_a_kernel(
                    o_local.view(real, -1),
                    self.sp_full_a_weight,
                    self.sp_full_a_sf,
                    xq,
                    sf,
                )
            defer_slot = _DEFERRED_WOB_SLOT.get()
            if (
                defer_slot is not None
                and real == local
                and local >= 512
                and (local % 16) == 0
            ):
                qh = local // 2
                self.sp_full_b_kernel(
                    xq[:qh],
                    self.sp_full_b_weight,
                    sf[:qh].view(torch.uint32),
                    self.sp_full_b_sf,
                    out[:qh],
                )
                held = [xq, sf, out, then]

                def _run_wob_half_b() -> None:
                    xq_h, sf_h, out_h, then_cb = held
                    if xq_h is None:
                        return
                    self.sp_full_b_kernel(
                        xq_h[qh:real],
                        self.sp_full_b_weight,
                        sf_h[qh:real].view(torch.uint32),
                        self.sp_full_b_sf,
                        out_h[qh:real],
                    )
                    held[:] = [None, None, None, None]
                    if then_cb is not None:
                        then_cb()

                defer_slot.append(_run_wob_half_b)
                return out
            self.sp_full_b_kernel(
                xq,
                self.sp_full_b_weight,
                sf.view(torch.uint32),
                self.sp_full_b_sf,
                out[:real],
            )
        if real < local:
            columns.zero_(out[real:local])
        if then is not None:
            then()
        return out

    def _project_sp_shard(
        self,
        shard_rank: int,
        xq: torch.Tensor,
        sf: torch.Tensor,
        out: torch.Tensor,
        real: int,
        local: int,
    ) -> None:
        from . import columns

        assert self.sp_shards is not None
        shard = self.sp_shards[shard_rank]
        if shard.weight.shape[1] == 0:
            if local:
                columns.zero_(out[:local])
            return
        if real:
            weight = getattr(shard, "tilelang_weight", shard.weight)
            # Always use the prefill GEMM, even for a short local slice: it keeps
            # the global prefill's K reduction and reads only the real rows.
            shard.tilelang_prefill(
                xq[:real],
                weight,
                sf[:real].view(torch.uint32),
                shard.tilelang_weight_sf,
                out[:real],
            )
        if real < local:
            columns.zero_(out[real:local])

    def project_sp(self, o: torch.Tensor, sp_rows, *, then=None) -> torch.Tensor:
        """Project ``o`` on all ``T`` rows through WO-A, exchange the native MXFP8
        ``o_lora`` rows across ranks while projecting this rank's own WO-B shard on
        local rows, and project the peer WO-B shards on local rows into rank-order
        ``parts`` (``[world, L, hidden]`` BF16, or their rank-order sum when
        ``sp_rows.unreduced`` is False)."""
        from spark_ds41.model import sp_prefill
        from . import collectives, columns

        rows = o.shape[0]
        if rows != sp_rows.num_tokens:
            raise ValueError(f"V4.1 SP WO expects {sp_rows.num_tokens} rows")
        if not self.can_project_sp(sp_rows):
            raise RuntimeError("SP WO shards must be bound before project_sp")
        assert self.sp_shards is not None
        world, rank = sp_rows.world_size, sp_rows.rank
        local, padded = sp_rows.local_rows, sp_rows.padded_rows
        real = sp_rows.real_rows
        device = o.device
        cols_r = self.a.columns
        sf_bytes_r = 4 * scale_words(cols_r)
        xq_send = torch.empty(
            (world, local, cols_r), dtype=torch.float8_e4m3fn, device=device
        )
        sf_send = torch.empty(
            (world, local, sf_bytes_r), dtype=torch.uint8, device=device
        )
        xq_flat = xq_send.view(padded, cols_r)
        sf_flat = sf_send.view(padded, sf_bytes_r)
        if cols_r:
            if rows:
                partial_specs = self.a.partial_specs(rows)
                partials = (
                    _scratch(partial_specs, current_preallocated_workspace())[0]
                    if partial_specs
                    else None
                )
                self.a(o.view(rows, -1), xq_flat[:rows], sf_flat[:rows], partials)
            if rows < padded:
                columns.zero_(xq_flat[rows:])
                columns.zero_(sf_flat[rows:])

        if len(set(self.sp_rank_groups)) == 1:
            xq_recv: torch.Tensor | list[torch.Tensor] = torch.empty_like(xq_send)
            sf_recv: torch.Tensor | list[torch.Tensor] = torch.empty_like(sf_send)
        else:
            xq_recv = [
                xq_send[rank]
                if peer == rank
                else torch.empty(
                    (local, self.sp_shards[peer].weight.shape[1]),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                for peer in range(world)
            ]
            sf_recv = [
                sf_send[rank]
                if peer == rank
                else torch.empty(
                    (local, 4 * scale_words(self.sp_shards[peer].weight.shape[1])),
                    dtype=torch.uint8,
                    device=device,
                )
                for peer in range(world)
            ]

        parts = torch.empty(
            (world, local, self.hidden), dtype=torch.bfloat16, device=device
        )
        if device.type == "cuda":
            main = torch.cuda.current_stream(device)
            side = sp_prefill._side_stream(device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                sp_rows.exchange_many_into((xq_send, xq_recv), (sf_send, sf_recv))
            self._project_sp_shard(
                rank, xq_send[rank], sf_send[rank], parts[rank], real, local
            )
            main.wait_stream(side)
        else:
            sp_rows.exchange_many_into((xq_send, xq_recv), (sf_send, sf_recv))
            self._project_sp_shard(
                rank, xq_send[rank], sf_send[rank], parts[rank], real, local
            )
        for peer in range(world):
            if peer != rank:
                self._project_sp_shard(
                    peer, xq_recv[peer], sf_recv[peer], parts[peer], real, local
                )
        if then is not None:
            then()
        if sp_rows.unreduced:
            return parts
        return collectives.rank_order_sum(list(parts.unbind(0)))

    def __call__(self, o: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Project WO-A's input ``o`` ([T, heads, head_dim] contiguous BF16, as the
        sparse MLA kernels store it) into ``out`` ([T, hidden] BF16)."""
        rows = o.shape[0]
        if not rows:
            return out
        if self.a.columns == 0:
            from . import columns

            columns.zero_(out[:rows])
            return out
        scratch = current_preallocated_workspace()
        # One borrow for everything live at once: WO-A's partials, then WO-B's MXFP8
        # input in whole decode tiles.
        partial_specs = self.a.partial_specs(rows)
        views = _scratch(
            (
                *partial_specs,
                *_activation_specs(rows, self.a.columns, self.b.tilelang_decode_rows),
            ),
            scratch,
        )
        partials = views[0] if partial_specs else None
        xq, sf = views[-2], views[-1]
        self.a(o.view(rows, -1), xq[:rows], sf[:rows], partials)
        _block32_gemm(self.b, xq, sf, out, rows)
        return out


__all__ = ["TileLangWOProjection"]
