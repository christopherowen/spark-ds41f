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
from typing import Any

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
from . import pdl, prepare
from .gemm import (
    DECODE_TILE_ROWS,
    SF_BLOCK,
    SPLIT_FP8,
    TILE_CONTIGUOUS_FP8,
    TILE_WEIGHT_K,
    TILE_WEIGHT_N,
    WIDE_DECODE,
    decode_tile_rows,
    fp8_decode_config,
    fp8_prefill_config,
    mxfp8_gemm,
    mxfp8_gemm_decode_roce,
    mxfp8_grouped_cast,
    mxfp8_grouped_cast_decode,
    mxfp8_grouped_cast_tall,
    mxfp8_grouped_partials,
    pack_scale_words,
    pack_weight_tiles,
    scale_words,
    splitk_reduce,
    splitk_reduce_cast,
    unpack_weight_tiles,
)
from .roce_direct import (
    DIRECT_ROCE_MAX_ROWS,
    direct_spec_from_handle,
    tp_direct_handle,
)
from .linear import (
    _activation_specs,
    _block32_gemm,
    _block32_scale_words,
    _calls,
    _declare_block32,
    _launch,
    _scratch,
    _warm_casts,
    cast_mxfp8,
)

# WO-A's native MXFP8 GEMM sums K in _WO_A_SHARDS shards at every row count, each
# from zero, added in shard order, so decode and prefill rows are bit-identical
# across all batch sizes and tiles:
# - 1..32 rows use split-K block_M=32, block_K=256 (13.4 us vs 25.3 us W8A16);
# - 33..128 rows use in-kernel shard accumulation with block_K=128 (16..28 us);
# - >128 rows use warp-specialized prefill 128x64x128 (2.58 ms at 4048x8G).
_WO_A_SHARDS = 4
_WO_A_TILES = {
    16: dict(split=True, block_M=16, block_K=256),
    32: dict(split=True, block_M=32, block_K=256),
    64: dict(split=False, block_M=64, block_K=128),
    96: dict(split=False, block_M=96, block_K=128),
    128: dict(split=False, block_M=128, block_K=128),
    None: dict(split=False, block_M=128, block_K=128),
}
_WO_A_COMMON = dict(block_N=64, num_stages=2, threads=128)


def _wo_a_tile(
    bucket: int | None, groups: int, n_per_group: int, k: int, tile_contiguous: bool
) -> dict:
    """Resolve the bit-exact MXFP8 WO-A tile for ``(bucket, groups, n_per_group, k)``."""
    tile = dict(_WO_A_TILES[bucket])
    if bucket == 16 and groups > 0 and tile_contiguous and k % (256 * _WO_A_SHARDS) == 0:
        return dict(
            split=False,
            block_M=16,
            block_N=32,
            block_K=256,
            num_stages=5,
            threads=128,
            fast_epilogue=True,
        )
    if bucket == 32 and groups > 0 and tile_contiguous and k % (256 * _WO_A_SHARDS) == 0:
        return dict(
            split=False,
            block_M=32,
            block_N=32,
            block_K=256,
            num_stages=4,
            threads=128,
            fast_epilogue=True,
        )
    if bucket is None and n_per_group % 128 == 0 and k % (128 * _WO_A_SHARDS) == 0:
        return dict(
            split=False,
            block_M=128,
            block_N=128,
            block_K=128,
            num_stages=2,
            threads=256,
            swizzle_panel=8,
            prod_regs=32,
            cons_regs=224,
            fast_epilogue=True,
        )
    if tile["block_K"] == 256 and k % (256 * _WO_A_SHARDS) != 0:
        tile["block_K"] = 128
    if bucket in (64, 96, 128) and groups == 1:
        if tile_contiguous:
            tile["fast_epilogue"] = True
        else:
            tile["split"] = True
    return tile


class _Weight:
    """A block-32 FP8 weight and its scales; weak-referenceable for the custom op."""

    def __init__(self, layer: nn.Module, groups: int):
        self.weight = layer.weight.detach()
        if getattr(layer.weight, "_direct_arena_backed", False):
            self.weight._direct_arena_backed = True
        if getattr(layer.weight, "_tilelang_weight_packed", False):
            self.weight._tilelang_weight_packed = True
        self.weight_scale_inv = layer.weight_scale_inv.detach()
        self.groups = groups
        _block32_scale_words(self)
        if getattr(self.weight, "_tilelang_weight_packed", False):
            layer.weight._tilelang_weight_packed = True

    def declare_kernels(self) -> None:
        """Declare the GEMMs; the caller hands them MXFP8 activations, so there is
        no per-token cast to prepare."""
        _declare_block32(self, self.groups, cast=False)
        # Verification steps stay on decode tiles to 128 rows: one 96-row tile to 96
        # and one 128-row tile for 97..128 rows (WIDE_DECODE).
        self.tilelang_decode_rows = 128
        self.tilelang_decode_roce: dict[tuple, object] = {}
        handle = tp_direct_handle()
        n, k = self.weight.shape
        if handle is not None and n > 0 and k > 0 and self.groups == 1:
            spec = direct_spec_from_handle(handle)
            wide = WIDE_DECODE.get((n, k), {})
            heights = sorted({*DECODE_TILE_ROWS, *wide.values()})
            tile_kw = (
                {"tile_contiguous": True} if (n, k) in TILE_CONTIGUOUS_FP8 else {}
            )
            roce_calls = {
                block_M: prepare.call(
                    mxfp8_gemm_decode_roce,
                    n,
                    k,
                    spec,
                    **fp8_decode_config(n, k, block_M, 1),
                    padded_rows=True,
                    **tile_kw,
                )
                for block_M in heights
            }

            def bind_roce() -> None:
                for block_M, call in roce_calls.items():
                    self.tilelang_decode_roce[(spec, block_M)] = prepare.launch(call)

            prepare.declare(lambda: list(roce_calls.values()), bind=bind_roce)

    def _roce_decode_kernel(self, handle, rows: int):
        n, k = self.weight.shape
        block_M = decode_tile_rows(rows, self.tilelang_wide)
        spec = direct_spec_from_handle(handle)
        cache = getattr(self, "tilelang_decode_roce", None)
        if cache is None:
            cache = {}
            self.tilelang_decode_roce = cache
        key = (spec, block_M)
        kernel = cache.get(key)
        if kernel is None:
            tile_kw = (
                {"tile_contiguous": True} if (n, k) in TILE_CONTIGUOUS_FP8 else {}
            )
            kernel = mxfp8_gemm_decode_roce(
                n,
                k,
                spec,
                **fp8_decode_config(n, k, block_M, 1),
                padded_rows=True,
                **tile_kw,
            )
            cache[key] = kernel
        return kernel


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


class _GroupedMXFP8:
    """WO-A for native MXFP8 x MXFP8 GEMM: the FP8 weight, its packed uint32 UE8M0
    scale words (also what the L2 prefetch reads beside it, as ``tilelang_weight_sf``)
    and one kernel per row bucket."""

    def __init__(
        self, layer: nn.Module, groups: int, *, pack_tiles: bool = True
    ):
        arena_backed = bool(getattr(layer.weight, "_direct_arena_backed", False))
        self.weight = layer.weight.detach()
        raw_sf = layer.weight_scale_inv.detach().view(torch.uint8)
        self.raw_weight_sf = raw_sf
        self.tilelang_weight_sf = (
            pack_scale_words(raw_sf) if groups and self.weight.shape[0] else raw_sf
        )
        self.columns = self.weight.shape[0]
        self.groups = groups
        k = self.weight.shape[1]
        n_per_group = self.columns // groups if groups else 0
        self.tilelang_weight_packed = False
        self.tilelang_weight = self.weight
        if (
            pack_tiles
            and groups > 0
            and self.columns > 0
            and self.columns % TILE_WEIGHT_N == 0
            and k % (256 * _WO_A_SHARDS) == 0
        ):
            if getattr(layer.weight, "_tilelang_weight_packed", False):
                self.tilelang_weight = self.weight.data.view(
                    self.columns * (k // TILE_WEIGHT_K), TILE_WEIGHT_K
                )
                self.tilelang_weight_packed = True
            else:
                packed = pack_weight_tiles(self.weight)
                if arena_backed and self.weight.is_contiguous():
                    # Pack in place inside model._direct_weight_arena rather than
                    # pinning an unpacked duplicate for the lifetime of the arena.
                    self.weight.data.copy_(packed.view(self.columns, k))
                    layer.weight._tilelang_weight_packed = True
                    self.tilelang_weight = self.weight.data.view(packed.shape)
                    del packed
                else:
                    self.weight.data = packed.view(self.columns, k)
                    self.tilelang_weight = packed
                self.tilelang_weight_packed = True
        self._tiles = {
            bucket: _wo_a_tile(
                bucket, groups, n_per_group, k, self.tilelang_weight_packed
            )
            for bucket in _WO_A_TILES
        }

    def _kernels(self) -> dict:
        """Every kernel of WO-A, as calls: one per row bucket, and the split path's
        reduce."""
        n, k = self.weight.shape
        groups = self.groups
        tc = self.tilelang_weight_packed
        kernels = {}
        for bucket, tile in self._tiles.items():
            cfg = {**_WO_A_COMMON, **{m: v for m, v in tile.items() if m != "split"}}
            if tile["split"]:
                kernels[bucket] = prepare.call(
                    mxfp8_grouped_partials,
                    n // groups,
                    k,
                    groups,
                    _WO_A_SHARDS,
                    **cfg,
                )
            elif bucket is None:
                kernels[bucket] = prepare.call(
                    mxfp8_grouped_cast,
                    n // groups,
                    k,
                    groups,
                    shards=_WO_A_SHARDS,
                    group_outer=(groups > 1),
                    tile_contiguous=tc,
                    **cfg,
                )
            else:
                kernels[bucket] = prepare.call(
                    mxfp8_grouped_cast_decode,
                    n // groups,
                    k,
                    groups,
                    shards=_WO_A_SHARDS,
                    tile_contiguous=tc,
                    **cfg,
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

    def _bf16_kernels(self) -> dict:
        n, k = self.weight.shape
        groups = self.groups
        block_k = 256 if k % (256 * _WO_A_SHARDS) == 0 else 128
        return {
            "bf16_partials": prepare.call(
                mxfp8_grouped_partials,
                n // groups,
                k,
                groups,
                _WO_A_SHARDS,
                block_M=32,
                block_K=block_k,
                **_WO_A_COMMON,
            ),
            "bf16_reduce": prepare.call(splitk_reduce, n, _WO_A_SHARDS),
        }

    def declare_bf16_kernels(self) -> None:
        if self.groups == 0 or self.columns == 0:
            return
        kernels = self._bf16_kernels()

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

    def _cast_input(self, x):
        if isinstance(x, tuple):
            o_q, o_sf = x
            rows = o_q.shape[0]
            return rows, o_q.view(rows, -1), o_sf.view(rows, -1).view(torch.uint32)
        if not isinstance(x, torch.Tensor) and hasattr(x, "values"):
            rows = x.values.shape[0]
            return (
                rows,
                x.values.view(rows, -1),
                x.scales.view(rows, -1).view(torch.uint32),
            )
        rows = x.shape[0]
        x2d = x.view(rows, -1)
        a_q = torch.empty(x2d.shape, dtype=torch.float8_e4m3fn, device=x.device)
        a_sf_u8 = torch.empty(
            (rows, 4 * scale_words(x2d.shape[1])), dtype=torch.uint8, device=x.device
        )
        pdl.per_token_cast(
            x2d,
            "e4m3",
            SF_BLOCK,
            round_sf=True,
            use_packed_ue8m0=True,
            out=(a_q, a_sf_u8),
        )
        return rows, a_q, a_sf_u8.view(torch.uint32)

    def __call__(self, x, xq, sf, partials=None) -> None:
        """WO-A of ``x`` (either ``(o_q, o_sf)`` MXFP8 tuple or BF16 tensor),
        cast as the reference's ``act_quant`` into ``xq`` (E4M3) and ``sf``
        (UE8M0 bytes); ``partials`` from ``partial_specs`` on the split path."""
        rows, a_q, a_sf = self._cast_input(x)
        bucket = self.bucket(rows)
        weight = self.tilelang_weight
        if not self._tiles[bucket]["split"]:
            self.kernels[bucket](
                a_q, a_sf, weight, self.tilelang_weight_sf, xq, sf
            )
            return
        self.kernels[bucket](
            a_q, a_sf, weight, self.tilelang_weight_sf, partials
        )
        self.reduce(partials, xq, sf)

    def forward_bf16(self, x, out, partials=None) -> None:
        rows, a_q, a_sf = self._cast_input(x)
        if partials is None:
            partials = torch.empty(
                (_WO_A_SHARDS, rows, self.columns),
                dtype=torch.float32,
                device=a_q.device,
            )
        self.bf16_partials(a_q, a_sf, self.weight, self.tilelang_weight_sf, partials)
        self.bf16_reduce(partials, out)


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
        use_mxfp8: bool = True,
        enable_bf16_wo_a: bool = False,
    ):
        del use_mxfp8
        self._enable_bf16_wo_a = bool(enable_bf16_wo_a)
        self.a = _GroupedMXFP8(
            wo_a, groups, pack_tiles=not self._enable_bf16_wo_a
        )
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
        self.sp_full_a_kernel_small = None
        self.sp_full_b_weight: torch.Tensor | None = None
        self.sp_full_b_sf: torch.Tensor | None = None
        self.sp_full_b_kernel = None
        self.sp_full_b_shards_kernel = None
        self._needs_sp_full_b_shards: bool = False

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
            and group_width % (128 * _WO_A_SHARDS) == 0
        )
        self.sp_full_groups = full_groups if self.sp_full_heads else 0

    def _sp_full_head_calls(
        self,
    ) -> tuple[prepare.TileLangCall, prepare.TileLangCall, prepare.TileLangCall] | None:
        if not self.sp_full_heads:
            return None
        world = len(self.sp_rank_groups)
        full_groups = self.sp_full_groups
        full_cols = full_groups * self.rank_width
        group_width = int(self.a.weight.shape[1])
        if self.rank_width % 128 == 0:
            tile_a = False
            wo_a_call = prepare.call(
                mxfp8_grouped_cast,
                self.rank_width,
                group_width,
                full_groups,
                shards=_WO_A_SHARDS,
                block_M=128,
                block_N=128,
                block_K=128,
                num_stages=2,
                threads=256,
                swizzle_panel=0,
                group_outer=True,
                tile_contiguous=False,
                prod_regs=32,
                cons_regs=224,
                fast_epilogue=True,
            )
        else:
            tile_a = (full_cols % TILE_WEIGHT_N == 0) and (
                group_width % TILE_WEIGHT_K == 0
            )
            wo_a_call = prepare.call(
                mxfp8_grouped_cast_tall,
                self.rank_width,
                group_width,
                full_groups,
                shards=_WO_A_SHARDS,
                block_M=96,
                block_N=128,
                block_K=128,
                num_stages=3,
                threads=256,
                swizzle_panel=0,
                group_outer=True,
                tile_contiguous=tile_a,
            )
        wo_a_small_call = prepare.call(
            mxfp8_grouped_cast_tall,
            self.rank_width,
            group_width,
            full_groups,
            shards=_WO_A_SHARDS,
            block_M=64,
            block_N=128,
            block_K=128,
            num_stages=3,
            threads=256,
            swizzle_panel=0,
            group_outer=True,
            tile_contiguous=tile_a,
        )
        wo_b_tile = {"tile_contiguous": True} if self.hidden % TILE_WEIGHT_N == 0 else {}
        wo_b_call = prepare.call(
            mxfp8_gemm,
            self.hidden,
            full_cols,
            block_M=128,
            block_N=128,
            block_K=64,
            num_stages=4,
            threads=256,
            swizzle_panel=8,
            groups=1,
            shards=world,
            round_shards=True,
            prod_regs=24,
            cons_regs=232,
            **wo_b_tile,
        )
        return wo_a_call, wo_a_small_call, wo_b_call

    def _sp_full_b_shards_call(self) -> prepare.TileLangCall | None:
        if not self.sp_full_heads:
            return None
        world = len(self.sp_rank_groups)
        full_cols = self.sp_full_groups * self.rank_width
        wo_b_tile = {"tile_contiguous": True} if self.hidden % TILE_WEIGHT_N == 0 else {}
        return prepare.call(
            mxfp8_gemm,
            self.hidden,
            full_cols,
            block_M=128,
            block_N=128,
            block_K=64,
            num_stages=4,
            threads=256,
            swizzle_panel=8,
            groups=1,
            shards=world,
            emit_shards=True,
            prod_regs=24,
            cons_regs=232,
            **wo_b_tile,
        )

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
        if self._enable_bf16_wo_a and self.a.columns > 0:
            self.a.declare_bf16_kernels()
            cols = self.a.columns
            prepare.declare(warm=lambda c=cols: _warm_casts(c))
        if not self.sp_rank_groups:
            return
        from . import collectives, columns

        full_calls = self._sp_full_head_calls()
        shards_call = (
            self._sp_full_b_shards_call()
            if (full_calls is not None and self._needs_sp_full_b_shards)
            else None
        )
        sp_calls = {} if full_calls is not None else self._sp_prefill_calls()
        world = len(self.sp_rank_groups)
        extra_calls = [
            *sp_calls.values(),
            *(full_calls if full_calls is not None else ()),
            *((shards_call,) if shards_call is not None else ()),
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
            if full_calls is None:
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
            else:
                self.sp_shards = None
                cols = self.sp_rank_groups[0] * rank_width
                sf_words = scale_words(cols)
                full_b_w = (
                    gathered_w[:, :, :cols]
                    .permute(1, 0, 2)
                    .reshape(self.hidden, world * cols)
                    .contiguous()
                )
                self.sp_full_b_weight = (
                    pack_weight_tiles(full_b_w)
                    if self.hidden % TILE_WEIGHT_N == 0
                    else full_b_w
                )
                self.sp_full_b_sf = (
                    gathered_sf[:, :, :sf_words]
                    .permute(1, 0, 2)
                    .reshape(self.hidden // 32, world * sf_words)
                    .contiguous()
                )
                a_w = self.a.weight
                if getattr(self.a, "tilelang_weight_packed", False):
                    a_w = unpack_weight_tiles(self.a.tilelang_weight, *a_w.shape)
                full_a_w = tensor_model_parallel_all_gather(
                    a_w.contiguous(), dim=0
                ).contiguous()
                if self.rank_width % 128 == 0:
                    self.sp_full_a_weight = full_a_w
                else:
                    tile_a = (
                        (full_a_w.shape[0] % TILE_WEIGHT_N == 0)
                        and (full_a_w.shape[1] % TILE_WEIGHT_K == 0)
                    )
                    self.sp_full_a_weight = (
                        pack_weight_tiles(full_a_w) if tile_a else full_a_w
                    )
                self.sp_full_a_sf = tensor_model_parallel_all_gather(
                    self.a.tilelang_weight_sf.contiguous(), dim=0
                ).contiguous()
                self.sp_full_a_kernel = prepare.launch(full_calls[0])
                self.sp_full_a_kernel_small = prepare.launch(full_calls[1])
                self.sp_full_b_kernel = prepare.launch(full_calls[2])
                if shards_call is not None:
                    self.sp_full_b_shards_kernel = prepare.launch(shards_call)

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

    def can_project_sp_full_heads(
        self, sp_rows, *, with_wo_b_lora: bool = False
    ) -> bool:
        """Whether full-head local SP WO-A/WO-B weights and kernels are bound."""
        return (
            self.sp_full_heads
            and self.sp_full_a_weight is not None
            and self.sp_full_a_sf is not None
            and self.sp_full_a_kernel is not None
            and self.sp_full_b_weight is not None
            and self.sp_full_b_sf is not None
            and self.sp_full_b_kernel is not None
            and (not with_wo_b_lora or self.sp_full_b_shards_kernel is not None)
            and len(self.sp_rank_groups) == sp_rows.world_size
            and 0 <= sp_rows.rank < sp_rows.world_size
        )

    @staticmethod
    def _normalize_sp_wo_b_loras(
        wo_b_sp_shards=None,
        lora_rows: torch.Tensor | None = None,
        sp_wo_b_loras=None,
    ) -> tuple[tuple[Any, torch.Tensor], ...]:
        if sp_wo_b_loras is not None:
            return tuple(
                (shards, lr)
                for shards, lr in sp_wo_b_loras
                if shards is not None and lr is not None
            )
        if wo_b_sp_shards is not None and lora_rows is not None:
            return ((wo_b_sp_shards, lora_rows),)
        return ()

    def _run_sp_full_b_slice(
        self,
        xq_slice: torch.Tensor,
        sf_slice: torch.Tensor,
        out_slice: torch.Tensor,
        *,
        wo_b_sp_shards=None,
        lora_rows: torch.Tensor | None = None,
        sp_wo_b_loras=None,
    ) -> None:
        """Run full-head WO-B on ``xq_slice`` into ``out_slice``.

        Stock runs the single fused ``round_shards=True`` GEMM. When ``wo_b``
        LoRA is active, ``sp_full_b_shards_kernel`` emits each logical TP
        shard's BF16 base output, each shard adds its own rank-local LoRA delta
        in BF16, and ``rank_order_sum`` reduces shards in exact rank order —
        matching non-SP TP arithmetic to 0 ULP.
        """
        active_loras = self._normalize_sp_wo_b_loras(
            wo_b_sp_shards, lora_rows, sp_wo_b_loras
        )
        if not active_loras:
            self.sp_full_b_kernel(
                xq_slice,
                self.sp_full_b_weight,
                sf_slice.view(torch.uint32),
                self.sp_full_b_sf,
                out_slice,
            )
            return
        from spark_ds41.model.lora import apply_mxfp8_lora_inplace
        from . import collectives

        m = int(xq_slice.shape[0])
        world = len(self.sp_rank_groups)
        cols = self.sp_rank_groups[0] * self.rank_width
        sf_bytes = 4 * scale_words(cols)
        parts = torch.empty(
            (world, m, self.hidden), dtype=torch.bfloat16, device=out_slice.device
        )
        self.sp_full_b_shards_kernel(
            xq_slice,
            self.sp_full_b_weight,
            sf_slice.view(torch.uint32),
            self.sp_full_b_sf,
            parts,
        )
        for s in range(world):
            for shards_i, lr_i in active_loras:
                shard_lora = shards_i[s]
                if shard_lora is not None:
                    apply_mxfp8_lora_inplace(
                        xq_slice[:, s * cols : (s + 1) * cols],
                        sf_slice[:, s * sf_bytes : (s + 1) * sf_bytes],
                        m,
                        shard_lora[0],
                        shard_lora[1],
                        lr_i,
                        parts[s],
                    )
        collectives.rank_order_sum(list(parts.unbind(0)), out=out_slice)

    def project_sp_full_heads(
        self,
        o_local: torch.Tensor,
        sp_rows,
        *,
        then=None,
        wo_b_sp_shards=None,
        lora_rows: torch.Tensor | None = None,
        sp_wo_b_loras=None,
    ) -> torch.Tensor:
        """Project local full-head attention output ``o_local`` (``[real, full_heads,
        head_dim]`` BF16) through full WO-A and rank-order-rounded WO-B without any
        collective exchange, returning ``[local, hidden]`` BF16."""
        from . import columns

        active_loras = self._normalize_sp_wo_b_loras(
            wo_b_sp_shards, lora_rows, sp_wo_b_loras
        )
        use_wo_b_lora = bool(active_loras)
        if not self.can_project_sp_full_heads(
            sp_rows, with_wo_b_lora=use_wo_b_lora
        ):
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
                o_q, o_sf = o_local
                a_q = o_q.view(real, -1)
                a_sf = o_sf.view(real, -1).view(torch.uint32)
            else:
                x2d = o_local.view(real, -1)
                a_q = torch.empty(x2d.shape, dtype=torch.float8_e4m3fn, device=device)
                a_sf_u8 = torch.empty(
                    (real, 4 * scale_words(x2d.shape[1])),
                    dtype=torch.uint8,
                    device=device,
                )
                pdl.per_token_cast(
                    x2d,
                    "e4m3",
                    SF_BLOCK,
                    round_sf=True,
                    use_packed_ue8m0=True,
                    out=(a_q, a_sf_u8),
                )
                a_sf = a_sf_u8.view(torch.uint32)
            wo_a_kernel = (
                self.sp_full_a_kernel_small
                if (real <= 128 and self.sp_full_a_kernel_small is not None)
                else self.sp_full_a_kernel
            )
            wo_a_kernel(
                a_q,
                a_sf,
                self.sp_full_a_weight,
                self.sp_full_a_sf,
                xq,
                sf,
            )
            defer_slot = _DEFERRED_WOB_SLOT.get()
            if defer_slot is not None and local >= 1536:
                from spark_ds41.model.kernels import ab_ffn_split

                qh = ab_ffn_split(local)
                if 0 < qh < real:
                    self._run_sp_full_b_slice(
                        xq[:qh],
                        sf[:qh],
                        out[:qh],
                        sp_wo_b_loras=(
                            tuple((s, lr[:qh]) for s, lr in active_loras)
                            if use_wo_b_lora
                            else None
                        ),
                    )
                    held = [
                        xq,
                        sf,
                        out,
                        then,
                        active_loras if use_wo_b_lora else None,
                    ]

                    def _run_wob_half_b() -> None:
                        xq_h, sf_h, out_h, then_cb, loras_h = held
                        if xq_h is None:
                            return
                        self._run_sp_full_b_slice(
                            xq_h[qh:real],
                            sf_h[qh:real],
                            out_h[qh:real],
                            sp_wo_b_loras=(
                                tuple((s, lr[qh:real]) for s, lr in loras_h)
                                if loras_h is not None
                                else None
                            ),
                        )
                        if real < local:
                            columns.zero_(out_h[real:local])
                        held[:] = [None, None, None, None, None]
                        if then_cb is not None:
                            then_cb()

                    defer_slot.append(_run_wob_half_b)
                    return out
            self._run_sp_full_b_slice(
                xq,
                sf,
                out[:real],
                sp_wo_b_loras=(
                    tuple((s, lr[:real]) for s, lr in active_loras)
                    if use_wo_b_lora
                    else None
                ),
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
        *,
        wo_b_lora: tuple[torch.Tensor, torch.Tensor] | None = None,
        lora_rows: torch.Tensor | None = None,
        wo_b_loras=None,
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
            if wo_b_loras is not None:
                from spark_ds41.model.lora import apply_mxfp8_lora_inplace

                for pair, lr in wo_b_loras:
                    if pair is not None and lr is not None:
                        apply_mxfp8_lora_inplace(
                            xq[:real],
                            sf[:real],
                            real,
                            pair[0],
                            pair[1],
                            lr[:real],
                            out[:real],
                        )
            elif wo_b_lora is not None and lora_rows is not None:
                from spark_ds41.model.lora import apply_mxfp8_lora_inplace

                apply_mxfp8_lora_inplace(
                    xq[:real],
                    sf[:real],
                    real,
                    wo_b_lora[0],
                    wo_b_lora[1],
                    lora_rows[:real],
                    out[:real],
                )
        if real < local:
            columns.zero_(out[real:local])

    def project_sp(
        self,
        o: torch.Tensor,
        sp_rows,
        *,
        then=None,
        wo_b_sp_shards=None,
        lora_rows: torch.Tensor | None = None,
        sp_wo_b_loras=None,
    ) -> torch.Tensor:
        """Project ``o`` on all ``T`` rows through WO-A, exchange the native MXFP8
        ``o_lora`` rows across ranks while projecting this rank's own WO-B shard on
        local rows, and project the peer WO-B shards on local rows into rank-order
        ``parts`` (``[world, L, hidden]`` BF16, or their rank-order sum when
        ``sp_rows.unreduced`` is False)."""
        from spark_ds41.model import sp_prefill
        from . import collectives, columns

        is_mxfp8 = isinstance(o, tuple)
        rows = o[0].shape[0] if is_mxfp8 else o.shape[0]
        if rows != sp_rows.num_tokens:
            raise ValueError(f"V4.1 SP WO expects {sp_rows.num_tokens} rows")
        if not self.can_project_sp(sp_rows):
            raise RuntimeError("SP WO shards must be bound before project_sp")
        assert self.sp_shards is not None
        world, rank = sp_rows.world_size, sp_rows.rank
        local, padded = sp_rows.local_rows, sp_rows.padded_rows
        real = sp_rows.real_rows
        device = o[0].device if is_mxfp8 else o.device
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
                self.a(o, xq_flat[:rows], sf_flat[:rows], partials)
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

        active_loras = self._normalize_sp_wo_b_loras(
            wo_b_sp_shards, lora_rows, sp_wo_b_loras
        )

        def _proj_shard(peer_idx: int, xq_p, sf_p, out_p) -> None:
            if active_loras:
                peer_loras = [
                    (shards_i[peer_idx], lr_i)
                    for shards_i, lr_i in active_loras
                    if shards_i[peer_idx] is not None
                ]
                self._project_sp_shard(
                    peer_idx,
                    xq_p,
                    sf_p,
                    out_p,
                    real,
                    local,
                    wo_b_loras=peer_loras or None,
                )
            else:
                self._project_sp_shard(peer_idx, xq_p, sf_p, out_p, real, local)

        if device.type == "cuda":
            main = torch.cuda.current_stream(device)
            side = sp_prefill._side_stream(device)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                sp_rows.exchange_many_into((xq_send, xq_recv), (sf_send, sf_recv))
            _proj_shard(rank, xq_send[rank], sf_send[rank], parts[rank])
            main.wait_stream(side)
        else:
            sp_rows.exchange_many_into((xq_send, xq_recv), (sf_send, sf_recv))
            _proj_shard(rank, xq_send[rank], sf_send[rank], parts[rank])
        for peer in range(world):
            if peer != rank:
                _proj_shard(peer, xq_recv[peer], sf_recv[peer], parts[peer])
        if then is not None:
            then()
        if sp_rows.unreduced:
            return parts
        return collectives.rank_order_sum(list(parts.unbind(0)))

    def __call__(self, o, out: torch.Tensor | None, *, direct_roce=None) -> torch.Tensor | None:
        """Project WO-A's input ``o`` (``(o_q, o_sf)`` MXFP8 tuple or ``[T, heads, head_dim]``
        BF16) into ``out`` ([T, hidden] BF16), or directly into SparkNet's pinned
        send slot + doorbell when ``direct_roce`` is a ``SparknetDirectHandle``."""
        rows = o[0].shape[0] if isinstance(o, tuple) else o.shape[0]
        if not rows:
            return out
        if self.a.columns == 0:
            if direct_roce is not None:
                raise RuntimeError("direct_roce requires non-empty WO-A shard")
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
        self.a(o, xq[:rows], sf[:rows], partials)
        if (
            direct_roce is not None
            and rows <= DIRECT_ROCE_MAX_ROWS
            and rows <= self.b.tilelang_decode_rows
        ):
            weight = getattr(self.b, "tilelang_weight", self.b.weight)
            kernel = self.b._roce_decode_kernel(direct_roce, rows)
            kernel(
                xq,
                weight,
                sf.view(torch.uint32),
                self.b.tilelang_weight_sf,
                direct_roce.counters,
                int(rows),
                int(direct_roce.region_base),
                int(direct_roce.send_off),
                int(direct_roce.ctrl_off),
                int(direct_roce.slot_bytes),
                int(direct_roce.stage_idx),
                int(direct_roce.rung_idx),
            )
            return None
        _block32_gemm(self.b, xq, sf, out, rows)
        return out

    def project_with_lora(
        self,
        o,
        out: torch.Tensor,
        lora,
        lora_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Project ``o`` with row-masked ``wo_a``/``wo_b`` LoRA in pure TileLang."""
        return self.project_with_loras(o, out, ((lora, lora_rows),))

    def project_with_loras(
        self,
        o,
        out: torch.Tensor,
        loras,
    ) -> torch.Tensor:
        """Project ``o`` with one or more row-masked ``wo_a``/``wo_b`` LoRA adapters."""
        from spark_ds41.model.lora import (
            apply_bf16_lora_inplace,
            apply_grouped_wo_a_lora_inplace,
            apply_mxfp8_lora_inplace,
        )

        rows = o[0].shape[0] if isinstance(o, tuple) else o.shape[0]
        if not rows:
            return out
        if self.a.columns == 0:
            from . import columns

            columns.zero_(out[:rows])
            return out
        active_loras = tuple(
            (lora, lr) for lora, lr in loras if lora is not None and lr is not None
        )
        scratch = current_preallocated_workspace()
        partial_specs = self.a.partial_specs(rows)
        if not any(lora.wo_a is not None for lora, _ in active_loras):
            views = _scratch(
                (
                    *partial_specs,
                    *_activation_specs(
                        rows, self.a.columns, self.b.tilelang_decode_rows
                    ),
                ),
                scratch,
            )
            partials = views[0] if partial_specs else None
            xq, sf = views[-2], views[-1]
            self.a(
                o if not isinstance(o, torch.Tensor) else o.view(rows, -1),
                xq[:rows],
                sf[:rows],
                partials,
            )
            _block32_gemm(self.b, xq, sf, out, rows)
            for lora, lora_rows in active_loras:
                if lora.wo_b is not None:
                    apply_mxfp8_lora_inplace(
                        xq, sf, rows, lora.wo_b[0], lora.wo_b[1], lora_rows, out
                    )
            return out

        if not self._enable_bf16_wo_a or not hasattr(self.a, "forward_bf16"):
            raise RuntimeError(
                "wo_a LoRA requires TileLangWOProjection(enable_bf16_wo_a=True)"
            )
        if not isinstance(o, torch.Tensor):
            raise RuntimeError("wo_a LoRA requires BF16 attention output tensor")

        bf16_specs = (((_WO_A_SHARDS, rows, self.a.columns), torch.float32),)
        partials = _scratch(bf16_specs, scratch)[0]
        z = torch.empty((rows, self.a.columns), dtype=torch.bfloat16, device=o.device)
        self.a.forward_bf16(o.view(rows, -1), z, partials)
        x_groups = o.view(rows, self.a.groups, -1)
        for lora, lora_rows in active_loras:
            if lora.wo_a is not None:
                apply_grouped_wo_a_lora_inplace(
                    x_groups, lora.wo_a[0], lora.wo_a[1], lora_rows, z
                )
        z_cast = cast_mxfp8(z)
        _block32_gemm(self.b, z_cast.values, z_cast.scales, out, rows)
        for lora, lora_rows in active_loras:
            if lora.wo_b is not None:
                if lora.wo_a is not None:
                    apply_bf16_lora_inplace(
                        z, lora.wo_b[0], lora.wo_b[1], lora_rows, out
                    )
                else:
                    apply_mxfp8_lora_inplace(
                        z_cast.values,
                        z_cast.scales,
                        rows,
                        lora.wo_b[0],
                        lora.wo_b[1],
                        lora_rows,
                        out,
                    )
        return out


__all__ = ["TileLangWOProjection"]
