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

import torch
from torch import nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
)
from vllm.v1.worker.workspace import current_preallocated_workspace

from spark_ds41.model import l2_prefetch
from . import prepare, quant_common
from .gemm import (
    SPLIT_FP8,
    TILE_CONTIGUOUS_FP8,
    TILE_WEIGHT_K,
    fp8_prefill_config,
    fp8w_bf16_gemm,
    fp8w_bf16_gemm_cast,
    fp8w_bf16_gemm_partials,
    mxfp8_gemm,
    mxfp8_gemm_cast,
    pack_weight_tiles,
    scale_words,
    splitk_reduce,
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
    _warm_casts,
    cast_mxfp8,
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

    def _bf16_kernels(self) -> dict:
        n, k = self.weight.shape
        groups = self.groups
        bf16_kernels = {}
        for bucket, tile in self._tiles.items():
            if not tile["split"]:
                cfg = {
                    **_WO_A_COMMON,
                    **{m: v for m, v in tile.items() if m != "split"},
                }
                bf16_kernels[bucket] = prepare.call(
                    fp8w_bf16_gemm,
                    n // groups,
                    k,
                    groups,
                    shards=_WO_A_SHARDS,
                    **cfg,
                )
        return {
            "bf16_kernels": bf16_kernels,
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

    def __call__(self, x, xq, sf, partials=None) -> None:
        """WO-A of ``x``, cast as the reference's ``act_quant`` into ``xq`` (E4M3) and
        ``sf`` (UE8M0 bytes); ``partials`` from ``partial_specs`` on the split path."""
        bucket = self.bucket(x.shape[0])
        if not self._tiles[bucket]["split"]:
            self.kernels[bucket](x, self.weight, self.tilelang_weight_sf, xq, sf)
            return
        self.kernels[bucket](x, self.weight, self.tilelang_weight_sf, partials)
        self.reduce(partials, xq, sf)

    def forward_bf16(self, x, out, partials=None) -> None:
        bucket = self.bucket(x.shape[0])
        if not self._tiles[bucket]["split"]:
            self.bf16_kernels[bucket](x, self.weight, self.tilelang_weight_sf, out)
            return
        self.kernels[bucket](x, self.weight, self.tilelang_weight_sf, partials)
        self.bf16_reduce(partials, out)


_WO_A_MXFP8_TILES = {
    16: dict(block_M=16, block_N=32, block_K=128, num_stages=2, threads=128),
    32: dict(block_M=32, block_N=32, block_K=128, num_stages=2, threads=128),
    64: dict(block_M=64, block_N=32, block_K=128, num_stages=2, threads=128),
    96: dict(block_M=96, block_N=64, block_K=128, num_stages=2, threads=128),
    128: dict(block_M=128, block_N=64, block_K=128, num_stages=2, threads=128),
    None: dict(block_M=128, block_N=128, block_K=128, num_stages=2, threads=256),
}


class _GroupedMXFP8:
    """Native MXFP8 x MXFP8 WO-A consuming sparse_mla's (E4M3, UE8M0) output directly."""

    def __init__(self, layer: nn.Module, groups: int):
        self.weight = layer.weight.detach()
        self.tilelang_weight_sf = layer.weight_scale_inv.detach().view(torch.uint8)
        self.scale_words = self.tilelang_weight_sf.contiguous().view(torch.uint32)
        self.columns = self.weight.shape[0]
        self.groups = groups

    def _kernels(self) -> dict:
        n, k = self.weight.shape
        groups = self.groups
        n_grp = n // groups
        kernels = {}
        for bucket, cfg in _WO_A_MXFP8_TILES.items():
            kernels[bucket] = prepare.call(
                mxfp8_gemm_cast,
                n_grp,
                k,
                groups=groups,
                pdl_chain=True,
                **cfg,
            )
        return {"kernels": kernels}

    def declare_kernels(self) -> None:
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
        return next((b for b in _WO_A_MXFP8_TILES if b is not None and rows <= b), None)

    def partial_specs(self, rows: int):
        return ()

    def __call__(self, x, xq, sf, partials=None) -> None:
        rows = x.shape[0]
        if not isinstance(x, torch.Tensor):
            a_q = x.values.view(rows, -1)
            a_sf = x.scales.view(rows, -1).view(torch.uint32)
        else:
            a_q, a_sf_u8 = quant_common.per_token_cast(
                x.view(rows, -1),
                "e4m3",
                32,
                round_sf=True,
                use_packed_ue8m0=True,
            )
            a_sf = a_sf_u8.contiguous().view(torch.uint32)
        bucket = self.bucket(rows)
        self.kernels[bucket](a_q, self.weight, a_sf, self.scale_words, xq, sf)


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
        self._enable_bf16_wo_a = bool(enable_bf16_wo_a)
        self.accepts_mxfp8 = (
            bool(use_mxfp8) and not self._enable_bf16_wo_a and groups > 0
        )
        self.a = _GroupedMXFP8(wo_a, groups) if self.accepts_mxfp8 else _GroupedBF16(wo_a, groups)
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

    def enable_sp(self, rank_groups: tuple[int, ...]) -> None:
        """Record every TP rank's trimmed WO group count for SP local projection."""
        self.sp_rank_groups = tuple(int(g) for g in rank_groups)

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

        sp_calls = self._sp_prefill_calls()
        world = len(self.sp_rank_groups)
        extra_calls = [
            *sp_calls.values(),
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

        def _slice_needs_partials(a: int, b: int) -> bool:
            return b > a and bool(self.a.partial_specs(b - a))

        wo_sp_overlap = (
            device.type == "cuda"
            and cols_r > 0
            and rows >= 512
            and all(
                not _slice_needs_partials(0, min(r * local, rows))
                and not _slice_needs_partials(min(r * local + local, rows), rows)
                and not _slice_needs_partials(r * local, min(r * local + local, rows))
                for r in range(world)
            )
        )
        if wo_sp_overlap:
            def _run_a(a: int, b: int) -> None:
                if b <= a:
                    return
                sub = o[a:b]
                self.a(
                    sub if not isinstance(sub, torch.Tensor) else sub.view(b - a, -1),
                    xq_flat[a:b],
                    sf_flat[a:b],
                    None,
                )

            own_lo = rank * local
            own_hi = min(own_lo + local, rows)
            _run_a(0, min(own_lo, rows))
            _run_a(own_hi, rows)
            if rows < padded:
                columns.zero_(xq_flat[rows:])
                columns.zero_(sf_flat[rows:])

            main = torch.cuda.current_stream(device)
            side = sp_prefill._side_stream(device)
            side.wait_stream(main)
            joined = False
            try:
                ev_p1 = sp_rows.exchange_many_ring4_phased(
                    side, (xq_send, xq_recv), (sf_send, sf_recv)
                )
                if ev_p1 is not None:
                    _run_a(own_lo, own_hi)
                    self._project_sp_shard(
                        rank, xq_send[rank], sf_send[rank], parts[rank], real, local
                    )
                    main.wait_event(ev_p1)
                    nxt, prv, opp = (rank + 1) % 4, (rank + 3) % 4, (rank + 2) % 4
                    self._project_sp_shard(
                        nxt, xq_recv[nxt], sf_recv[nxt], parts[nxt], real, local
                    )
                    self._project_sp_shard(
                        prv, xq_recv[prv], sf_recv[prv], parts[prv], real, local
                    )
                    main.wait_stream(side)
                    joined = True
                    self._project_sp_shard(
                        opp, xq_recv[opp], sf_recv[opp], parts[opp], real, local
                    )
                else:
                    with torch.cuda.stream(side):
                        sp_rows.exchange_many_into(
                            (xq_send, xq_recv), (sf_send, sf_recv)
                        )
                    _run_a(own_lo, own_hi)
                    self._project_sp_shard(
                        rank, xq_send[rank], sf_send[rank], parts[rank], real, local
                    )
                    main.wait_stream(side)
                    joined = True
                    for peer in range(world):
                        if peer != rank:
                            self._project_sp_shard(
                                peer, xq_recv[peer], sf_recv[peer], parts[peer], real, local
                            )
            finally:
                if not joined:
                    main.wait_stream(side)
        else:
            if cols_r:
                if rows:
                    partial_specs = self.a.partial_specs(rows)
                    partials = (
                        _scratch(partial_specs, current_preallocated_workspace())[0]
                        if partial_specs
                        else None
                    )
                    self.a(
                        o if not isinstance(o, torch.Tensor) else o.view(rows, -1),
                        xq_flat[:rows],
                        sf_flat[:rows],
                        partials,
                    )
                if rows < padded:
                    columns.zero_(xq_flat[rows:])
                    columns.zero_(sf_flat[rows:])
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
        self.a(
            o if not isinstance(o, torch.Tensor) else o.view(rows, -1),
            xq[:rows],
            sf[:rows],
            partials,
        )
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
        from spark_ds41.model.lora import (
            apply_bf16_lora_inplace,
            apply_grouped_wo_a_lora_inplace,
            apply_mxfp8_lora_inplace,
        )

        rows = o.shape[0]
        if not rows:
            return out
        if self.a.columns == 0:
            from . import columns

            columns.zero_(out[:rows])
            return out
        scratch = current_preallocated_workspace()
        partial_specs = self.a.partial_specs(rows)
        if lora.wo_a is None:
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
            if lora.wo_b is not None:
                apply_mxfp8_lora_inplace(
                    xq, sf, rows, lora.wo_b[0], lora.wo_b[1], lora_rows, out
                )
            return out

        if not self._enable_bf16_wo_a or not isinstance(self.a, _GroupedBF16):
            raise RuntimeError(
                "wo_a LoRA requires TileLangWOProjection(enable_bf16_wo_a=True)"
            )
        if not isinstance(o, torch.Tensor):
            raise RuntimeError("wo_a LoRA requires BF16 attention output tensor")

        partials = _scratch(partial_specs, scratch)[0] if partial_specs else None
        z = torch.empty((rows, self.a.columns), dtype=torch.bfloat16, device=o.device)
        self.a.forward_bf16(o.view(rows, -1), z, partials)
        x_groups = o.view(rows, self.a.groups, -1)
        apply_grouped_wo_a_lora_inplace(
            x_groups, lora.wo_a[0], lora.wo_a[1], lora_rows, z
        )
        z_cast = cast_mxfp8(z)
        _block32_gemm(self.b, z_cast.values, z_cast.scales, out, rows)
        if lora.wo_b is not None:
            apply_bf16_lora_inplace(z, lora.wo_b[0], lora.wo_b[1], lora_rows, out)
        return out


__all__ = ["TileLangWOProjection"]
