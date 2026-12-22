"""The tall prefill gate/up kernel with its workers kept alive and its loads overlapped.

``moe_ws_gate_up_fused_96`` (tilelang/moe.py) launches one CTA per 96-row, 384-column
tile. Its producers start a K step's activation copies only once the previous step's
have landed, and they load nothing while the tile's epilogue runs. This kernel computes
the same bits with a different schedule:

- one CTA per SM stays resident and claims tiles from a shared counter;
- the producers never stop for a K step's copies: the stage is handed over when they
  land (``cp.async.mbarrier.arrive``), so both stages can be loading at once;
- the producers go straight on to the next tile while the 256 consumers alone run the
  epilogue of the last one.

Two row buffers alternate by tile. A producer reaches tile i only after all 40 stages of
tile i - 1 were granted, so every consumer has started i - 1 and is done with i - 2,
whose buffer tile i overwrites.

Two stages take 90 of the 99 KiB of shared memory a block may have; three do not fit.
"""

import tilelang
import tilelang.language as T

from spark_ds41.tilelang.gemm import SF_BLOCK, scale_words
from spark_ds41.tilelang.moe import (
    _FUSED_SWIGLU_EPILOGUE_HEADER,
    _ONEBIT_SCALE_DECODE_HEADER,
    _W2_L2_TICKET_HEADER,
    _WS_GATE_UP_PASS_CONFIGS,
    FP4_TMA_K,
)
from spark_ds41.tilelang.vocab import SHARED_MEMORY

PRODUCERS, CONSUMERS = 128, 256


@tilelang.jit(
    pass_configs={
        **_WS_GATE_UP_PASS_CONFIGS,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 3,
    },
)
def gate_up_pipeline(
    N: int,
    K: int,
    topk: int = 6,
    num_sms: int = 48,
    num_stages: int = 2,
    swiglu_limit: float | None = None,
    prod_regs: int = 40,
    cons_regs: int = 232,
):
    block_M, block_N, block_K, slab_N = 96, 384, FP4_TMA_K, 128
    half_M = block_M // 2
    slabs, n_slabs, n_blocks = block_N // slab_N, N // slab_N, N // block_N
    stages, k_blocks = num_stages, K // block_K
    assert N % block_N == 0 and K % block_K == 0
    # Every barrier completes an even number of phases a tile, so parities restart
    # with each tile and need no running count.
    assert stages >= 2 and k_blocks % stages == 0 and (k_blocks // stages) % 2 == 0
    assert PRODUCERS * prod_regs + CONSUMERS * cons_regs <= 65536 - 1024
    sf_words = scale_words(K)
    inter = N // 2
    hsf_width = 4 * scale_words(inter)
    has_limit = "true" if swiglu_limit is not None else "false"
    limit_val = float(swiglu_limit) if swiglu_limit is not None else 0.0
    seg_per_row = block_K // 16
    a_copies = block_M * seg_per_row // PRODUCERS
    half_copies = half_M * seg_per_row // PRODUCERS
    row_step = CONSUMERS // 64  # the epilogue takes two warps a row
    c_stride = slab_N + 8
    shared_bytes = (
        stages * (block_M * block_K + block_N * block_K // 2 + 4 * (block_M + block_N))
        + 2 * half_M * c_stride
        + 2 * (8 * block_M + 4)
    )
    assert shared_bytes + 2048 <= SHARED_MEMORY, f"{stages} stages need {shared_bytes} B"
    epilogue = (
        f"__tl_fused_swiglu_epilogue_smem_w<{half_M}, {row_step}, {has_limit}, {c_stride}>"
    )
    a_rows, tiles, num_experts, num_exc = T.dynamic(
        "a_rows, tiles, num_experts, num_exc"
    )
    total_k_tiles = num_experts * n_slabs * k_blocks

    @T.prim_func
    def gate_up_pipeline_96(
        A: T.Tensor((a_rows, K), T.float8_e4m3fn),
        SFA: T.Tensor((a_rows, sf_words), T.uint32),
        B: T.Tensor((total_k_tiles, slab_N, block_K), T.float4_e2m1fn),
        SFB1: T.Tensor((total_k_tiles, slab_N // 2), T.uint8),
        ExcPtr: T.Tensor((total_k_tiles + 1,), T.int32),
        ExcData: T.Tensor((num_exc,), T.uint32),
        SFBase: T.Tensor((num_experts, N), T.uint8),
        Order: T.Tensor((tiles * block_M,), T.int32),
        TileExpert: T.Tensor((tiles,), T.int32),
        Weights: T.Tensor((tiles * block_M,), T.float32),
        C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
        C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
        NumTiles: T.Tensor((1,), T.int32),
        WorkCtr: T.Tensor((1,), T.uint32),
    ):
        with T.Kernel(num_sms, threads=PRODUCERS + CONSUMERS) as (sm_id,):
            T.import_source(
                _FUSED_SWIGLU_EPILOGUE_HEADER
                + "\n"
                + _ONEBIT_SCALE_DECODE_HEADER
                + "\n"
                + _W2_L2_TICKET_HEADER
            )
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((stages, block_N, block_K), T.float4_e2m1fn)
            C_shared = T.alloc_shared((half_M, c_stride), T.bfloat16)
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            rows_shared = T.alloc_shared((2, block_M), T.int32)
            w_shared = T.alloc_shared((2, block_M), T.float32)
            job_shared = T.alloc_shared((2,), T.int32)
            tx = T.get_thread_binding()
            num_jobs = NumTiles[0] * n_blocks

            with T.sblock("pipeline"):
                # Two arrivals a producer: its copies have landed; its stores are visible.
                full = T.alloc_barrier([2 * PRODUCERS] * stages)
                empty = T.alloc_barrier([CONSUMERS] * stages)
                prod_bar = T.alloc_barrier([PRODUCERS])
                cons_bar = T.alloc_barrier([CONSUMERS])
                buf = T.alloc_var(T.int32)
                done = T.alloc_var(T.int32)
                buf = 0
                done = 0

                if tx >= CONSUMERS:
                    T.set_max_nreg(prod_regs, 0)
                    ptx = tx - CONSUMERS
                    pwid = ptx // 32
                    plane = ptx % 32
                    a_row = T.alloc_local((a_copies,), T.int32)
                    sfa_r = T.alloc_var(T.int32)
                    base4 = T.alloc_var(T.uint32)
                    slab_tile_base = T.alloc_var(T.int32)
                    same_next = T.alloc_var(T.int32)
                    started = T.alloc_var(T.int32)
                    started = 0
                    while done == 0:
                        if ptx == 0:
                            job_shared[buf] = T.cast(
                                T.call_extern(
                                    "uint32",
                                    "tl_w2_atomic_inc_u32",
                                    T.address_of(WorkCtr[0]),
                                ),
                                T.int32,
                            )
                        T.barrier_arrive(prod_bar[0])
                        T.barrier_wait(prod_bar[0], 0)
                        job = job_shared[buf]
                        if job >= num_jobs:
                            # No tile left: hand the consumers the claim alone.
                            if started != 0:
                                T.barrier_wait(empty[0], 1)
                            T.barrier_arrive(full[0])
                            T.barrier_arrive(full[0])
                            done = 1
                        else:
                            t = job // n_blocks
                            bx = job % n_blocks
                            expert = T.max(TileExpert[t], 0)
                            if ptx < block_M:
                                route = Order[t * block_M + ptx]
                                rows_shared[buf, ptx] = T.if_then_else(
                                    route >= 0, route // topk, -1
                                )
                                w_shared[buf, ptx] = Weights[t * block_M + ptx]
                            T.barrier_arrive(prod_bar[0])
                            T.barrier_wait(prod_bar[0], 1)

                            is_half = T.if_then_else(rows_shared[buf, half_M] < 0, 1, 0)
                            for c in T.unroll(a_copies):
                                a_row[c] = rows_shared[buf, (c * PRODUCERS + ptx) // 8]
                            sfa_r = rows_shared[buf, T.min(ptx, block_M - 1)]
                            same_next = 0
                            if (a_rows > (56 * 1024 * 1024) // K) & ((t + 1) < tiles):
                                if TileExpert[t + 1] == TileExpert[t]:
                                    same_next = 1
                            base4 = T.uint32(0)
                            slab_tile_base = 0
                            if (pwid >= 1) & (pwid <= slabs):
                                q_own = pwid - 1
                                base4 = T.call_extern(
                                    "uint32",
                                    "tl_load_base4_u32",
                                    T.address_of(
                                        SFBase[expert, bx * block_N + q_own * slab_N]
                                    ),
                                    plane,
                                )
                                slab_tile_base = (
                                    expert * n_slabs + bx * slabs + q_own
                                ) * k_blocks

                            for ko in T.serial(k_blocks):
                                s = ko % stages
                                if (ko >= stages) | (started != 0):
                                    T.barrier_wait(empty[s], ((ko // stages) & 1) ^ 1)
                                if ptx < 32:
                                    if same_next != 0:
                                        for q in T.unroll(slabs):
                                            tile_b = (
                                                expert * n_slabs + bx * slabs + q
                                            ) * k_blocks + ko
                                            T.tma_copy(
                                                B[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                                B_shared[
                                                    s : s + 1,
                                                    q * slab_N : (q + 1) * slab_N,
                                                    0:block_K,
                                                ],
                                                barrier=full[s],
                                            )
                                    else:
                                        for q in T.unroll(slabs):
                                            tile_b = (
                                                expert * n_slabs + bx * slabs + q
                                            ) * k_blocks + ko
                                            T.tma_copy(
                                                B[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                                B_shared[
                                                    s : s + 1,
                                                    q * slab_N : (q + 1) * slab_N,
                                                    0:block_K,
                                                ],
                                                barrier=full[s],
                                                eviction_policy="evict_first",
                                            )
                                for c in T.unroll(a_copies):
                                    if (c < half_copies) | (is_half == 0):
                                        seg = c * PRODUCERS + ptx
                                        T.ptx_cp_async(
                                            T.access_ptr(
                                                A_shared[s, seg // 8, (seg % 8) * 16],
                                                "w",
                                                16,
                                            ),
                                            T.access_ptr(
                                                A[
                                                    T.max(a_row[c], 0),
                                                    ko * block_K + (seg % 8) * 16,
                                                ],
                                                "r",
                                                16,
                                            ),
                                            16,
                                            T.if_then_else(a_row[c] >= 0, 16, 0),
                                        )
                                T.cp_async_barrier_noinc(full[s])
                                if ptx < block_M:
                                    SFA_shared[s, ptx, 0] = T.if_then_else(
                                        sfa_r >= 0, SFA[T.max(sfa_r, 0), ko], T.uint32(0)
                                    )
                                if (pwid >= 1) & (pwid <= slabs):
                                    T.call_extern(
                                        "handle",
                                        "tl_decode_1bit_ws_lean",
                                        T.address_of(SFB1[slab_tile_base + ko, 0]),
                                        T.address_of(
                                            SFB_shared[s, (pwid - 1) * slab_N, 0]
                                        ),
                                        base4,
                                        T.address_of(ExcPtr[slab_tile_base + ko]),
                                        T.address_of(ExcData[0]),
                                        plane,
                                    )
                                # Publishes the scale words, which plain stores wrote.
                                T.barrier_arrive(full[s])
                            started = 1
                            buf = buf ^ 1
                else:
                    T.set_max_nreg(cons_regs, 1)
                    while done == 0:
                        T.barrier_wait(full[0], 0)
                        job = job_shared[buf]
                        if job >= num_jobs:
                            done = 1
                        else:
                            t = job // n_blocks
                            bx = job % n_blocks
                            if rows_shared[buf, half_M] < 0:
                                C_half = T.alloc_fragment((half_M, block_N), T.float32)
                                T.clear(C_half)
                                for ko in T.serial(k_blocks):
                                    s = ko % stages
                                    T.barrier_wait(full[s], (ko // stages) & 1)
                                    T.mma_gemm_blockscaled(
                                        A_shared[s, 0:half_M, :],
                                        B_shared[s, :, :],
                                        C_half,
                                        SFA_shared[s, 0:half_M, :],
                                        SFB_shared[s, :, :],
                                        transpose_B=True,
                                        k_start=0,
                                        sf_a_granularity_k=SF_BLOCK,
                                        sf_b_granularity_k=SF_BLOCK,
                                    )
                                    T.barrier_arrive(empty[s])
                                for q in T.unroll(slabs):
                                    for i, j in T.Parallel(half_M, block_N):
                                        if (
                                            (rows_shared[buf, i] >= 0)
                                            & (j >= q * slab_N)
                                            & (j < (q + 1) * slab_N)
                                        ):
                                            C_shared[i, j - q * slab_N] = T.cast(
                                                C_half[i, j], T.bfloat16
                                            )
                                    T.barrier_arrive(cons_bar[0])
                                    T.barrier_wait(cons_bar[0], 0)
                                    T.call_extern(
                                        "handle",
                                        epilogue,
                                        T.address_of(C_shared[0, 0]),
                                        T.address_of(rows_shared[buf, 0]),
                                        T.address_of(w_shared[buf, 0]),
                                        T.address_of(C[0, 0]),
                                        T.address_of(C_sf[0, 0]),
                                        t * 2,
                                        bx * slabs + q,
                                        inter,
                                        hsf_width,
                                        T.float32(limit_val),
                                    )
                                    T.barrier_arrive(cons_bar[0])
                                    T.barrier_wait(cons_bar[0], 1)
                            else:
                                C_local = T.alloc_fragment((block_M, block_N), T.float32)
                                T.clear(C_local)
                                for ko in T.serial(k_blocks):
                                    s = ko % stages
                                    T.barrier_wait(full[s], (ko // stages) & 1)
                                    T.mma_gemm_blockscaled(
                                        A_shared[s, :, :],
                                        B_shared[s, :, :],
                                        C_local,
                                        SFA_shared[s, :, :],
                                        SFB_shared[s, :, :],
                                        transpose_B=True,
                                        k_start=0,
                                        sf_a_granularity_k=SF_BLOCK,
                                        sf_b_granularity_k=SF_BLOCK,
                                    )
                                    T.barrier_arrive(empty[s])
                                for q in T.unroll(slabs):
                                    for ch in T.unroll(2):
                                        for i, j in T.Parallel(block_M, block_N):
                                            if (
                                                (i >= ch * half_M)
                                                & (i < (ch + 1) * half_M)
                                                & (rows_shared[buf, i] >= 0)
                                                & (j >= q * slab_N)
                                                & (j < (q + 1) * slab_N)
                                            ):
                                                C_shared[
                                                    i - ch * half_M, j - q * slab_N
                                                ] = T.cast(C_local[i, j], T.bfloat16)
                                        T.barrier_arrive(cons_bar[0])
                                        T.barrier_wait(cons_bar[0], 0)
                                        T.call_extern(
                                            "handle",
                                            epilogue,
                                            T.address_of(C_shared[0, 0]),
                                            T.address_of(rows_shared[buf, ch * half_M]),
                                            T.address_of(w_shared[buf, ch * half_M]),
                                            T.address_of(C[0, 0]),
                                            T.address_of(C_sf[0, 0]),
                                            t * 2 + ch,
                                            bx * slabs + q,
                                            inter,
                                            hsf_width,
                                            T.float32(limit_val),
                                        )
                                        T.barrier_arrive(cons_bar[0])
                                        T.barrier_wait(cons_bar[0], 1)
                            buf = buf ^ 1

    return gate_up_pipeline_96
