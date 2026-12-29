# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels compiled for matrix-multiply throughput.

``mma_throughput()`` puts PTX's ``.pragma "mma_throughput";`` into a kernel (PTX ISA 12.5, from PTX 9.3). The assembler then unrolls, orders and
allocates registers for the matrix-multiply unit. The results are the same bytes, but the kernel can also get slower: a few more registers can
cost a block on every SM. So it is only in kernels that timing showed faster with it (experiments/2026-12-28-mma-throughput).

Call it at the kernel's outermost scope, where the directive counts for the whole kernel, and add ``MMA_THROUGHPUT_HEADER`` to the source the
kernel imports (TileLang takes one imported source a kernel). Both are part of the kernel's IR, so TileLang's cache tells a kernel with the
directive from one without.

Most makers serve many tiles, and the directive helps some of them and slows others. ``THROUGHPUT_GEMM`` and its siblings list the tiles that
gained, with every setting that was timed: a tile whose settings change is no longer listed and goes without the directive until it is timed
again. Kernels that post to the network themselves were not timed and never have it.
"""

import tilelang.language as T

MMA_THROUGHPUT_HEADER = r"""
__device__ __forceinline__ void __tl_mma_throughput() {
  asm volatile(".pragma \"mma_throughput\";");
}
"""


# mxfp8_gemm_decode: (N, K, block_M, block_N, block_K, num_stages, threads, evict_first, tile_contiguous)
THROUGHPUT_GEMM = frozenset(
    {
        (448, 5120, 16, 32, 512, 4, 128, True, False),
        (448, 5120, 32, 32, 256, 4, 128, True, False),
        (448, 5120, 48, 32, 256, 4, 128, True, False),
        (448, 5120, 64, 32, 256, 4, 128, True, False),
        (1152, 5120, 48, 64, 256, 2, 128, True, True),
        (1792, 5120, 16, 64, 256, 2, 128, True, False),
        (1792, 5120, 32, 64, 256, 3, 128, True, False),
        (1792, 5120, 48, 64, 256, 3, 128, True, False),
        (1792, 5120, 64, 64, 256, 2, 128, True, False),
        (5120, 2048, 96, 64, 128, 2, 128, True, True),
        (5120, 2048, 128, 128, 128, 2, 256, True, True),
        (8192, 1280, 64, 128, 128, 2, 128, True, True),
    }
)
# mxfp8_gemm_partials: (N, K, shards, block_M, block_N, block_K, num_stages, threads)
THROUGHPUT_PARTIALS = frozenset({(1536, 5120, 5, 16, 32, 256, 3, 128)})
# mxfp8_grouped_cast_decode: (N, K, groups, block_M, block_N, block_K, num_stages, threads, shards, tile_contiguous)
THROUGHPUT_GROUPED_CAST = frozenset(
    {
        (1024, 4096, 2, 64, 64, 128, 2, 128, 4, True),
        (1024, 4096, 2, 96, 64, 128, 2, 128, 4, True),
        (1024, 4096, 8, 96, 64, 128, 2, 128, 4, True),
    }
)
# mxfp8_gemm_prefill_wide: (N, K, block_M, block_N, block_K, num_stages, threads, m_tiles_per_cta, swap_grid)
THROUGHPUT_PREFILL_WIDE = frozenset({(32768, 1280, 128, 128, 128, 2, 256, 1, True)})
# sparse_mla_fwd_v41, besides every kernel of 64 heads with the four-word Q/K path (at 32 heads
# that path is 2 to 3% slower with the directive):
# (heads, swa_width, idx_width, idx_page_size, schedule, block_H, threads, compact_smem)
THROUGHPUT_SPARSE_MLA = frozenset(
    {
        (16, 128, 0, 256, "decode", 16, 128, True),
        (16, 128, 0, 256, "extend", 16, 128, False),
        (16, 192, 0, 256, "decode", 16, 128, True),
        (24, 192, 0, 256, "decode", 32, 256, False),
        (24, 192, 0, 256, "extend", 32, 256, False),
        (32, 192, 0, 256, "decode", 16, 128, True),
        (32, 192, 0, 256, "decode", 32, 256, False),
        (64, 128, 0, 256, "decode", 16, 128, True),
        (64, 128, 0, 256, "decode", 32, 256, False),
        (64, 192, 0, 256, "decode", 16, 128, True),
        (64, 192, 0, 256, "decode", 32, 256, False),
        (64, 192, 0, 256, "extend", 32, 256, False),
    }
)
# _grouped_fp8_fp4_gemm in strips: (N, K, block_M, block_N, strip_N, num_stages, threads)
THROUGHPUT_STRIPS = frozenset(
    {(5120, 576, 96, 256, 1280, 2, 256), (5120, 768, 96, 256, 1280, 2, 256)}
)


@T.macro
def mma_throughput():
    T.call_extern("handle", "__tl_mma_throughput")
