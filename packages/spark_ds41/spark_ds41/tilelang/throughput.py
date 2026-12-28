# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels compiled for matrix-multiply throughput.

``mma_throughput()`` puts PTX's ``.pragma "mma_throughput";`` into a kernel (PTX ISA 12.5, from PTX 9.3). The assembler then unrolls, orders and
allocates registers for the matrix-multiply unit. The results are the same bytes, but the kernel can also get slower: a few more registers can
cost a block on every SM. So it is only in kernels that timing showed faster with it (experiments/2026-12-28-mma-throughput).

Call it at the kernel's outermost scope, where the directive counts for the whole kernel, and add ``MMA_THROUGHPUT_HEADER`` to the source the
kernel imports (TileLang takes one imported source a kernel). Both are part of the kernel's IR, so TileLang's cache tells a kernel with the
directive from one without.
"""

import tilelang.language as T

MMA_THROUGHPUT_HEADER = r"""
__device__ __forceinline__ void __tl_mma_throughput() {
  asm volatile(".pragma \"mma_throughput\";");
}
"""


@T.macro
def mma_throughput():
    T.call_extern("handle", "__tl_mma_throughput")
