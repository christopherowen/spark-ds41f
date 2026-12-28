# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels compiled for matrix-multiply throughput.

``mma_throughput()`` puts PTX's ``.pragma "mma_throughput";`` into a kernel (PTX ISA 12.5, from PTX 9.3). The assembler then unrolls, orders and
allocates registers for the matrix-multiply unit. The results are the same bytes, but the kernel can also get slower: a few more registers can
cost a block on every SM. So it is only in kernels that timing showed faster with it (experiments/2026-12-28-mma-throughput).

Call it at the kernel's outermost scope, where the directive counts for the whole kernel. The call is part of the kernel's IR, so TileLang's
cache tells a kernel with it from one without.
"""

import tilelang.language as T

_HEADER = r"""
__device__ __forceinline__ void __tl_mma_throughput() {
  asm volatile(".pragma \"mma_throughput\";");
}
"""


@T.macro
def mma_throughput():
    T.import_source(_HEADER)
    T.call_extern("handle", "__tl_mma_throughput")
