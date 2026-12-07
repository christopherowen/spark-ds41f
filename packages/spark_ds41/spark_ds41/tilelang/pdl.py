# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Programmatic dependent launch (PDL) along DeepSeek-V4.1's decode chain.

A decode step is one chain of about 1,850 small kernels in CUDA graphs; at one
stream the graph-internal launch gaps on its critical path (median 0.5 us) are
3.5% of the step. With PDL a kernel is launched while the kernel before it on
its stream still runs, so its launch and CTA start-up overlap that kernel's
tail instead of following its completion.

A kernel on the chain begins with ``chain()``:

- ``T.pdl_sync()`` (``griddepcontrol.wait``) before anything else: the kernel
  reads and writes no global memory until every kernel it depends on has
  completed and its writes are visible, so the arithmetic, the inputs it sees
  and the order of its stores are those of a serialized launch, to the bit.
  TileLang then launches the kernel with programmatic stream serialization,
  which CUDA graph capture keeps as a programmatic edge.
- ``T.pdl_trigger()`` (``griddepcontrol.launch_dependents``) once every CTA has
  passed the wait: the next kernel may launch now, and its CTAs wait in turn.
  At most two kernels of the chain are resident at once, the running one and
  the next, so waiting CTAs never pile up ahead of the work they wait for.

A kernel that does not begin with ``chain()`` launches as before, after its
predecessor completes; one that does, after a kernel that does not, starts as
that kernel's CTAs exit. Kernels compiled with warp specialization do not use
it: their producer warps' TMA loads would have to follow the wait too.

The routed experts' grouped GEMMs fill every SM for most of a layer's MoE time,
and the shared expert's SwiGLU, cast and down GEMM on the aux stream run in the
SM slots their last CTAs free. Triggered at the start, the gate/up GEMM lets
the routed SwiGLU's CTAs launch into those slots and wait there. The routed down
GEMM, launched early in turn, then holds every SM, and the shared down GEMM
runs only after it. That keeps the shared weights' DRAM traffic out of the
gate/up GEMM's last wave: at 2 to 6 rows the routed chain gains more than the
shared down GEMM costs at the end. Once the gate/up grouped GEMM reaches
``moe.LATE_TRIGGER_WAVES`` worst-case SM waves (``moe.late_trigger_rows``: 8
rows on TP3 target, 11 on TP4, 16 on TP6 or TP3 drafter on 20-SM GB10), the
shared down GEMM after the routed one costs more than early trigger saves, and
fused gate/up SwiGLU with late trigger wins under multi-layer cold-L2. From
``plan.late_trigger_rows`` rows the grouped GEMMs therefore begin with
``wait()`` and call ``trigger()`` after their K loop: the kernel after them
launches near their end, and the shared expert runs beside the gate/up GEMM's
tail, as without PDL.

TileKernels' kernels on the chain (``per_token_cast``, ``norm_forward``,
``moe_topk_gate_forward`` here) use DeepSeek's own PDL switch, set only for the
call: these place the wait first and the trigger after their stores. The switch
stays off for every other TileKernels kernel. Some read an input before their
wait (the mHC post its mixes, RoPE its positions), which is safe only where the
kernel launched just before them did not write it.
"""

import contextlib

import tilelang.language as T


@T.macro
def chain():
    T.pdl_sync()
    T.pdl_trigger()


@T.macro
def wait():
    T.pdl_sync()


@T.macro
def trigger():
    T.pdl_trigger()


def per_token_cast(*args, **kwargs):
    """Native TileLang ``quant_common.per_token_cast``, chained."""
    from spark_ds41.tilelang.quant_common import (
        per_token_cast as _per_token_cast,
    )

    return _per_token_cast(*args, **kwargs, use_pdl=True)


def norm_forward(*args, **kwargs):
    """Native TileLang ``norm.norm_forward``, chained."""
    from spark_ds41.tilelang.norm import norm_forward as _norm_forward

    return _norm_forward(*args, **kwargs, use_pdl=True)


def norm_forward_and_per_token_cast(*args, **kwargs):
    """Native TileLang ``norm.norm_forward_and_per_token_cast``, chained."""
    from spark_ds41.tilelang.norm import (
        norm_forward_and_per_token_cast as _norm_forward_and_per_token_cast,
    )

    return _norm_forward_and_per_token_cast(*args, **kwargs, use_pdl=True)


def moe_topk_gate_forward(*args, **kwargs):
    """Native TileLang ``router.moe_topk_gate_forward``, chained."""
    from spark_ds41.tilelang.router import (
        moe_topk_gate_forward as _moe_topk_gate_forward,
    )

    return _moe_topk_gate_forward(*args, **kwargs, use_pdl=True)
