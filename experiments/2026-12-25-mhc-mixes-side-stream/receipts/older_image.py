"""Load the current package in an October image (TileLang 0.1.15, CUDA 13.0, torch 2.13).

Import this before `spark_ds41`. It stands in for names that image's vLLM and sparknet lack.
/b/anygrid.patch is experiments/2026-12-18-tilelang-prefill/sparknet/
0002-direct-rdma-staging-anygrid.patch, the source of the all-reduce functions the entry
kernels call. No peer sends anything here: the kernel tests write rows and flags by hand.

EXPORT=dir writes every kernel source the process compiles to dir/<sha256>.cu.
SUBST=dir takes a kernel's machine code from dir/<sha256>.cubin. The runs of 26 December
took what nvcc 13.5.79 made of the exported sources, with the evict-first hint put back.
The commands are in the README.
AUX=default leaves `aux_stream` at that image's default priority; otherwise it gets the
highest, as in the current tree.
"""

import hashlib
import importlib
import os
import re
import shutil
import subprocess
import sys

POPEN = subprocess.Popen


class Popen(POPEN):
    def __init__(self, cmd, *args, **kwargs):
        line = cmd if isinstance(cmd, str) else " ".join(map(str, cmd))
        source = re.search(r"(\S+\.cu)\b", line)
        output = re.search(r"-o (\S+\.cubin)", line)
        if "nvcc" in line and source and output and os.path.exists(source.group(1)):
            with open(source.group(1), "rb") as file:
                name = hashlib.sha256(file.read()).hexdigest()[:20]
            if folder := os.environ.get("EXPORT"):
                shutil.copy(source.group(1), f"{folder}/{name}.cu")
            if folder := os.environ.get("SUBST"):
                cmd = ["cp", f"{folder}/{name}.cubin", output.group(1)]
                kwargs.pop("shell", None)
        super().__init__(cmd, *args, **kwargs)


subprocess.Popen = Popen


def missing(name):
    if name == "retain_cuda_graph_capture_resource":
        return lambda *args, **kwargs: None  # the bench and the tests keep their buffers

    def stand_in(*args, **kwargs):
        raise RuntimeError(f"stand-in {name} called")

    return stand_in


def load(module):
    while True:
        try:
            return importlib.import_module(module)
        except ImportError as error:
            found = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", str(error))
            if not found:
                raise
            owner = importlib.import_module(found.group(2))
            setattr(owner, found.group(1), missing(found.group(1)))
            for name in [n for n in sys.modules if n.startswith("spark_ds41")]:
                del sys.modules[name]


mhc = load("spark_ds41.tilelang.mhc")
importlib.import_module("spark_ds41.tilelang.quant_common")  # changed below
# ptxas 13.0.88 encodes a hinted cp.async with registers nothing writes: leave the hint out.
mhc._MHC_CP_ASYNC_EF_HEADER = (
    '#include "tl_templates/cuda/copy.h"\n'
    + mhc._MHC_CP_ASYNC_EF_HEADER.replace(
        "global.L2::cache_hint [%0], [%1], 16, %2;", "global [%0], [%1], 16;"
    )
)

from sparknet.oneshot import _device  # noqa: E402

with open("/b/anygrid.patch") as file:
    PATCH = file.read().splitlines()


def added(signature):
    start = next(
        i for i, line in enumerate(PATCH)
        if line.startswith("+") and signature in line and "__device__" in line
    )
    end = PATCH.index("+}", start)
    return "\n".join(line[1:] for line in PATCH[start : end + 1])


EXTRA = """\
#define ROCE_REDUCE_GROUP 2
__device__ __forceinline__ void roce_fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ void roce_wait_device_eq(const void *word, roce_u32 seq, roce_byte *ctrl) {
    while (roce_ld_relaxed_gpu_u32(word) != seq) {}
    __threadfence();
}
__device__ __forceinline__ void roce_wait_flags(int tidx, const roce_byte *flags, roce_u32 seq, roce_byte *ctrl,
                                                roce_byte *trace_record, roce_u32 nbytes) {
    roce_wait_flags(tidx, flags, seq, ctrl, trace_record);
}
""" + "\n".join(
    added(name + "(")
    for name in (
        "roce_atomic_inc_relaxed_gpu_u32", "roce_atomic_inc_acq_rel_gpu_u32",
        "roce_wait_peers_anygrid", "roce_tail_anygrid", "roce_reduce_pack_bf16_to_ptr",
        "roce_reduce_pair_bf16_shfl8",
    )
)


def render(spec):
    source = _device.render_source(
        world_size=spec.world, rank=spec.rank, slots=spec.slots,
        flag_stride=spec.flag_stride, hca_count=spec.lanes, neighbor_lanes=spec.neighbor_lanes,
    )
    return f"{source}\n{EXTRA}\n"


mhc.render_direct_source = render
# This image's TileLang already defines the BF16x2 to FP8 helper the package adds.
for module in [m for n, m in list(sys.modules.items()) if n.startswith("spark_ds41")]:
    if hasattr(module, "IMPORT_BF16X2_FP8_CVT"):
        module.IMPORT_BF16X2_FP8_CVT = "\n// already in the image's template\n"

import torch  # noqa: E402
import vllm.utils.torch_utils as torch_utils  # noqa: E402

if os.environ.get("AUX") != "default":
    highest = torch.cuda.Stream.priority_range()[1]
    torch_utils._aux_stream = torch.cuda.Stream(priority=highest)
