"""One Spark's big 8-bit projections of a prompt: the served tile, four stages of 64 columns, and both with PTX's `mma_throughput`.   projections.py [query|output|shared_up|shared_down ...]

The first two run in pieces of 2,048 rows, the shared experts on a whole chunk. All arms write the same bytes. The directive is added to a copy of gemm.py that this script loads beside the package's.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

import ab
from base import fit, sources
from spark_ds41.tilelang import gemm, linear, prepare
from vllm.config import VllmConfig, set_current_vllm_config

D = "cuda"
SIZES = {"query": (32768, 1280, 2048), "output": (5120, 8192, 2048), "shared_up": (4608, 5120, 32816), "shared_down": (5120, 2304, 32816)}
HEADER = '''
_MMA = r"""
__device__ __forceinline__ void __tl_mma_throughput() {
  asm volatile(".pragma \\\\"mma_throughput\\\\";");
}
"""
'''.replace("\\\\", "\\")


def with_directive():
    text, folder = Path(gemm.__file__).read_text(), tempfile.mkdtemp()
    for old, new in (("import torch\n", "import torch\n" + HEADER),
                     ("            if prod_regs > 0:\n                T.annotate_producer_reg_dealloc(prod_regs)\n            if cons_regs > 0:\n                T.annotate_consumer_reg_alloc(cons_regs)\n            if pdl_chain:\n",
                      '            T.import_source(_MMA)\n            T.call_extern("handle", "__tl_mma_throughput")\n'
                      "            if prod_regs > 0:\n                T.annotate_producer_reg_dealloc(prod_regs)\n            if cons_regs > 0:\n                T.annotate_consumer_reg_alloc(cons_regs)\n            if pdl_chain:\n")):
        assert old in text, old
        text = text.replace(old, new, 1)  # the first is in _mxfp8_gemm; main() checks the kernels' sources
    path = Path(folder, "gemm_mma.py")
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("spark_ds41.tilelang.gemm_mma", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    ab.PAIRS = 4
    gen = torch.Generator(device=D).manual_seed(29)
    fp8 = lambda *shape: torch.randn(shape, generator=gen, device=D).to(torch.float8_e4m3fn)
    scales = lambda *shape: torch.randint(0x7C, 0x80, (*shape, 4), dtype=torch.uint8, generator=gen, device=D).view(torch.uint32).squeeze(-1)
    fast = with_directive()
    with set_current_vllm_config(VllmConfig()):
        for name in sys.argv[1:] or SIZES:
            n, k, rows = SIZES[name]
            make, args, options = linear._block32_kernels(n, k)["prefill"]
            assert make is gemm.mxfp8_gemm, (name, make)
            print(name, "served:", args, options, flush=True)
            four = lambda panel: {**options, "block_K": 64, "num_stages": 4, "swizzle_panel": panel}
            calls = {"served": (make, options), "k64_sw4": (make, four(4)), "k64_sw8": (make, four(8)), "served_mma": (fast.mxfp8_gemm, options), "k64_sw4_mma": (fast.mxfp8_gemm, four(4))}
            prepare.declare(lambda: [prepare.call(maker, *args, **o) for maker, o in calls.values()])  # compiled side by side
            kernels = {label: maker(*args, **o) for label, (maker, o) in calls.items()}
            assert all(("mma_throughput" in kernel.kernel_source) == label.endswith("mma") for label, kernel in kernels.items())
            print(sources(kernels), fit(kernels), flush=True)
            layout = (n * k // 128, 128) if options.get("tile_contiguous") else (n, k)
            words = gemm.scale_words(k)
            tensors = [fp8(rows, k), fp8(*layout), scales(rows, words), scales(n // 32, words), torch.empty((rows, n), dtype=torch.bfloat16, device=D)]
            sets = ab.copies(tensors, most=4)
            ab.compare({label: (lambda i, kernel=kernel: kernel(*sets[i])) for label, kernel in kernels.items()}, "served", lambda i: [sets[i][4]],
                       count=len(sets), states=("cold", "warm") if rows == 2048 else ("cold",), note=dict(projection=name, rows=rows, size=f"{n}x{k}"))
            del tensors, sets, kernels
            torch.cuda.empty_cache()


main()
