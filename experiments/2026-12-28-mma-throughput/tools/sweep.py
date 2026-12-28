"""usage: sweep.py SERVED.json...   The changed projection kernels of served shapes at several row counts of their tile.

SERVED.json holds the configurations of a shape with their compile calls (served.py). Each kernel is made by that call and launched on random
activations and weights of its shapes: decode tiles with one row more than the next smaller tile serves, in the middle and full; tiles that
serve taller calls (evict_first=False) with 65 to 128 rows; prefill tiles with 1,024 and 4,096 rows. Runs under mma_pairs.py, which times and compares both builds: see sweep.sh."""
import hashlib, inspect, json, os, sys

import mma_pairs  # noqa: F401
import tilelang.language as T
import torch
from spark_ds41.tilelang import gemm

BELOW = {16: 0, 32: 16, 48: 32, 64: 48, 96: 64, 128: 96}
DTYPES = {"dtype": lambda n: getattr(T, {"bfloat": "bfloat16"}.get(n, n))} | {n: getattr(T, n) for n in ("bfloat16", "float32")}
ONLY = set(os.environ.get("SWEEP_ONLY", "").split())  # these configurations alone, at more row counts
served = {}
for path in sys.argv[1:]:
    served |= {r["config"]: r for r in json.load(open(path)) if r["changed"]}
gen = torch.Generator("cuda").manual_seed(0)
normal = lambda *shape: torch.randn(shape, generator=gen, device="cuda")
fp8 = lambda *shape: normal(*shape).to(torch.float8_e4m3fn)
scales = lambda *shape: torch.randint(0x7C, 0x80, (*shape, 4), dtype=torch.uint8, generator=gen, device="cuda").view(torch.uint32).squeeze(-1)
empty = lambda dtype, *shape: torch.zeros(shape, dtype=dtype, device="cuda")


def arguments(function, args, kw, signature):
    """rows -> the launch's arguments, or None for a kernel this sweep does not know."""
    get = lambda name: signature.arguments[name]
    n, k = args[:2]
    groups, words = signature.arguments.get("groups", 1), k // 128 + (k % 128 > 0)
    out = {str(T.float32): torch.float32}.get(str(signature.arguments.get("out_dtype")), torch.bfloat16)
    if function in ("mxfp8_gemm", "mxfp8_gemm_decode", "mxfp8_gemm_prefill_wide", "mxfp8_gemm_partials"):
        contiguous = signature.arguments.get("tile_contiguous")
        weight, sfb = fp8(*((groups * n * k // 128, 128) if contiguous else (groups * n, k))), scales(groups * n // 32, words)

        def launch(rows):
            pad = -(-rows // 64) * 64 if signature.arguments.get("padded_rows") or function == "mxfp8_gemm_partials" else rows
            result = empty(torch.float32, get("shards"), rows, n) if function == "mxfp8_gemm_partials" else empty(out, rows, groups * n)
            return fp8(pad, groups * k), weight, scales(pad, groups * words), sfb, result
        return launch
    if function.startswith("mxfp8_grouped"):
        contiguous = signature.arguments.get("tile_contiguous")
        weight, sfb = fp8(*((groups * n * k // 128, 128) if contiguous else (groups * n, k))), scales(groups * n // 32, words)

        def launch(rows):
            results = (empty(torch.float32, get("shards"), rows, groups * n),) if function == "mxfp8_grouped_partials" else (
                empty(torch.float8_e4m3fn, rows, groups * n), empty(torch.uint8, rows, groups * n // 32))
            return fp8(rows, groups * k), scales(rows, groups * words), weight, sfb, *results
        return launch
    if function in ("bf16_gemm", "bf16_gemm_decode", "bf16_gemm_two"):
        two = function == "bf16_gemm_two"
        weight = normal((1 + two) * n, k).bfloat16()
        return lambda rows: (normal(rows, k).bfloat16(), weight, *(empty(out, rows, n) for _ in range(1 + two)))


VARIANTS = {"bf16_gemm": ("bf16_gemm", "bf16_gemm_decode"), "mxfp8_grouped_cast": ("mxfp8_grouped_cast", "mxfp8_grouped_cast_tall")}  # one function, other compile settings


def original(maker):
    made = getattr(maker, "func", maker)
    return getattr(made, "orig_func", None) or getattr(made, "func", made)


if ONLY:
    served = {c: r for c, r in served.items() if c in ONLY}
print(len(served), "changed configurations")
for config, row in sorted(served.items(), key=lambda x: x[1]["call"]):
    call = row["call"]
    function = call.split("(", 1)[0].rsplit(".", 1)[-1].lstrip("_")
    try:
        args, kw = eval("(" + call.split("(", 1)[1], dict(DTYPES))
        makers = [getattr(gemm, name) for name in VARIANTS.get(function, (function,)) if hasattr(gemm, name)]
        if not makers:
            continue
        kw = dict(kw)
        signature = inspect.signature(original(makers[0])).bind(*args, **kw)
        signature.apply_defaults()
        launch = arguments(function, args, kw, signature)
        if launch is None:
            print(config, "not in the sweep:", call[:100])
            continue
        kernel = next((k for k in (maker(*args, **kw) for maker in makers) if hashlib.sha256(k.kernel_source.encode()).hexdigest()[:12] == config), None)
        if kernel is None:
            print(config, "made another source:", call[:140])
            continue
        tile = signature.arguments["block_M"]
        decode = "decode" in function or "partials" in function or function == "bf16_gemm_two"
        grid = [BELOW[tile] + 1, (BELOW[tile] + tile) // 2, tile] if decode and tile in BELOW else [1024, 4096]
        if signature.arguments.get("evict_first") is False and tile == 64:  # serves the rows above its own height (repeated_tiles)
            grid = [65, 72, 80, 96, 112, 128]
        elif ONLY and len(grid) == 3:
            grid = sorted({1, 2, 4, 6, 8, 12, 16} if tile == 16 else {BELOW[tile] + 1, *(tile - step * (tile - BELOW[tile]) // 6 for step in range(6))})
        elif ONLY:
            grid = [64, 128, 512, 1024, 2048, 4096]
        elif grid[0] == 1:
            grid = [1, 6, 16]
        for rows in grid:
            kernel(*launch(rows))
        torch.cuda.empty_cache()
        print(config, "ok", grid, call[:140], flush=True)
    except Exception as error:
        print(config, "FAILED", type(error).__name__, str(error)[:200], call[:160], flush=True)
