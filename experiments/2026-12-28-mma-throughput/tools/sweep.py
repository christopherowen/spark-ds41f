"""usage: sweep.py CONFIGS.txt PAIRS_DIR...   Decode projections (gemm_mxfp8, gemm_mxfp8_grouped_cast) at every few row counts of their tile.

Takes each configuration's call from earlier results and launches it on random activations and weights with rows from just above the next
smaller tile to a full one. Runs under mma_pairs.py, which times and compares both builds: run with tests.sh-like settings, see sweep.sh."""
import glob, json, re, sys

import mma_pairs  # noqa: F401
import tilelang.language as T
import torch
from spark_ds41.tilelang import gemm

wanted = set(open(sys.argv[1]).read().split())
found = {}
for d in sys.argv[2:]:
    for path in glob.glob(f"{d}/**/pairs-*.json", recursive=True):
        run = json.load(open(path))
        shapes = {c["json_key"][1]: c["json_key"][2] for c in run["cases"]}
        for config, c in run["configs"].items():
            if config in wanted and config in shapes and re.match(r"_mxfp8_(gemm|grouped_cast)_decode\(", c.get("call") or ""):
                found[config] = (c["call"], shapes[config])
names = {"_mxfp8_gemm_decode": gemm.mxfp8_gemm_decode, "_mxfp8_grouped_cast_decode": gemm.mxfp8_grouped_cast_decode,
         "dtype": lambda name: {"float32": T.float32, "bfloat16": T.bfloat16, "bfloat": T.bfloat16}[name]}
gen = torch.Generator("cuda").manual_seed(0)
fp8 = lambda *shape: torch.randn(shape, generator=gen, device="cuda").to(torch.float8_e4m3fn)
scales = lambda *shape: torch.randint(0x7C, 0x80, (*shape, 4), dtype=torch.uint8, generator=gen, device="cuda").view(torch.uint32).squeeze(-1)
print(len(found), "configurations of", len(wanted))
for config, (call, shapes) in sorted(found.items(), key=lambda x: x[1]):
    try:
        kernel = eval(call, names)
        tile = int(re.search(r"block_M=(\d+)", call)[1])
        below = {16: 0, 32: 16, 48: 32, 64: 48, 96: 64, 128: 96}[tile]
        grid = [1, 2, 3, 4, 5, 6, 8, 12, 15, 16] if tile == 16 else [below + 1, below + (tile - below) // 4, (below + tile) // 2, tile - 4, tile - 1, tile]
        cast = "grouped_cast" in call
        a, words, b, sfb = (shapes[0], shapes[1], shapes[2], shapes[3]) if cast else (shapes[0], shapes[2], shapes[1], shapes[3])
        weight, weight_scales = fp8(*b), scales(*sfb)
        for rows in grid:
            pad = rows if cast else max(a[0], -(-rows // 64) * 64)
            x, sx = fp8(pad, a[1]), scales(pad, words[1])
            if cast:
                kernel(x, sx, weight, weight_scales, torch.zeros((rows, shapes[4][1]), dtype=torch.float8_e4m3fn, device="cuda"), torch.zeros((rows, shapes[5][1]), dtype=torch.uint8, device="cuda"))
            else:
                kernel(x, weight, sx, weight_scales, torch.zeros((rows, shapes[4][1]), dtype=torch.float32 if "float32" in call else torch.bfloat16, device="cuda"))
        print(config, "ok", call[:120], flush=True)
    except Exception as error:
        print(config, "FAILED", type(error).__name__, str(error)[:200], call[:160], flush=True)
