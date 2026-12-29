"""Which tile each row count of the 8-bit projections gets on one to four Sparks, and whether that tile has an entry of its own.

    which_tile.py PATH/tilelang/gemm.py

Runs the package's own tables and choice functions (no GPU, no import of the package). `default` marks a tile that no sweep chose for this size:
the size is missing from the table, so the general tile serves it.
"""
import ast, sys, types

WANTED = {"DECODE_ROWS", "DECODE_TILE_ROWS", "TILE_CONTIGUOUS_FP8", "DECODE_FP8_CONFIGS", "PREFILL_FP8_CONFIGS", "WIDE_DECODE", "SPLIT_FP8", "SPLIT_DECODE_ROWS",
          "pick_block_K", "decode_tile_rows", "repeated_tiles", "fp8_decode_config", "fp8_prefill_config", "default_config"}
tree = ast.parse(open(sys.argv[1]).read())
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in WANTED)
        or (isinstance(n, (ast.Assign, ast.AnnAssign)) and any(isinstance(t, ast.Name) and t.id in WANTED for t in (n.targets if isinstance(n, ast.Assign) else [n.target])))]
space = {"torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))}
exec(compile(ast.Module(body=keep, type_ignores=[]), "tables", "exec"), space)
g = types.SimpleNamespace(**space)

# rows and columns of each projection by number of Sparks: hidden 5120, 64 heads of 512, shared experts' width 2304
SIZES = {
    "query": {1: (32768, 1280), 2: (16384, 1280), 3: (12288, 1280), 4: (8192, 1280)},
    "attention output": {1: (5120, 8192), 2: (5120, 4096), 3: (5120, 3072), 4: (5120, 2048)},
    "shared gate/up": {1: (4608, 5120), 2: (2304, 5120), 3: (1536, 5120), 4: (1152, 5120)},
    "shared down": {1: (5120, 2304), 2: (5120, 1152), 3: (5120, 768), 4: (5120, 576)},
    "query A and values": {n: (1792, 5120) for n in (1, 2, 3, 4)},
    "index query": {n: (4096, 1280) for n in (1, 2, 3, 4)},
    "drafter's main": {1: (5120, 15360), 2: (2560, 15360), 3: (1728, 15360), 4: (1280, 15360)},
    "engram": {1: (25600, 6144), 2: (12800, 6144), 4: (6400, 6144)},
}
LADDER = (6, 24, 40, 60, 80, 120, 200)
short = lambda c: f"{c['block_M']}x{c['block_N']}x{c['block_K']} s{c['num_stages']}" + (f" t{c['threads']}" if c.get("threads", 128) != 128 else "") + (f" sw{c['swizzle_panel']}" if c.get("swizzle_panel") else "")
print(f"{'projection':19s} Sparks {'size':>12s}  " + "".join(f"{'to ' + str(r) if r < 200 else 'above':28s}" for r in (16, 32, 48, 64, 96, 128, 200)))
for name, sizes in SIZES.items():
    for sparks, (n, k) in sizes.items():
        wide = g.WIDE_DECODE.get((n, k), {})
        cells = []
        for rows in LADDER:
            if rows <= max(wide, default=g.DECODE_ROWS):
                tile = g.decode_tile_rows(rows, wide)
                own = tile in g.DECODE_FP8_CONFIGS.get((n, k), {})
                cells.append(short(g.fp8_decode_config(n, k, tile)) + ("" if own else " default"))
            else:
                wide_tile = (n, k) not in g.TILE_CONTIGUOUS_FP8 and n % 256 == 0 and ((k == 1536 and n >= 3072) or (k in (1280, 2048) and n >= 2048))
                narrow = (n, k) not in g.TILE_CONTIGUOUS_FP8 and n >= 4096 and k <= 1024 and k % 64 == 0
                cells.append("prefill, wide kernel" if wide_tile or narrow else "P " + short(g.fp8_prefill_config(n, k)) + ("" if (n, k) in g.PREFILL_FP8_CONFIGS else " default"))
        print(f"{name:19s} {sparks:6d} {n:6d}x{k:<5d}  " + "".join(f"{c:28s}" for c in cells))
