"""Which attention kernel each row count gets on one to four Sparks. `which_route.py PATH/tilelang/sparse_mla.py` (runs the package's own function, no GPU)"""
import ast, sys, types

source = open(sys.argv[1]).read()
tree = ast.parse(source)
plan = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SparseMlaV41Plan")
keep = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("SEGMENT_CHUNKS", "DECODE_MAX_WAVES", "HEAD_DIM") for t in n.targets)]
routes = next(n for n in plan.body if isinstance(n, ast.FunctionDef) and n.name == "routes")
routes.decorator_list, routes.returns = [], None
cdiv = lambda a, b: -(-a // b)
space = {"torch": types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_properties=lambda d: types.SimpleNamespace(multi_processor_count=48))),
         "tilelang": types.SimpleNamespace(cdiv=cdiv), "SimpleNamespace": types.SimpleNamespace, "prepare": types.SimpleNamespace(call=lambda f, *a, **k: (a, k)),
         "sparse_mla_fwd_v41": None, "SWA_RECORD_BYTES": 576, "IDX_RECORD_BYTES": 576}
exec(compile(ast.Module(body=[*keep, routes], type_ignores=[]), "routes", "exec"), space)
for sparks, heads in ((1, 64), (2, 32), (3, 24), (4, 16)):
    for width in (512, 1024, 2048, 4096):
        r = space["routes"](heads, 128, width, 128, swa_page_size=128, max_rows=4096, emit_mxfp8=True)
        blocks = {name: cdiv(heads, call[1]["block_H"]) for name, call in r.kernels.items()}
        print(f"{sparks} Sparks, {heads} heads, {width} indexed: {r.segments} segments; split to {r.split_max_rows}, decode to {r.decode_max_rows}, compact to {r.extend_compact_max_rows}, "
              f"extend above; blocks a row: " + ", ".join(f"{n} {b * (r.segments if n in ('split', 'decode') else 1)}" for n, b in blocks.items()))
