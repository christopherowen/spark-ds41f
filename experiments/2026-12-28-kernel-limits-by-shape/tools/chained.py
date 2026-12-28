"""Kernels whose loops both read an input tensor and store to an output tensor (reads the source only; no GPU).

The compiler moves no load over a store that may be to the same address, nor over a barrier. So in `for step: x = IN[step]; OUT[step] = f(x)` every step
waits for the L2 before the next one asks. Reading all of a thread's share first costs registers and saves (steps - 1) waits.
`chained.py PACKAGE_DIR`: one line a loop: file, line, kernel, loop, tensors read, tensors stored.
"""
import ast, pathlib, sys


def names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def uses(node, tensors):
    """Tensors read and stored in `node`, also through helpers of the package that take them as arguments."""
    reads, stores, passed = set(), set(), set()
    for n in ast.walk(node):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in tensors:
            (stores if isinstance(n.ctx, ast.Store) else reads).add(n.value.id)
        elif isinstance(n, ast.Call):
            called = ast.unparse(n.func)
            whole = {a.id for a in [*n.args, *(k.value for k in n.keywords)] if isinstance(a, ast.Name) and a.id in tensors}
            if called.startswith("T.stg") and n.args:
                stores |= names(n.args[0]) & tensors
            elif called in ("T.copy", "T.async_copy") and len(n.args) == 2:
                a, b = (names(x) & tensors for x in n.args)
                reads |= a
                stores |= b
            elif whole:
                passed |= whole
    return reads, stores, passed


def main():
    for path in sorted(pathlib.Path(sys.argv[1]).glob("*.py")):
        for kernel in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(kernel, ast.FunctionDef) and any("prim_func" in ast.unparse(d) for d in kernel.decorator_list)):
                continue
            tensors = {a.arg for a in kernel.args.args if a.annotation is not None and "Tensor" in ast.unparse(a.annotation)}
            for loop in ast.walk(kernel):
                if not (isinstance(loop, ast.For) and any(w in ast.unparse(loop.iter) for w in ("unroll", "serial", "range", "vectorized", "Parallel"))):
                    continue
                reads, stores, passed = uses(ast.Module(body=loop.body, type_ignores=[]), tensors)
                reads -= {t for t in reads & stores if len(reads) > 1}
                if reads and (stores or passed):
                    print(f"{path.name}:{loop.lineno} {kernel.name} | {ast.unparse(loop.iter)} | reads {' '.join(sorted(reads))} | stores {' '.join(sorted(stores))}"
                          + (f" | hands on {' '.join(sorted(passed))}" if passed else ""))


main()
