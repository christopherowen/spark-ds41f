"""usage: code_check.py CACHE_DIR OUT.json   Which cached matrix-multiply kernels get other machine code with the directive?

Compiles every distinct device source under a TileLang cache twice, as it is and with the directive, on all cores."""
import concurrent.futures, hashlib, json, os, pathlib, sys

import mma_pairs as pairs

CACHE, OUT = pathlib.Path(sys.argv[1]), sys.argv[2]


def check(path):
    from tilelang.contrib import nvcc
    source = path.read_text()
    row = {"config": hashlib.sha256(source.encode()).hexdigest()[:12], "name": next(pairs.entries(source))[0], "key": path.parent.name}
    try:
        options = nvcc.default_compile_options(None)
        plain, fast = (nvcc.compile_cuda(code, "cubin", ["-gencode", "arch=compute_121a,code=sm_121a"], options=options, verbose=False)
                       for code in (source, pairs.with_directive(source)))
        a, b = pairs.text_sections(plain), pairs.text_sections(fast)
        row |= {"changed": a != b, "bytes": [sum(map(len, a.values())), sum(map(len, b.values()))], "registers": [pairs.registers(plain), pairs.registers(fast)]}
    except Exception as error:
        row["error"] = str(error)[-300:]
    return row


if __name__ == "__main__":
    seen, todo = set(), []
    for path in CACHE.rglob("*.cu*"):
        if path.suffix == ".cubin" or not path.is_file():
            continue
        source = path.read_text()
        digest = hashlib.sha256(source.encode()).digest()
        if digest not in seen and pairs.ENTRY.search(source) and pairs.has_mma(source):
            seen.add(digest); todo.append(path)
    print(len(todo), "distinct matrix-multiply sources", flush=True)
    todo = todo[: int(os.environ.get("LIMIT", "100000"))]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get("JOBS", "18"))) as pool:
        rows = list(pool.map(check, todo, chunksize=2))
    json.dump(rows, open(OUT, "w"), indent=0)
    print(sum(r.get("changed", False) for r in rows), "changed,", sum("error" in r for r in rows), "errors")
