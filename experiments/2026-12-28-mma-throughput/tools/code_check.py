"""usage: code_check.py CACHE_DIR OUT.json   Which cached kernels get other machine code with the directive?

Compiles every distinct device source under a TileLang cache twice, as it is and with the directive, on all cores, through TileLang's own
compile call: with TILELANG_CACHE_DIR set, both builds stay in its binary cache for mma_pairs.py."""
import concurrent.futures, hashlib, json, os, pathlib, sys

import mma_pairs as pairs

CACHE, OUT = pathlib.Path(sys.argv[1]), sys.argv[2]


def check(path):
    from tilelang.cuda.backend import tilelang_callback_cuda_compile as compile_cuda
    from tilelang.backend.target import determine_target
    source = path.read_text()
    row = {"config": hashlib.sha256(source.encode()).hexdigest()[:12], "name": next(pairs.entries(source))[0], "key": path.parent.name, "mma": pairs.has_mma(source)}
    try:
        target = determine_target("auto", return_object=True)
        plain, fast = (compile_cuda(code, target) for code in (source, pairs.with_directive(source)))
        a, b = pairs.text_sections(plain), pairs.text_sections(fast)
        row |= {"changed": a != b, "bytes": [sum(map(len, a.values())), sum(map(len, b.values()))], "registers_stack": [pairs.usage(plain), pairs.usage(fast)]}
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
        if digest not in seen and pairs.ENTRY.search(source):
            seen.add(digest); todo.append(path)
    print(len(todo), "distinct sources", flush=True)
    todo = todo[: int(os.environ.get("LIMIT", "100000"))]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get("JOBS", "18"))) as pool:
        rows = list(pool.map(check, todo, chunksize=2))
    json.dump(rows, open(OUT, "w"), indent=0)
    print(sum(r.get("changed", False) for r in rows), "changed,", sum("error" in r for r in rows), "errors")
