"""usage: check_branch.py CHECK.json OLD_KERNELS_DIR SERVED.json...   Does this package compile the directive into the winners and nothing else?

Makes every served kernel of the modules that use the directive again, by the calls of served.py, in a fresh cache. For a kernel whose source
changed: is its machine code the one that was timed (the old source with the directive in front), and does it have another key in TileLang's
cache? Exits 1 if a kernel changed without the directive, has other machine code than the timed build or kept its key."""
import collections, concurrent.futures, glob, hashlib, json, os, pathlib, re, sys, tempfile

MODULES = ("sparse_mla", "vocab", "indexer", "gemm", "moe")
old_kernels = sys.argv[2]


def original(maker):
    made = getattr(maker, "func", maker)
    return getattr(made, "orig_func", None) or getattr(made, "func", made)


def without_directive(source):
    from spark_ds41.tilelang.throughput import MMA_THROUGHPUT_HEADER
    assert source.count(MMA_THROUGHPUT_HEADER) == 1
    source, calls = re.subn(r"\n[ \t]*__tl_mma_throughput\(\);", "", source.replace(MMA_THROUGHPUT_HEADER, ""))
    assert calls == 1 and "mma_throughput" not in source
    return source


SPECS = {}  # classes that calls name


def start():
    from spark_ds41.tilelang import roce_direct
    SPECS.update({n: v for n, v in vars(roce_direct).items() if isinstance(v, type)})
    os.environ["TILELANG_CACHE_DIR"] = tempfile.mkdtemp()


def check(job):
    config, old_key, name, call = job
    import importlib

    import mma_pairs as pairs
    import tilelang.language as T
    from tilelang.backend.target import determine_target
    from tilelang.cuda.backend import tilelang_callback_cuda_compile as compile_cuda
    function, rest = call.split("(", 1)
    row = {"config": config, "name": name, "call": call}
    try:
        makers = []
        for module in MODULES:
            loaded = importlib.import_module(f"spark_ds41.tilelang.{module}")
            for maker in vars(loaded).values():
                if type(maker).__name__ == "JITImpl" and original(maker).__qualname__ == function and original(maker).__module__ == loaded.__name__:
                    makers.append(maker)
        if not makers:
            return row | {"state": "other module"}
        args, kw = eval("(" + rest, SPECS | {"dtype": lambda n: getattr(T, {"bfloat": "bfloat16"}.get(n, n))} | {n: getattr(T, n) for n in ("bfloat16", "float32")})
        sources = [maker(*args, **dict(kw)).kernel_source for maker in makers]
        if any(hashlib.sha256(s.encode()).hexdigest()[:12] == config for s in sources):
            return row | {"state": "unchanged"}
        if os.path.exists(f"{old_kernels}/{old_key}/device_kernel.cu"):
            old = open(f"{old_kernels}/{old_key}/device_kernel.cu").read()
        elif not any("mma_throughput" in s for s in sources):  # its text can differ from build to build; without a directive it is as before
            return row | {"state": "other text, no directive"}
        else:  # no old source at hand: the new one with the directive taken out again. The harness puts it back in its own way.
            old = without_directive(next(s for s in sources if "mma_throughput" in s))
            row |= {"old_from_new": True, "old_config": hashlib.sha256(old.encode()).hexdigest()[:12]}
        target = determine_target("auto", return_object=True)
        timed = pairs.text_sections(compile_cuda(pairs.with_directive(old), target))
        plain = pairs.text_sections(compile_cuda(old, target))
        for source in sources:
            new = pairs.text_sections(compile_cuda(source, target))
            keys = [pathlib.Path(p).parent.name for p in glob.glob(os.environ["TILELANG_CACHE_DIR"] + "/**/device_kernel.cu", recursive=True) if open(p).read() == source]
            row |= {"new_config": hashlib.sha256(source.encode()).hexdigest()[:12], "directive": "mma_throughput" in source, "timed_code": new == timed, "plain_code": new == plain,
                    "code_bytes": [sum(map(len, c.values())) for c in (plain, timed, new)], "old_key": old_key[:16], "new_keys": [k[:16] for k in keys], "key_differs": bool(keys) and old_key not in keys}
            if new == timed:
                break
        return row | {"state": "changed"}
    except Exception as error:
        return row | {"state": "error", "error": f"{type(error).__name__}: {str(error)[-200:]}"}


if __name__ == "__main__":
    known = {r["config"]: r for r in json.load(open(sys.argv[1]))}
    served = {}
    for path in sys.argv[3:]:
        served |= {r["config"]: r for r in json.load(open(path))}
    only = os.environ.get("ONLY", "").split()  # these configurations alone
    jobs = [(c, known.get(c, {"key": "none"})["key"], r["name"], r["call"]) for c, r in served.items() if not only or c in only]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get("JOBS", "12")), initializer=start) as pool:
        rows = list(pool.map(check, jobs, chunksize=4))
    json.dump(rows, open("/out/check-branch.json", "w"), indent=0)
    print(dict(collections.Counter(r["state"] for r in rows)))
    for r in rows:
        if r["state"] == "changed":
            print(r["config"], "->", r["new_config"], r["name"], "directive", r["directive"], "timed code", r["timed_code"], "plain code", r["plain_code"], "bytes", r["code_bytes"], "key differs", r["key_differs"],
                  *(["old source made from the new one, config", r["old_config"]] if r.get("old_from_new") else []))
    print(collections.Counter(r.get("error") for r in rows if r["state"] == "error").most_common(5))
    sys.exit(any(r["state"] == "error" or "DIRECTIVE" in r["state"] or r["state"] == "changed" and not (r["directive"] and (r["timed_code"] or r["plain_code"]) and r["key_differs"]) for r in rows))
