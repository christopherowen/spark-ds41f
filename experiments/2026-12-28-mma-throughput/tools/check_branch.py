"""usage: check_branch.py CHECK.json OLD_KERNELS_DIR SERVED.json...   Does this package compile the directive into the winners and nothing else?

Makes every served kernel of the modules that use the directive again, by the calls of served.py, in a fresh cache. For a kernel whose source
changed: is its machine code the one that was timed (the old source with the directive in front), and does it have another key in TileLang's
cache? A winners.json among the lists names the kernels that must have the directive. Exits 1 if one of them lacks it, if another kernel has it or
changed without it, or if a kernel has other machine code than the timed build or kept its key."""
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
    assert calls and "mma_throughput" not in source  # with_directive puts it in every entry function, and so must the package
    return source


SPECS = {}  # classes that calls name


def made(call):
    return re.sub(r"\s", "", call)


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
        olds = []
        if os.path.exists(f"{old_kernels}/{old_key}/device_kernel.cu"):
            olds.append((False, open(f"{old_kernels}/{old_key}/device_kernel.cu").read()))
        elif not any("mma_throughput" in s for s in sources):  # its text can differ from build to build; without a directive it is as before
            return row | {"state": "other text, no directive"}
        # The new source with the directive taken out again: TileLang can swap the names of two scratch buffers from build to build, and then the
        # stored source's machine code differs with or without the directive. The harness puts the directive back in its own way.
        olds += [(True, without_directive(s)) for s in sources if "mma_throughput" in s]
        target = determine_target("auto", return_object=True)
        tries = []
        for from_new, old in olds:
            timed = pairs.text_sections(compile_cuda(pairs.with_directive(old), target))
            plain = pairs.text_sections(compile_cuda(old, target))
            for source in sources:
                new = pairs.text_sections(compile_cuda(source, target))
                keys = [pathlib.Path(p).parent.name for p in glob.glob(os.environ["TILELANG_CACHE_DIR"] + "/**/device_kernel.cu", recursive=True) if open(p).read() == source]
                tries.append({"old_from_new": from_new, "old_config": hashlib.sha256(old.encode()).hexdigest()[:12],
                    "new_config": hashlib.sha256(source.encode()).hexdigest()[:12], "directive": "mma_throughput" in source, "timed_code": new == timed, "plain_code": new == plain,
                    "code_bytes": [sum(map(len, c.values())) for c in (plain, timed, new)], "old_key": old_key[:16], "new_keys": [k[:16] for k in keys], "key_differs": bool(keys) and old_key not in keys})
        row |= next((found for found in tries if found["timed_code"]), tries[0])
        if not row["directive"]:
            return row | {"state": "other text, no directive"}
        return row | {"state": "changed"}
    except Exception as error:
        return row | {"state": "error", "error": f"{type(error).__name__}: {str(error)[-200:]}"}


if __name__ == "__main__":
    known = {r["config"]: r for r in json.load(open(sys.argv[1]))}
    served, winners = {}, set()  # winners by their call: a kernel's text, and so its config, can differ from build to build
    for path in sys.argv[3:]:
        found = {r["config"]: r for r in json.load(open(path))}
        served |= found
        if path.endswith("winners.json"):
            winners |= {(r["name"], made(r["call"])) for r in found.values()}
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
    wrong = {r["config"]: "error" for r in rows if r["state"] == "error"}
    for r in rows:
        if winners and bool(r.get("directive")) != ((r["name"], made(r["call"])) in winners):
            wrong[r["config"]] = "has the directive, not a winner" if r.get("directive") else "a winner without the directive"
        elif r["state"] == "changed" and r["directive"] and not (r["timed_code"] and r["key_differs"]):
            wrong[r["config"]] = "other machine code than timed, or the old key"
    print(len(winners), "winners;", sum(bool(r.get("directive")) for r in rows), "kernels with the directive;", len(wrong), "wrong", wrong)
    sys.exit(bool(wrong))
