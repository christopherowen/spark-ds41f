"""`load("indexer")`: a kernel file as it is at the base commit, beside the changed one. run.sh writes these files out to /base."""
import hashlib, importlib.util, sys


def load(name):
    full = f"spark_ds41.tilelang.{name}_at_base"
    spec = importlib.util.spec_from_file_location(full, f"/base/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def sources(kernels):
    """Eight digits of each arm's source text, for the record. Two arms with the same text would time a kernel against itself and read as level:
    a cache that returns the wrong kernel for a key looks just like that."""
    out = {name: hashlib.sha256(kernel.kernel_source.encode()).hexdigest()[:8] for name, kernel in kernels.items()}
    if len(set(out.values())) != len(out):
        raise SystemExit(f"arms with the same source: {out}")
    return out
