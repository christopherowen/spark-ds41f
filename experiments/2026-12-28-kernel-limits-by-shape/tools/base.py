"""`load("indexer")`: a kernel file as it is at the base commit, beside the changed one. run.sh writes these files out to /base."""
import importlib.util, sys


def load(name):
    full = f"spark_ds41.tilelang.{name}_at_base"
    spec = importlib.util.spec_from_file_location(full, f"/base/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module
