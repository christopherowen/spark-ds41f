"""Give every prefill chunk all of its configured pauses, whatever waits behind it.

Loaded through PYTHONPATH by every-pause/tp4-switched-dev.json. This is candidate-89's
rule in candidate-90's image; nothing else changes.
"""

import importlib.abc
import importlib.util
import sys

TARGET = "spark_ds41.scheduler.mixin"


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            mixin = module.SparkSchedulerMixin
            assert callable(mixin._spark_prefill_pause_stride)
            mixin._spark_prefill_pause_stride = lambda self, request: 1
            print("Prefill pauses: every one kept (experiment arm)", flush=True)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
