"""Draft the longer block after one fully accepted step instead of two.

Loaded through PYTHONPATH by one-full-step/tp4-switched-dev.json. The image and everything
else are tp4-switched-dev.json's.
"""

import importlib.abc
import importlib.util
import sys

TARGET = "spark_ds41.scheduler.draft_depth"


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            assert module.FULL_STEPS == 2
            module.FULL_STEPS = 1
            print("Longer block: after one full step (experiment arm)", flush=True)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
