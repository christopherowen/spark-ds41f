"""Run the 2-stage 1-bit W13 kernel from 16 rows up, as candidate-89 does.

Loaded through PYTHONPATH by w13-two-stage/tp4-switched-dev.json. Both kernels are in
the image and compute the same values; nothing else changes.
"""

import importlib.machinery
import sys

TARGET = "spark_ds41.tilelang.moe"
RULE = b'if rows == 1 and hasattr(self, "decode_w13_1bit_m1")'
CANDIDATE_89 = b'if (rows == 1 or rows >= 16) and hasattr(self, "decode_w13_1bit_m1")'


class _Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        source = self.get_data(self.path)
        assert source.count(RULE) == 1
        print("W13: 2-stage kernel from 16 rows up (experiment arm)", flush=True)
        return compile(source.replace(RULE, CANDIDATE_89), self.path, "exec")


class _Finder:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        spec.loader = _Loader(fullname, spec.origin)
        return spec


sys.meta_path.insert(0, _Finder)
