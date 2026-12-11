"""A/B switches for the copy-path-band experiment (debug only, off unless set).

Loaded by ``zz_spark_abhooks.pth`` in every Python process of the container. Each
switch patches one class attribute when its module is first imported:

- ``SPARK_AB_SYNC_GATHER=1``: ``SPRows.can_gather_async`` returns False, so the
  rank-split decode indexer gathers its top-k selections with the synchronous
  all-gather (as captured CUDA graphs do) instead of the side-stream PyNCCL gather.
- ``SPARK_AB_NO_DECODE_SPLIT=1``: ``DeepseekV4Attention._decode_index_split`` never
  splits a decode step's indexing across TP ranks (every rank scores every row);
  prefill sequence-parallel rows pass through unchanged.
"""

import importlib.abc
import importlib.util
import os
import sys

SYNC_GATHER = os.environ.get("SPARK_AB_SYNC_GATHER") == "1"
NO_DECODE_SPLIT = os.environ.get("SPARK_AB_NO_DECODE_SPLIT") == "1"


def _patch_sp_prefill(module):
    def can_gather_async(self, device=None):
        return False

    module.SPRows.can_gather_async = can_gather_async
    print("spark_abhooks: SPRows.can_gather_async -> False", file=sys.stderr, flush=True)


def _patch_attention(module):
    cls = module.DeepseekV4Attention
    original = cls._decode_index_split

    def _decode_index_split(self, swa, sp_rows, rows, metadata):
        split = original(self, swa, sp_rows, rows, metadata)
        if split is not None and split is not sp_rows:
            return None
        return split

    cls._decode_index_split = _decode_index_split
    print("spark_abhooks: decode index split off", file=sys.stderr, flush=True)


TARGETS = {}
if SYNC_GATHER:
    TARGETS["spark_ds41.model.sp_prefill"] = _patch_sp_prefill
if NO_DECODE_SPLIT:
    TARGETS["spark_ds41.model.attention"] = _patch_attention


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patch = TARGETS.get(name)
        if patch is None:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            if len(TARGETS) > 1:
                sys.meta_path.insert(0, self)
        TARGETS.pop(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


if TARGETS:
    sys.meta_path.insert(0, _Finder())
