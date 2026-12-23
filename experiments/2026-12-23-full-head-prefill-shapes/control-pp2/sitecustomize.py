"""Restore TP>=4-only full-head SP prefill predicate for PP2xTP2 single-variable A/B control."""

import importlib.abc
import importlib.util
import sys

TARGET = "spark_ds41.model.placement"


def restore_tp4_min_full_heads(module):
    def tp4_only(rank_groups: tuple[int, ...], *, uneven: bool) -> bool:
        del uneven
        return len(rank_groups) >= 4 and len(set(rank_groups)) == 1 and rank_groups[0] > 0

    module.full_head_groups_supported = tp4_only


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            restore_tp4_min_full_heads(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
