"""Save the hidden states the target head screens, from rank 0 of a test boot.

Loaded through PYTHONPATH by tp4.json. It wraps the two certified head entry
points and changes no computation. One call in EVERY is kept, whole, so a step's rows
stay together. The first shard holds the warm-up and bench.py skips it. The copies stall the
GPU: take no timing from this boot.
"""

import atexit
import importlib.abc
import importlib.util
import os
import sys

TARGET = "spark_ds41.tilelang.vocab"
DIRECTORY = os.environ.get("HEAD_CAPTURE_DIR")
EVERY, SHARD_CALLS, SHARDS = 2, 128, 40
MAX_ROWS = 127


def _wrap(module):
    import torch

    kept, seen, shard = [], 0, 0

    def flush():
        nonlocal kept, shard
        if not kept or shard >= SHARDS:
            return
        os.makedirs(DIRECTORY, exist_ok=True)
        path = os.path.join(DIRECTORY, f"head-inputs-{shard:02d}.pt")
        torch.save({"shard": shard, "calls": [t.cpu() for t in kept]}, path + ".tmp")
        os.replace(path + ".tmp", path)
        kept, shard = [], shard + 1

    atexit.register(flush)

    def keep(layer, x):
        nonlocal kept, seen, shard
        if shard >= SHARDS or not 0 < x.shape[0] <= MAX_ROWS:
            return
        if getattr(layer, "tilelang_markov_head", False):
            return
        if torch.cuda.is_current_stream_capturing():
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        seen += 1
        if seen % EVERY:
            return
        kept.append(x.detach().clone())
        if len(kept) == SHARD_CALLS:
            flush()

    for name in ("project_head_greedy_pairs", "project_head_coupled_pairs"):
        original = getattr(module, name)

        def wrapped(layer, x, *args, _original=original, **kwargs):
            keep(layer, x)
            return _original(layer, x, *args, **kwargs)

        setattr(module, name, wrapped)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            _wrap(module)

        spec.loader.exec_module = exec_module
        return spec


if DIRECTORY:
    sys.meta_path.insert(0, _Finder())
