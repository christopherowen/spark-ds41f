"""Time the output heads' own calls on the GPU; changes no computation.

Loaded through PYTHONPATH by boot.json in every arm. Puts a CUDA event before and after each call of the target's certified
head and of the drafter's approximate one, and appends sums by call, best asked for and row count to times.jsonl.
"""

import atexit
import importlib.abc
import importlib.util
import json
import os
import sys
from collections import deque

TARGET = "spark_ds41.tilelang.vocab"
DIRECTORY = os.environ.get("HEAD_TIMES_DIR")
BANDS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _wrap(module):
    import torch

    waiting, sums, calls = deque(), {}, 0

    def flush():
        nonlocal sums
        while waiting and waiting[0][2].query():
            key, begin, end = waiting.popleft()
            entry = sums.setdefault(key, [0, 0.0])
            entry[0] += 1
            entry[1] += begin.elapsed_time(end)
        if sums:
            line = [dict(call=k[0], best=k[1], band=k[2], steps=n, ms=round(ms, 4)) for k, (n, ms) in sums.items()]
            with open(os.path.join(DIRECTORY, "times.jsonl"), "a") as f:
                f.write(json.dumps(line) + "\n")
            sums = {}

    atexit.register(flush)

    def timed(name, original, x_at):
        def wrapped(*args, **kwargs):
            nonlocal calls
            x = args[x_at]
            if getattr(args[0], "tilelang_markov_head", False) and name != "draft" or torch.cuda.is_current_stream_capturing():
                return original(*args, **kwargs)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            out = original(*args, **kwargs)
            end.record()
            band = next((b for b in BANDS if len(x) <= b), 0)
            waiting.append(((name, int(kwargs.get("top_k", 1)), band), begin, end))
            calls += 1
            if calls % 512 == 0:
                flush()
            return out

        return wrapped

    for name, short in (("project_head_greedy_pairs", "greedy"), ("project_head_coupled_pairs", "sampled"), ("drafter_mxfp4_project_base", "draft")):
        setattr(module, name, timed(short, getattr(module, name), 1))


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
