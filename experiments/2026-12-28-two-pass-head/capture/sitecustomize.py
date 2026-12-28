"""Save the inputs of the target's output head from a test boot; changes no computation.

Loaded through PYTHONPATH by capture.json. Wraps the two certified head entry points and saves whole steps, with the
sampling state where a step has one and the label the client last wrote. The copies stall the GPU: take no timing from
this boot. The files hold served text: delete them from the node afterwards.
"""

import atexit
import importlib.abc
import importlib.util
import os
import sys

TARGET = "spark_ds41.tilelang.vocab"
DIRECTORY = os.environ.get("HEAD_CAPTURE_DIR")
FILE_STEPS = 64
SAMPLING = ("expanded_idx_mapping", "temperature", "seeds", "pos")


def _wrap(module):
    import torch

    steps, files = [], 0

    def flush():
        nonlocal steps, files
        if steps:
            path = os.path.join(DIRECTORY, f"steps-{files:03d}.pt")
            torch.save(steps, path + ".tmp")
            os.replace(path + ".tmp", path)
            steps, files = [], files + 1

    atexit.register(flush)

    def label():
        try:
            with open(os.path.join(DIRECTORY, "label")) as f:
                return f.read().strip()
        except FileNotFoundError:
            return ""

    def keep(kind, layer, x, kwargs):
        if getattr(layer, "tilelang_markov_head", False) or torch.cuda.is_current_stream_capturing():
            return
        name = label()
        if not name:
            return
        step = dict(kind=kind, label=name, x=x.detach().cpu(), top_k=int(kwargs.get("top_k", 1)))
        if kind == "sampled":
            step.update({key: kwargs[key].detach().cpu() for key in SAMPLING})
        steps.append(step)
        if len(steps) == FILE_STEPS:
            flush()

    for name, kind in (("project_head_greedy_pairs", "greedy"), ("project_head_coupled_pairs", "sampled")):
        original = getattr(module, name)

        def wrapped(layer, x, *args, _original=original, _kind=kind, **kwargs):
            keep(_kind, layer, x, kwargs)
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
