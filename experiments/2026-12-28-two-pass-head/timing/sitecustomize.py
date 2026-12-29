"""Time the output heads' own calls on the GPU; changes no computation.

Loaded through PYTHONPATH by boot.json in every arm. Puts a CUDA event before and after each call of the target's certified
head and of the drafter's approximate one, and appends sums by call, best asked for and row count to times.jsonl. From the
boot head-1 on it also marks the borders of every step (``_Steps``).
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
            if name != "draft":
                steps.mark("head0")
                steps.rows = steps.rows or len(x)
            begin.record()
            out = original(*args, **kwargs)
            end.record()
            if name != "draft":
                steps.mark("head1")
            band = next((b for b in BANDS if len(x) <= b), 0)
            waiting.append(((name, int(kwargs.get("top_k", 1)), band), begin, end))
            calls += 1
            if calls % 512 == 0:
                flush()
            return out

        return wrapped

    for name, short in (("project_head_greedy_pairs", "greedy"), ("project_head_coupled_pairs", "sampled"), ("drafter_mxfp4_project_base", "draft")):
        setattr(module, name, timed(short, getattr(module, name), 1))


class _Steps:
    """One GPU mark at each border of a step; ``steps.jsonl`` gets [rows, ms between neighbouring marks...] for every step.

    Borders: end of the step before, sampling begins (the target's forward lies between), head begins, head ends,
    drafter begins, drafter ends, sampling ends."""

    NAMES = ("forward", "before_head", "head", "to_draft", "draft", "after")

    def __init__(self):
        self.last, self.open, self.rows, self.done = None, None, 0, deque()

    def mark(self, name):
        import torch

        if self.open is None or name in self.open or torch.cuda.is_current_stream_capturing():
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.open[name] = event

    def begin(self):
        self.open, self.rows = {}, 0
        self.mark("sampling")

    def end(self):
        self.mark("end")
        got, before, self.open = self.open, self.last, None
        self.last = got.get("end")
        chain = [before] + [got.get(k) for k in ("sampling", "head0", "head1", "draft0", "draft1", "end")]
        if all(chain):
            self.done.append((self.rows, chain))
        if len(self.done) >= 256:
            lines = []
            while self.done and self.done[0][1][-1].query():
                rows, chain = self.done.popleft()
                lines.append(json.dumps([rows] + [round(a.elapsed_time(b), 3) for a, b in zip(chain, chain[1:])]))
            with open(os.path.join(DIRECTORY, "steps.jsonl"), "a") as f:
                f.write("\n".join(lines) + "\n")


steps = _Steps()


def _around(owner, name, before, after):
    original = getattr(owner, name)

    def wrapped(*args, **kwargs):
        before()
        try:
            return original(*args, **kwargs)
        finally:
            after()

    setattr(owner, name, wrapped)


def _wrap_drafter(module):
    _around(module.DSparkSpeculator, "propose", lambda: steps.mark("draft0"), lambda: steps.mark("draft1"))


def _wrap_runner(module):
    # The runner's own sample_tokens calls this one, not the mixin's sample_tokens.
    _around(module.SparkModelRunnerMixin, "_run_spark_sample_tokens", steps.begin, steps.end)


def _wrap_budget(module):
    """The fitted price of a row after every step, as the draft budget reads it: ``prices.jsonl`` gets [requests, rows of the
    step just timed, its ms, price]."""
    original, kept, last = module.OnlineStepCostModel.observe, [], [None]

    def write():
        if kept:
            with open(os.path.join(DIRECTORY, "prices.jsonl"), "a") as f:
                f.write("\n".join(json.dumps(k) for k in kept) + "\n")
            kept.clear()

    def observe(self, *, now_s, num_reqs, rows, pure_decode):
        timed_rows, timed_reqs = self._last_rows, self._last_reqs
        original(self, now_s=now_s, num_reqs=num_reqs, rows=rows, pure_decode=pure_decode)
        ms = 0.0 if last[0] is None else round((now_s - last[0]) * 1e3, 2)
        last[0] = now_s
        kept.append([timed_reqs, timed_rows, ms, round(self.row_cost(max(1, num_reqs)), 4)])
        if len(kept) >= 256:
            write()

    atexit.register(write)
    module.OnlineStepCostModel.observe = observe


TARGETS = {TARGET: _wrap, "spark_ds41.spec_decode.adaptive_verification": _wrap_budget, "spark_ds41.spec_decode.dspark": _wrap_drafter, "spark_ds41.runner.mixin": _wrap_runner}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in TARGETS:
            return None
        wrap = TARGETS.pop(fullname)
        spec = importlib.util.find_spec(fullname)
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            wrap(module)

        spec.loader.exec_module = exec_module
        return spec


if DIRECTORY:
    sys.meta_path.insert(0, _Finder())
