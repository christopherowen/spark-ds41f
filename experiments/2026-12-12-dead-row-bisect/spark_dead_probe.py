"""Diagnostic-only r12 and r13 hooks for the four overlays."""
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
import textwrap
import time

ARMS = {"both": (True, True), "host": (True, False),
        "device": (False, True), "neither": (False, False)}
ADAPTIVE = "spark_ds41.spec_decode.adaptive_verification"
RUNNER = "vllm.v1.worker.gpu.model_runner"
R12 = "089376d62b98d4d4a3d867c4de3481c68b04d74c3e46bc99ef06384443e628de"
R13 = "fe022e50cbc4257d645c043fe889e2a056897f7291609fbd537352327bcb4c47"


def configure(cls, arm):
    host, device = ARMS[arm]
    budget = cls.get_num_tokens
    dead = cls.dead_row_args
    # Change exactly the host eligibility predicate. In particular retain
    # the calibrated C1 shortcut, mixed-step threshold and current ranking.
    if not host:
        source = textwrap.dedent(inspect.getsource(budget))
        predicate = "valid &= survival_probability >= tau"
        if source.count(predicate) != 1:
            raise RuntimeError("Unknown budget implementation")
        scope = {}
        exec(compile(source.replace(predicate, "pass"), "<host-filter-off>", "exec"),
             budget.__globals__, scope)
        cls.get_num_tokens = scope["get_num_tokens"]

    def args(self, *a, **kw):
        result = dead(self, *a, **kw)
        self.probe_tau = None if result is None else math.exp(result.log_tau)
        if result is not None and result.log_tau > 0:
            raise RuntimeError("TP3 threshold experiment cannot use a utility cut")
        if device:
            return result
        # The combine kernel will not run the in-place capacity clamp.
        self._verified_clamped = False
        return None

    cls.dead_row_args = args


def record(runner, batch, output, counts):
    import torch

    n = batch.num_reqs
    if not n:
        return
    slots = batch.idx_mapping[:n].long()
    offsets = batch.cu_num_logits[:n + 1]
    admitted = offsets.diff() - 1
    cut = runner._dead_row_cut
    live = admitted if cut is None else torch.minimum(admitted, cut[:n])
    offered = runner.copy_drafter.int_state[slots, 1]
    rows = torch.stack((admitted, live, offered, counts[:n])).cpu().tolist()
    digest = hashlib.blake2b(digest_size=16)
    for tensor in (batch.input_ids[:batch.num_tokens], batch.positions[:batch.num_tokens],
                   offsets, slots):
        digest.update(tensor.contiguous().cpu().numpy().tobytes())
    tokens = output.sampled_token_ids[:n].cpu()
    for i, count in enumerate(rows[3]):
        digest.update(tokens[i, :count].numpy().tobytes())
    if not hasattr(runner, "_probe_out"):
        runner._probe_rank = torch.distributed.get_rank()
        directory = Path("/cache/dead-row") / os.environ["SPARK_DEAD_ARM"]
        directory.mkdir(parents=True, exist_ok=True)
        name = f"rank{runner._probe_rank}-{time.time_ns()}.jsonl"
        runner._probe_out = (directory / name).open("x", buffering=1)
        runner._probe_step = 0
    runner._probe_step += 1
    line = dict(rank=runner._probe_rank, step=runner._probe_step, arm=os.environ["SPARK_DEAD_ARM"],
                path=runner._probe_path, n=n, prefill=bool(batch.has_prefill),
                tau=getattr(runner.adaptive_verification, "probe_tau", None),
                cut=cut is not None, digest=digest.hexdigest(),
                admitted=rows[0], verified=rows[1], copy_offered=rows[2], committed=rows[3])
    print(json.dumps(line, separators=(",", ":")), file=runner._probe_out)


def instrument(cls):
    def tag(fn):
        def wrapped(self, *a, **kw):
            self._probe_path = fn.__name__
            return fn(self, *a, **kw)
        return wrapped

    for name in ("_verify_from_shards", "_sample_from_shards",
                 "_sample_split_from_shards", "_verify_greedily"):
        setattr(cls, name, tag(getattr(cls, name)))
    sample = cls.sample

    def trace(self, hidden_states, input_batch, grammar_output):
        self._probe_path = "full"
        result = sample(self, hidden_states, input_batch, grammar_output)
        record(self, input_batch, result[0], result[1])
        return result

    cls.sample = trace


class Probe(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in (ADAPTIVE, RUNNER):
            return None
        from importlib.machinery import PathFinder
        spec = PathFinder.find_spec(name, path)
        load = spec.loader.exec_module

        def apply(module):
            load(module)
            if name == ADAPTIVE:
                if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() not in (R12, R13):
                    raise RuntimeError("Expected candidate-82 r12 or r13 adaptive verification")
                configure(module.AdaptiveVerificationManager, os.environ["SPARK_DEAD_ARM"])
            else:
                instrument(module.GPUModelRunner)

        spec.loader.exec_module = apply
        return spec


if os.environ.get("SPARK_DEAD_ARM"):
    sys.meta_path.insert(0, Probe())
