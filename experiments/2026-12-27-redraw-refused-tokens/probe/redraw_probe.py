"""Times every target-sampling call on the GPU, from outside the package.

Mounted into the image's site directory with ``redraw_probe.pth`` and active only when
``REDRAW_PROBE_DIR`` is set. It wraps ``SparkModelRunnerMixin._spark_try_sample``: one CUDA
event before and one after, on the runner's stream. ``sample_ms`` is the time between them;
``step_ms`` is the time from the previous call's first event to this one's, a whole engine
step. No host synchronization: a thread reads events once they have completed.

``REDRAW_PROBE_DIR/mode`` containing ``refuse`` also counts how often a constraint refuses
the token the row would have drawn without it. That mode launches extra kernels, so its
timings are not used. It also counts the bitmask rows a step carries, the distinct ones
and those not seen before.
"""

import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time

DIR = os.environ.get("REDRAW_PROBE_DIR")
TARGET = "spark_ds41.runner.mixin"


class _Probe:
    def __init__(self):
        self.pending = []
        self.lock = threading.Lock()
        self.path = None
        self.previous = None
        self.current = None
        self.refuse = False
        self.timing = False
        self.checks = []
        self.stages = []
        self.masks = None
        self.seen = set()
        self.thread = None

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._flush, daemon=True)
            self.thread.start()

    def _mode(self):
        try:
            with open(os.path.join(DIR, "mode")) as handle:
                self.refuse = handle.read().strip() == "refuse"
        except OSError:
            self.refuse = False

    def _flush(self):
        os.makedirs(DIR, exist_ok=True)
        name = os.path.join(DIR, f"{os.uname().nodename}-{os.getpid()}.jsonl")
        with open(name, "a", buffering=1) as out:
            while True:
                time.sleep(0.25)
                self._mode()
                done = []
                with self.lock:
                    while self.pending and self.pending[0]["_e1"].query():
                        done.append(self.pending.pop(0))
                for rec in done:
                    e0, e1, prev = rec.pop("_e0"), rec.pop("_e1"), rec.pop("_prev")
                    rec["sample_ms"] = round(e0.elapsed_time(e1), 4)
                    if prev is not None:
                        rec["step_ms"] = round(prev.elapsed_time(e0), 4)
                    for stage, host_ms, s0, s1 in rec.pop("_stages"):
                        rec[f"{stage}_ms"] = round(s0.elapsed_time(s1), 4)
                        rec[f"{stage}_host_ms"] = host_ms
                    checks = rec.pop("_checks")
                    if checks:
                        sampled = rec.pop("_num_sampled").tolist()
                        cu = rec.pop("_cu").tolist()
                        for name_, reqs, refused in checks:
                            rows = refused.tolist()
                            total = hit = 0
                            bad_reqs = 0
                            for r in reqs:
                                span = rows[cu[r] : cu[r] + sampled[r]]
                                total += len(span)
                                hit += sum(span)
                                bad_reqs += any(span)
                            rec[f"{name_}_committed"] = total
                            rec[f"{name_}_refused"] = hit
                            rec[f"{name_}_refused_reqs"] = bad_reqs
                            rec[f"{name_}_reqs"] = len(reqs)
                    out.write(json.dumps(rec) + "\n")


PROBE = _Probe()


def _raw_draw(runner, logits, input_batch):
    """The token each row draws from ``logits`` with only its temperature applied."""
    from spark_ds41.sampling.gumbel import gumbel_sample
    from spark_ds41.sampling.tilelang_inputs import logits_rows

    states = runner.sampler.sampling_states
    return gumbel_sample(
        logits,
        input_batch.expanded_idx_mapping,
        states.temperature.gpu,
        states.seeds.gpu,
        logits_rows(input_batch)[1],
        apply_temperature=True,
        is_drafting=False,
    )


def _host(tensor):
    return tensor.to("cpu", non_blocking=True)


def _patch(module):
    import numpy as np
    import torch

    cls = module.SparkModelRunnerMixin
    original = cls._spark_try_sample

    def named(name):
        inner = getattr(cls, name)

        def call(self, *args, **kwargs):
            if PROBE.path is None:
                PROBE.path = name.strip("_")
            return inner(self, *args, **kwargs)

        setattr(cls, name, call)

    for name in (
        "_verify_greedily",
        "_verify_coupled",
        "_verify_from_shards",
        "_sample_from_shards",
        "_sample_split_from_shards",
    ):
        named(name)

    def staged(name, inner):
        """``inner`` with its own pair of events: a stage of the step's sampling."""

        def call(*args, **kwargs):
            if not PROBE.timing:
                return inner(*args, **kwargs)
            s0 = torch.cuda.Event(enable_timing=True)
            s1 = torch.cuda.Event(enable_timing=True)
            host = time.perf_counter()
            s0.record()
            result = inner(*args, **kwargs)
            s1.record()
            PROBE.stages.append(
                (name, round(1000 * (time.perf_counter() - host), 4), s0, s1)
            )
            return result

        return call

    def try_sample(self, hidden_states, input_batch, grammar_output):
        PROBE.start()
        PROBE.path = None
        PROBE.stages = []
        PROBE.masks = None
        PROBE.timing = not PROBE.refuse
        if not getattr(self, "_probe_staged", False):
            self._probe_staged = True
            self.model_state.compute_sample_logits = staged(
                "logits", self.model_state.compute_sample_logits
            )
            self.model.compute_logits_local = staged(
                "shard_logits", self.model.compute_logits_local
            )
        PROBE.checks = []
        PROBE.current = (self, input_batch) if PROBE.refuse else None
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        host0 = time.perf_counter()
        e0.record()
        out = original(self, hidden_states, input_batch, grammar_output)
        e1.record()
        host1 = time.perf_counter()
        PROBE.current = None
        PROBE.timing = False
        if out is None or input_batch.num_reqs == 0:
            PROBE.previous = e0
            return out
        control = self.sampler.needs_full_vocab_logits_processing[
            input_batch.idx_mapping_np
        ]
        rec = {
            "t": time.time(),
            "path": PROBE.path or "full",
            "reqs": int(input_batch.num_reqs),
            "rows": int(input_batch.logits_indices.shape[0]),
            "drafts": int(input_batch.num_draft_tokens),
            "prefill": bool(input_batch.has_prefill),
            "grammar": 0
            if grammar_output is None
            else len(grammar_output.structured_output_request_ids),
            "control": int(np.count_nonzero(control)),
            "host_ms": round(1000 * (host1 - host0), 4),
            "_e0": e0,
            "_e1": e1,
            "_prev": PROBE.previous,
            "_checks": PROBE.checks,
            "_stages": PROBE.stages,
        }
        if PROBE.masks is not None:
            rec["mask_rows"], rec["mask_distinct"], rec["mask_new"] = PROBE.masks
        if PROBE.checks:
            rec["_num_sampled"] = _host(out[1])
            rec["_cu"] = _host(input_batch.cu_num_logits)
            e1.record()
        PROBE.previous = e0
        with PROBE.lock:
            PROBE.pending.append(rec)
        return out

    cls._spark_try_sample = try_sample

    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

    from spark_ds41.sampling.sampler import Sampler

    mask = StructuredOutputsWorker.apply_grammar_bitmask

    def apply_grammar_bitmask(worker, logits, input_batch, req_ids, *args, **kwargs):
        if PROBE.current is None or PROBE.current[1] is not input_batch:
            return mask(worker, logits, input_batch, req_ids, *args, **kwargs)
        bitmask = args[0] if args else kwargs["grammar_bitmask"]
        # The rows a step sends to the other ranks, how many of them differ, and how
        # many no earlier step sent.
        rows = [hash(r.tobytes()) for r in bitmask[(bitmask != -1).any(axis=1)]]
        PROBE.masks = (len(rows), len(set(rows)), len(set(rows) - PROBE.seen))
        PROBE.seen.update(rows)
        drawn = _raw_draw(PROBE.current[0], logits, input_batch)
        result = mask(worker, logits, input_batch, req_ids, *args, **kwargs)
        refused = torch.isneginf(logits.gather(1, drawn.view(-1, 1)).view(-1))
        where = {r: i for i, r in enumerate(input_batch.req_ids)}
        PROBE.checks.append(("grammar", [where[r] for r in req_ids], _host(refused)))
        return result

    StructuredOutputsWorker.apply_grammar_bitmask = staged("mask", apply_grammar_bitmask)

    process = Sampler.apply_sampling_params

    def apply_sampling_params(sampler, logits, *args, **kwargs):
        current = PROBE.current
        if current is None or logits.shape[0] != current[1].logits_indices.shape[0]:
            return process(sampler, logits, *args, **kwargs)
        runner, input_batch = current
        drawn = _raw_draw(runner, logits, input_batch)
        result = process(sampler, logits, *args, **kwargs)
        control = sampler.needs_full_vocab_logits_processing[input_batch.idx_mapping_np]
        reqs = [int(r) for r in np.flatnonzero(control)]
        if reqs and result is not logits:
            refused = torch.isneginf(result.gather(1, drawn.view(-1, 1)).view(-1))
            PROBE.checks.append(("control", reqs, _host(refused)))
        return result

    Sampler.apply_sampling_params = staged("params", apply_sampling_params)
    print(f"[redraw_probe] active in pid {os.getpid()}", flush=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


if DIR:
    sys.meta_path.insert(0, _Finder())
