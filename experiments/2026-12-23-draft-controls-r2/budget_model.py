#!/usr/bin/env python3
"""Tokens for the time under three draft cutoffs, through the real budget code.

usage: python3 budget_model.py [SEEDS]    (about a minute; needs numpy and this Git checkout)

Runs ``AdaptiveVerificationManager.get_num_tokens`` of candidate-88 r6, of r7 and of this
checkout, plus this experiment's control and correction arms, on synthetic text. Torch and vLLM are
stubbed: the budget reads only NumPy.

A step's five confidences come from a logistic normal whose mean drifts from step to step.
A draft is accepted at its confidence's log-odds plus the request's own error, so the error
is what the confidences get wrong about that text. Steps cost what the code's own model says
for ``tp4-ring``, and a dead row gives back SAVING of a row. The scheduler's token counts lag
by a step, as with asynchronous scheduling. The result says which rule is better and where,
not what a served model gains.
"""
import importlib.util
import logging
import subprocess
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = "packages/spark_ds41/spark_ds41/spec_decode"
RULES = {"r6": "963466716df", "r7": "0081367d7c9", "control": None, "correction": None, "rework": None}
DRAFTS, STREAMS = 5, (1, 2, 4, 8, 16, 32)
STEPS = {1: 3000, 2: 1800, 4: 1100, 8: 600, 16: 350, 32: 200}
WARM = np.array([0.68, 0.55, 0.50, 0.48, 0.46], np.float32)
# Mean and spread of the logits, the share of the spread a step's drafts have in common, how
# much of that carries over, and the error of the confidences in log-odds; then how much the
# error differs between requests. Code is set so that r7 loses what draft-controls-tp4-r1
# measured at 1 to 8 streams.
PROSE, CODE, AGENT = (0.75, 1.5, 0.40, 0.60), (1.7, 1.6, 0.50, 0.70), (1.05, 2.1, 0.45, 0.72)
TEXTS = {
    "prose, read right": ([(*PROSE, 0.0)], 0.0),
    "prose, requests differ": ([(*PROSE, 0.0)], 0.6),
    "code, read right": ([(*CODE, 0.0)], 0.0),
    "code, read too low": ([(*CODE, 1.2)], 0.0),
    "agent, requests differ": ([(*AGENT, 0.0)], 0.7),
    "code beside prose": ([(*PROSE, -0.2), (*CODE, 1.2)], 0.3),
}
# What a dead row saves of a row, and how many steps an answer takes.
CASES = ((1.0, 60), (0.75, 60), (1.25, 60), (1.0, 250))


class Stubs:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "vllm") or name.startswith("spark_ds41"):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        module = MagicMock(name=spec.name)
        module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
        return module

    def exec_module(self, module):
        pass


def load(name, path, commit=None):
    if commit:
        source = subprocess.run(
            ["git", "show", f"{commit}:{path}"], cwd=HERE, text=True, capture_output=True, check=True
        ).stdout
    else:
        source = (HERE.parents[1] / path).read_text()
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module


def budget_code(rule):
    sys.meta_path.insert(0, Stubs())
    logging.disable(logging.CRITICAL)
    commit = RULES[rule]
    if commit is None:
        load("spark_ds41.spec_decode.request_calibration", f"{PACKAGE}/request_calibration.py")
    code = load("spark_ds41.spec_decode.adaptive_verification", f"{PACKAGE}/adaptive_verification.py", commit)
    if rule in ("control", "correction"):
        spec = importlib.util.spec_from_file_location("control", HERE / "control/sitecustomize.py")
        overlay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(overlay)
        sys.meta_path.pop(0)
        overlay.restore_r6_cutoff(code, rule == "correction")
    return code


def make_manager(code, rule, streams):
    m = code.AdaptiveVerificationManager.__new__(code.AdaptiveVerificationManager)
    m.num_speculative_steps = m.num_draft_steps = DRAFTS
    m._stale_confidences, m._stale_idx = [SimpleNamespace(np=np.tile(WARM, (streams, 1)))], 0
    m.req_states = SimpleNamespace(
        req_id_to_index={f"r{i}": i for i in range(streams)},
        num_computed_tokens_np=np.ones(streams, np.int32),
        prefill_len=SimpleNamespace(np=np.ones(streams, np.int32)),
    )
    m._max_total_logits, m.num_bonus_tokens, m.row_cost, m.c1_concave = 1 << 30, 1, 0.035, False
    m.wide_row_cost_knee, m._pending_c1_obs, m._step_cutoff = 32, None, None
    m.calibrated_confidence, m._pending_resets, m._new_rows = True, [], []
    if rule == "r6":
        m.dead_rows_tau, m.pp_size = 0.2, 1
    if RULES[rule] is None:
        m._calibration = code.RequestCalibration(streams)
    return m


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def serve(code, rule, text, streams, saving, answer, seed):
    rng = np.random.default_rng(seed)
    texts, differ = TEXTS[text]
    mean, spread, shared, carry, error = np.array([texts[i % len(texts)] for i in range(streams)]).T
    manager = make_manager(code, rule, streams)
    drift = rng.standard_normal(streams)
    off = error + differ * rng.standard_normal(streams)

    def draft():
        nonlocal drift
        drift = carry * drift + np.sqrt(1 - carry**2) * rng.standard_normal(streams)
        own = rng.standard_normal((streams, DRAFTS))
        return mean[:, None] + spread[:, None] * (
            np.sqrt(shared)[:, None] * drift[:, None] + np.sqrt(1 - shared)[:, None] * own
        )

    logits = draft()
    probs = sigmoid(logits).astype(np.float32)
    age = rng.integers(0, answer, streams) if streams > 1 else np.zeros(1, int)
    count = np.full(streams, 1000)
    earlier, tokens, time = count.copy(), 0.0, 0.0
    snapshot = manager._stale_confidences[0].np
    for _ in range(STEPS[streams]):
        for i in np.flatnonzero(age >= answer):
            age[i], off[i] = 0, error[i] + differ * rng.standard_normal()
            manager.add_request(int(i))
            snapshot[i] = WARM
        manager.req_states.num_computed_tokens_np[:] = earlier + 1 + DRAFTS
        rows = manager.get_num_tokens(
            {f"r{i}": 1 + DRAFTS for i in range(streams)}, {f"r{i}": [0] * DRAFTS for i in range(streams)}
        )
        cutoff = (manager._step_dead_rows_tau if rule == "r6" else manager._step_cutoff) or 0.0
        survival = np.cumprod(probs.astype(np.float64), axis=1)
        admitted = np.zeros((streams, DRAFTS), bool)
        best = np.argsort(-(survival - 1e-9 * np.arange(DRAFTS)), axis=None)[: rows - streams]
        admitted.ravel()[best] = True
        live = admitted & (survival >= cutoff)
        right = np.cumprod(rng.random((streams, DRAFTS)) < sigmoid(logits + off[:, None]), axis=1)
        accepted = (right * live).sum(axis=1)
        tokens += streams + accepted.sum()
        earlier, count = count, count + 1 + accepted
        time += step_time(rows, streams) - saving * row_time(rows, streams) * (rows - streams - live.sum())
        snapshot[:] = probs
        logits = draft()
        shift = manager._calibration.shift[:, None] if RULES[rule] is None else 0.0
        probs = sigmoid(logits + shift).astype(np.float32)
        age += 1
    return tokens / time


def step_time(rows, streams, waves=True):
    """r7's ``_step_cost`` for ``tp4-ring``, its fixed part being 1."""
    if streams == 1:
        return 1.0 + 0.0875 * rows

    def sloped(r):
        return r - 0.35 * max(r - 16, 0) - 0.15 * max(r - 32, 0)

    price = 0.035 * (1.0 + 0.76 / streams) if streams < 8 else 0.035
    padded = streams * -(-rows // streams) if waves else rows
    return 1.0 + price * (0.7 * sloped(rows) + 0.3 * sloped(padded))


def row_time(rows, streams):
    return step_time(rows, streams, False) - step_time(rows - 1, streams, False)


def rule_rates(rule, seeds):
    code = budget_code(rule)
    return rule, {
        (case, text, n, seed): serve(code, rule, text, n, *case, seed)
        for case in CASES for text in TEXTS for n in STREAMS
        if case == CASES[0] or n in (1, 8, 32) for seed in range(seeds)
    }


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with ProcessPoolExecutor(len(RULES)) as pool:
        rates = dict(pool.map(rule_rates, RULES, [seeds] * len(RULES)))
    print("Tokens for the time against r6, percent")
    for case in CASES:
        print(f"\na dead row saves {case[0]} of a row, answers of {case[1]} steps")
        streams = STREAMS if case == CASES[0] else (1, 8, 32)
        print(f"{'':36}" + "".join(f"{n:>8}" for n in streams))
        for text in TEXTS:
            for rule in ("control", "r7", "correction", "rework"):
                gain = [
                    100 * (np.mean([rates[rule][case, text, n, s] / rates["r6"][case, text, n, s]
                                    for s in range(seeds)]) - 1)
                    for n in streams
                ]
                print(f"{text if rule == 'control' else '':24}{rule:12}" + "".join(f"{g:+8.2f}" for g in gain))


if __name__ == "__main__":
    main()
