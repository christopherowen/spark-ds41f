"""The mid-model draft cut, without a GPU: which steps it may touch, which layers it may
read, how its setting is parsed, and the arithmetic of the offline test that decides
whether it is worth a boot."""

import ast
import importlib.util
import sys
import types
import unittest
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "packages/spark_ds41/spark_ds41"
PROBE = ROOT / "experiments/2026-12-23-single-stream-unlocks/mid_cut_probe.py"


def load(path: Path, names: set[str], **space) -> types.SimpleNamespace:
    """The named top-level definitions of a module that needs torch to import."""
    body, missing = [], set(names)
    for node in ast.parse(path.read_text()).body:
        targets = (
            [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign)
            else [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else []
        )
        if missing.intersection(targets):
            body.append(node)
            missing.difference_update(targets)
    assert not missing, f"not found in {path.name}: {missing}"
    future = ast.parse("from __future__ import annotations").body
    mod_name = space.get("__name__")
    restore = sys.modules.get(mod_name) if isinstance(mod_name, str) else None
    if isinstance(mod_name, str) and mod_name not in sys.modules:
        mod = types.ModuleType(mod_name)
        mod.__dict__.update(space)
        sys.modules[mod_name] = mod
        try:
            exec(compile(ast.Module(body=future + body, type_ignores=[]), str(path), "exec"), mod.__dict__)
            return types.SimpleNamespace(**{name: mod.__dict__[name] for name in names})
        finally:
            if restore is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = restore
    exec(compile(ast.Module(body=future + body, type_ignores=[]), str(path), "exec"), space)
    return types.SimpleNamespace(**{name: space[name] for name in names})


class EligibleTest(unittest.TestCase):
    STEP = dict(num_reqs=1, has_prefill=False, num_tokens=5, num_drafts=4, has_cut=True,
                emits_target_token=True, lite=False)

    def setUp(self):
        self.m = load(PACKAGE / "spec_decode/mid_cut.py", {"MAX_DRAFTS", "eligible", "check_tap"})

    def test_one_stream_decode_steps(self):
        for drafts in range(1, self.m.MAX_DRAFTS + 1):
            step = {**self.STEP, "num_drafts": drafts, "num_tokens": drafts + 1}
            self.assertTrue(self.m.eligible(**step))

    def test_every_other_step_runs_whole(self):
        for change in (
            {"num_reqs": 2}, {"has_prefill": True}, {"num_drafts": 0, "num_tokens": 1},
            {"num_drafts": 8, "num_tokens": 9}, {"num_tokens": 6}, {"has_cut": False},
            # Rejection sampling: whether a token is emitted would depend on the cut.
            {"emits_target_token": False}, {"lite": True},
        ):
            self.assertFalse(self.m.eligible(**{**self.STEP, **change}), change)

    def test_layers_that_can_be_read(self):
        blocked = {1: "Engram", 14: "Engram", 20: "decoder"}
        for layer in (12, 16, 19, 24):
            self.m.check_tap(layer, start=0, end=40, blocked=blocked)
        for layer in (0, 14, 20, 40):
            with self.assertRaises(ValueError):
                self.m.check_tap(layer, start=0, end=40, blocked=blocked)


class SettingTest(unittest.TestCase):
    def parse(self, raw):
        m = load(
            PACKAGE / "cluster_features.py",
            {"MidCutConfig", "_MID_CUT_KEYS", "get_mid_cut_config", "_require_strict_positive_int"},
            Mapping=Mapping, dataclass=dataclass, Any=Any, __name__="mid_cut_setting",
            get_additional_config=lambda _: {} if raw is None else {"mid_cut": raw},
        )
        return m.get_mid_cut_config()

    def test_modes(self):
        self.assertIsNone(self.parse(None))
        probe = self.parse({"probe": "/cache/p", "sha256": "ab", "tau": 0.2})
        self.assertEqual((probe.probe, probe.sha256, probe.tau, probe.capture), ("/cache/p", "ab", 0.2, None))
        capture = self.parse({"capture": "/cache/c", "layers": [19, 16, 16], "steps": 9})
        self.assertEqual((capture.capture, capture.layers, capture.steps), ("/cache/c", (16, 19), 9))

    def test_refusals(self):
        for raw in (True, {}, {"probe": "/p", "capture": "/c"}, {"probe": "/p", "tau": 0},
                    {"probe": "/p", "layers": [16]}, {"capture": "/c"}, {"capture": "/c", "layers": [0]},
                    {"capture": "/c", "layers": [16], "steps": True}):
            with self.assertRaises(ValueError, msg=str(raw)):
                self.parse(raw)


class OfflineTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("mid_cut_probe", PROBE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def test_survival_is_the_running_product(self):
        half = [0.0] * 5  # each draft even odds: survival 1/2, 1/4, 1/8, ...
        self.assertEqual([self.m.survivors(half, tau) for tau in (0.6, 0.4, 0.2, 0.1)], [0, 1, 2, 3])
        self.assertEqual(self.m.survivors([9.0, -9.0, 9.0], 0.1), 1)
        self.assertEqual(self.m.survivors([], 0.1), 0)

    def replay(self, steps, start=None, mid=0.1):
        return self.m.replay(steps, start, mid, self.m.Costs(step=20.0, row=2.0, mid=1.0))

    def test_a_perfect_predictor_saves_every_doomed_row(self):
        steps = [(1, [9.0] * 3, [40.0, -40.0, 0.0]), (3, [9.0] * 3, [40.0] * 3), (0, [9.0], [-40.0])]
        got = self.replay(steps)
        self.assertEqual((got["doomed_caught"], got["tokens_lost"]), (1.0, 0.0))
        self.assertAlmostEqual(got["gain"], 60 / 57 - 1)

    def test_a_wrong_cut_costs_its_tokens(self):
        got = self.replay([(2, [9.0] * 2, [-40.0, 40.0])])
        self.assertEqual(got["doomed_caught"], 0.0)
        self.assertAlmostEqual(got["gain"], (1 / 18) / (3 / 20) - 1)

    def test_the_middle_cut_gets_only_what_the_start_leaves(self):
        step = (1, [9.0, 9.0, -40.0, 9.0], [40.0, -40.0, -40.0, -40.0])
        got = self.replay([step], start=0.1)
        self.assertEqual((got["rows_dropped_per_step"], got["doomed_caught"]), (3.0, 1.0))
        self.assertAlmostEqual(got["gain"], 20 / (20 - 2 * 2.0 - 1.0) - 1)

    def test_no_cut_changes_nothing(self):
        got = self.replay([(1, [9.0] * 2, [40.0] * 2), (0, [], [])])
        self.assertEqual((got["gain"], got["rows_dropped_per_step"]), (0.0, 0.0))

    def test_no_starting_cut_is_kept_when_none_helps(self):
        costs = self.m.Costs(step=20.0, row=2.0, mid=0.0)
        self.assertIsNone(self.m.best_start([(2, [-9.0] * 2, [0.0] * 2)], costs))


if __name__ == "__main__":
    unittest.main()
