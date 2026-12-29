"""Host-independent tests for the experiment window runner (scripts/lab.py)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import importlib.machinery
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from spark_ds41f import lab
# Never read or write the real hold and request files, even when the suite runs on dgx1.
_STATE = tempfile.TemporaryDirectory()
lab.HOLD = Path(_STATE.name) / "spark-hold.json"
lab.HOLD_LOCK = Path(_STATE.name) / "spark-hold.lock"
lab.LEGACY_HOLD = Path(_STATE.name) / "spark3-hold.json"
lab.REQUEST = Path(_STATE.name) / "spark-request.json"
lab.LEGACY_REQUEST = Path(_STATE.name) / "spark3-request.json"

SPEC = {
    "experiment": "experiments/2026-09-29-determinism",
    "run": "lab0",
    "jobs": [
        {"kind": "measure", "profile": "lean", "bracket": True,
         "arms": [{"config": "cluster-r5o-pin.json", "label": "r5o"},
                  {"config": "cluster-detm-r5o-ref4d-b4144-pin.json", "label": "ref4d-b4144"}]},
        {"kind": "validate", "config": "cluster-detm-r5o-ref4d-b4144-trace8.json", "name": "ref4d-b4144",
         "chunk": 4096, "tier": "quick"},
        {"kind": "kernel", "bundles": [{"bundle": "b/mhc", "node": "dgx2"}]},
    ],
}


class HoldTest(unittest.TestCase):
    def test_new_hold_is_ours_and_carries_its_cap(self) -> None:
        hold = lab.new_hold(30, "run lab0", at=1_000_000.0)
        self.assertTrue(lab.hold_is_ours(hold))
        self.assertEqual(lab.parse_time(hold["expected_end"]) - lab.parse_time(hold["since"]), 1800)
        self.assertAlmostEqual(lab.heartbeat_age(hold, at=1_000_090.0), 90, delta=1)

    def test_a_window_without_a_cap_never_closes_on_the_clock(self) -> None:
        hold = lab.new_hold(0, "queue", at=1_000_000.0)
        self.assertIsNone(hold["expected_end"])
        self.assertEqual(lab.DEFAULT_MINUTES, 0)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "REQUEST", Path(directory) / "request.json"), \
                mock.patch.object(lab, "LEGACY_REQUEST", Path(directory) / "legacy-request.json"):
            self.assertIsNone(lab.window_should_close(hold, at=1_000_000.0 + 7 * 86400))
            lab.REQUEST.write_text("{}")
            self.assertIn("requested", lab.window_should_close(hold, at=1_000_060.0))

    def test_foreign_or_missing_holds_are_not_ours(self) -> None:
        self.assertFalse(lab.hold_is_ours(None))
        self.assertFalse(lab.hold_is_ours({"holder": "codex tool-eval-bench"}))

    def test_window_closes_on_request_or_cap(self) -> None:
        hold = lab.new_hold(10, "", at=1_000_000.0)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "REQUEST", Path(directory) / "request.json"), \
                mock.patch.object(lab, "LEGACY_REQUEST", Path(directory) / "legacy-request.json"):
            self.assertIsNone(lab.window_should_close(hold, at=1_000_060.0))
            self.assertEqual(lab.window_should_close(hold, at=1_000_000.0 + 601), "time cap reached")
            lab.REQUEST.write_text("{}")
            self.assertIn("requested", lab.window_should_close(hold, at=1_000_060.0))

    def test_former_hold_and_request_names_still_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "HOLD", Path(directory) / "spark-hold.json"), \
                mock.patch.object(lab, "LEGACY_HOLD", Path(directory) / "spark3-hold.json"), \
                mock.patch.object(lab, "REQUEST", Path(directory) / "spark-request.json"), \
                mock.patch.object(lab, "LEGACY_REQUEST", Path(directory) / "spark3-request.json"):
            self.assertIsNone(lab.read_hold())
            lab.LEGACY_HOLD.write_text('{"holder": "another agent"}')
            self.assertEqual(lab.read_hold()["holder"], "another agent")
            self.assertFalse(lab.hold_is_ours(lab.read_hold()))
            hold = lab.new_hold(10, "", at=1_000_000.0)
            self.assertIsNone(lab.window_should_close(hold, at=1_000_060.0))
            lab.LEGACY_REQUEST.write_text("{}")
            self.assertIn("spark3-request.json", lab.window_should_close(hold, at=1_000_060.0))

    def test_read_hold_tolerates_damage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hold.json"
            self.assertIsNone(lab.read_hold(path))
            path.write_text("{not json")
            self.assertFalse(lab.hold_is_ours(lab.read_hold(path)))


class PlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.steps = lab.plan(SPEC)

    def test_measure_brackets_the_first_arm_and_never_stops_between_arms(self) -> None:
        boots = [s for s in self.steps if s["kind"] == "boot"]
        self.assertEqual([b["label"] for b in boots[:3]], ["r5o", "ref4d-b4144", "r5o-end"])
        first_validate = next(i for i, s in enumerate(self.steps) if s.get("label") == "ref4d-b4144" and
                              s["kind"] == "boot" and "trace8" in s["config"])
        self.assertNotIn("stop", [s["kind"] for s in self.steps[:first_validate]])

    def test_measure_ends_with_the_comparison_table(self) -> None:
        table = next(s for s in self.steps if s["kind"] == "table")
        self.assertEqual(table["argv"][1:], ["lab0", "r5o", "ref4d-b4144", "r5o-end"])

    def test_lean_profile_and_result_layout(self) -> None:
        bench = next(s for s in self.steps if s["kind"] == "cli" and s["label"] == "ref4d-b4144")
        self.assertIn("1024,16384", bench["argv"])
        self.assertEqual(bench["argv"][-1], "results/private/bench/lab0-ref4d-b4144")
        outputs = {s["out"] for s in self.steps if s["kind"] == "script" and s.get("label") == "r5o"}
        self.assertIn("results/private/determinism/lab0/c1-distinct-r5o.jsonl", outputs)
        self.assertIn("results/private/determinism/lab0/mixed-r5o.jsonl", outputs)
        c1 = next(s for s in self.steps if s["kind"] == "script" and "c1-distinct-r5o" in s["out"])
        self.assertEqual(c1["argv"][-2:], ["--prompts", "12"])

    def test_quick_validation_restarts_without_mixes_then_analyses_stopped(self) -> None:
        validate = self.steps[next(i for i, s in enumerate(self.steps) if s["kind"] == "fresh_inventory") - 1:]
        kinds = [s["kind"] for s in validate]
        self.assertEqual(kinds.count("boot"), 2)
        scripts = [" ".join(s["argv"]) for s in validate if s["kind"] == "script"]
        self.assertFalse(any("trace_mixes" in s for s in scripts))
        self.assertTrue(any("--suffix -bootB" in s and "--scenarios cache_long,distinct" in s for s in scripts))
        self.assertTrue(all("--chunk 4096" in s for s in scripts if "scenario_trace" in s))
        analyze_at = kinds.index("analyze")
        self.assertEqual(kinds[analyze_at - 1], "stop")
        self.assertEqual(validate[analyze_at]["dirs"], ["c8", "scenarios"])

    def test_full_validation_keeps_mixes_and_every_scenario(self) -> None:
        full = dict(SPEC, jobs=[dict(SPEC["jobs"][1], tier="full")])
        scripts = [" ".join(s["argv"]) for s in lab.plan(full) if s["kind"] == "script"]
        self.assertTrue(any("trace_mixes" in s for s in scripts))
        self.assertFalse(any("--scenarios" in s for s in scripts))

    def test_kernel_jobs_run_with_the_cluster_stopped(self) -> None:
        kernel_at = [s["kind"] for s in self.steps].index("kernel")
        self.assertEqual(self.steps[kernel_at - 1]["kind"], "stop")

    def test_unknown_job_kind_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            lab.plan(dict(SPEC, jobs=[{"kind": "mystery"}]))

    def test_kernel_cooling_honours_the_site_fan_policy(self) -> None:
        """A no-fan site must not be made to take a fan floor before a kernel job.

        The same site flag command_bench passes has to reach cool_nodes here: on a
        board that cannot select a fan floor, cool_nodes raises and the job dies.
        """
        step = {"kind": "kernel", "out": "results/private/lab/r",
                "bundles": [{"bundle": "bundles/mhc", "node": "dgx2"}]}
        seen = {}

        def cool(nodes, targets, below_c, timeout_s, poll_s=None, fan_control=True):
            seen["fan_control"] = fan_control
            return []

        cluster = json.loads((ROOT / "config/cluster.json").read_text())
        cluster["host"]["fan_control"] = False
        nodes = json.loads((ROOT / "config/nodes.example.json").read_text())
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "ROOT", Path(directory)), \
                mock.patch.object(lab.spark.repository_path, "__call__", create=True), \
                mock.patch.object(lab, "production_configuration", return_value=(cluster, nodes, None)), \
                mock.patch.object(lab.spark, "cool_nodes", side_effect=cool), \
                mock.patch.object(lab.spark, "run_ssh", return_value=subprocess.CompletedProcess([], 0, "{}", "")), \
                mock.patch.object(lab.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
            bundle = Path(directory) / "bundles" / "mhc"
            bundle.mkdir(parents=True)
            (bundle / "candidate.json").write_text(json.dumps({"sync": []}))
            lab.run_kernel_bundles(step)
        self.assertIs(seen.get("fan_control"), False)


class KernelBundleTransferTest(unittest.TestCase):
    def run_kernel_bundles(self, rsync_code=0, remote_verdict=None, launch_code=0,
                           after_transfer=None):
        launched = []
        cluster = json.loads((ROOT / "config/cluster.json").read_text())
        nodes = json.loads((ROOT / "config/nodes.example.json").read_text())
        step = {"kind": "kernel", "out": "results/private/lab/r",
                "bundles": [{"bundle": "bundles/mhc", "node": "dgx2"}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundles" / "mhc"
            bundle.mkdir(parents=True)
            (bundle / "candidate.json").write_text(json.dumps({"sync": []}))
            (bundle / "manifest.json").write_text("{}")
            if callable(remote_verdict):
                payload = remote_verdict(bundle)
            else:
                payload = remote_verdict or {}

            def run_ssh(nodes_arg, node, *args):
                if args[:1] == ("bash",):
                    launched.append(args[-1])
                    return subprocess.CompletedProcess(args, launch_code, "", "")
                if args[:1] == ("cat",):
                    return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")
                return subprocess.CompletedProcess(args, 0, "", "")

            def fake_run(command, **kwargs):
                if rsync_code == 0 and after_transfer is not None:
                    after_transfer(bundle)
                return subprocess.CompletedProcess(command, rsync_code, "", "rsync failed")

            with mock.patch.object(lab, "ROOT", root), \
                    mock.patch.object(lab.spark, "repository_path", return_value="/opt/vllm"), \
                    mock.patch.object(lab, "production_configuration", return_value=(cluster, nodes, None)), \
                    mock.patch.object(lab.spark, "cool_nodes", return_value=[]), \
                    mock.patch.object(lab.spark, "run_ssh", side_effect=run_ssh), \
                    mock.patch.object(lab.subprocess, "run", side_effect=fake_run):
                verdicts = lab.run_kernel_bundles(step)
        return verdicts, launched

    def test_transfer_failure_does_not_launch_an_old_bundle(self):
        verdicts, launched = self.run_kernel_bundles(rsync_code=1)
        self.assertEqual(launched, [])
        self.assertFalse(verdicts[0]["passed"])
        self.assertIn("failed", verdicts[0]["errors"][0])

    def test_verdict_inputs_must_match_the_submitted_bundle(self):
        mismatch = lambda bundle: {"passed": True, "inputs_sha256": {"candidate.json": "0" * 64}}
        verdicts, _ = self.run_kernel_bundles(remote_verdict=mismatch)
        self.assertFalse(verdicts[0]["passed"])
        self.assertTrue(any("differ" in error for error in verdicts[0]["errors"]))
        missing = lambda bundle: {"passed": True}
        verdicts, _ = self.run_kernel_bundles(remote_verdict=missing)
        self.assertFalse(verdicts[0]["passed"])
        self.assertTrue(any("inputs_sha256" in error for error in verdicts[0]["errors"]))
        matching = lambda bundle: {"passed": True, "inputs_sha256": lab.bundle_hashes(bundle)}
        verdicts, _ = self.run_kernel_bundles(remote_verdict=matching)
        self.assertTrue(verdicts[0]["passed"])

    def test_later_local_edit_does_not_invalidate_the_transferred_bundle_verdict(self):
        def edit_after_transfer(bundle: Path) -> None:
            (bundle / "manifest.json").write_text('{"changed": true}')
            (bundle / "added.py").write_text("print('added after transfer')\n")

        transferred = lambda bundle: {"passed": True, "inputs_sha256": lab.bundle_hashes(bundle)}
        verdicts, launched = self.run_kernel_bundles(
            remote_verdict=transferred, after_transfer=edit_after_transfer)
        self.assertEqual(len(launched), 1)
        self.assertTrue(verdicts[0]["passed"], verdicts[0])

    def test_nonzero_launch_cannot_keep_an_old_passing_verdict(self):
        old = lambda bundle: {"passed": True, "exit": 0, "inputs_sha256": lab.bundle_hashes(bundle)}
        verdicts, launched = self.run_kernel_bundles(remote_verdict=old, launch_code=1)
        self.assertEqual(len(launched), 1)
        self.assertFalse(verdicts[0]["passed"])
        self.assertEqual(verdicts[0]["exit"], 1)
        self.assertEqual(verdicts[0]["errors"], ["kernel-local exited 1"])


class HeadUrlTest(unittest.TestCase):
    NODES = {"nodes": [{"name": "dgx2", "head": False, "management_ip": "10.0.0.2"},
                       {"name": "dgx1", "head": True, "management_ip": "10.0.0.1"}]}
    PRODUCTION = {"serve_args": ["/models", "--host", "0.0.0.0", "--port", "8888", "--dtype", "bfloat16"]}
    ARM = {"serve_args": ["/models", "--port", "8001"]}

    @contextlib.contextmanager
    def configurations(self, arm_error: str | None = None):
        def configuration(args):
            if arm_error:
                raise SystemExit(arm_error)
            return self.ARM, self.NODES, {}
        with mock.patch.object(lab, "production_configuration", return_value=(self.PRODUCTION, self.NODES, {})), \
                mock.patch.object(lab.spark, "configuration", side_effect=configuration):
            yield

    def test_production_and_an_arm_each_get_their_own_port(self) -> None:
        with self.configurations():
            self.assertEqual(lab.head_url(), "http://10.0.0.1:8888")
            self.assertEqual(lab.head_url("experiments/x/ref.json"), "http://10.0.0.1:8001")

    def test_port_forms_and_the_vllm_default(self) -> None:
        for args, port in ((["--port=8002"], "8002"), (["--port", "8000", "--port", "8003"], "8003"),
                           (["--port", 8004], "8004"), (["--host", "0.0.0.0"], "8000"), (["--port"], "8000")):
            self.assertEqual(lab.serving_port({"serve_args": args}), port, args)
        self.assertEqual(lab.serving_port({}), "8000")

    def test_planned_scripts_resolve_the_arm_url_when_they_run(self) -> None:
        spec = {"experiment": "experiments/x", "run": "r", "jobs": [{"kind": "measure", "bench": False,
                "arms": [{"config": "ref.json", "label": "ref"}], "extras": [["probe.py", [], "probe"]]}]}
        # Planning reads no arm configuration: the arm may arrive with the run's sync.
        with mock.patch.object(lab.spark, "configuration", side_effect=AssertionError("resolved at plan time")):
            script = next(s for s in lab.plan(spec) if s["kind"] == "script")
        self.assertEqual(script["argv"][1], lab.HEAD_URL)
        self.assertEqual(script["url_config"], "experiments/x/ref.json")
        with self.configurations():
            self.assertEqual(lab.step_argv(script), ["experiments/x/probe.py", "http://10.0.0.1:8001"])

    def test_an_unresolvable_url_fails_the_step_instead_of_exiting(self) -> None:
        step = {"kind": "script", "argv": ["p.py", lab.HEAD_URL], "url_config": "experiments/x/bad.json"}
        with self.configurations("invalid JSON in experiments/x/bad.json"), \
                self.assertRaisesRegex(RuntimeError, "no head URL for experiments/x/bad.json"):
            lab.step_argv(step)
        self.assertEqual(lab.step_argv({"argv": ["t.py", "a"]}), ["t.py", "a"])


class AtomicJsonTest(unittest.TestCase):
    def test_two_writers_meeting_at_the_rename_both_succeed(self) -> None:
        # Both writers finish their temporary before either renames, the interleaving that made
        # a shared temporary lose one write and fail the other's os.replace.
        real_replace, barrier, errors = os.replace, threading.Barrier(2, timeout=10), []

        def replace(source, destination):
            barrier.wait()
            return real_replace(source, destination)

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lab.os, "replace", replace):
            path = Path(directory) / "spark-hold.json"

            def writer(n: int) -> None:
                try:
                    lab.write_json_atomic(path, {"writer": n})
                except BaseException as error:  # noqa: BLE001 - collected for the assertion
                    errors.append(error)

            threads = [threading.Thread(target=writer, args=(n,)) for n in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertIn(json.loads(path.read_text(encoding="utf-8"))["writer"], (0, 1))
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["spark-hold.json"])


class BootTimeTest(unittest.TestCase):
    def test_boot_rejects_a_different_physical_topology_before_launch(self) -> None:
        from unittest import mock

        promoted = {"nodes": [{"rank": 0}, {"rank": 1}, {"rank": 2}]}
        candidate = {"nodes": [*promoted["nodes"], {"rank": 3}]}
        with mock.patch.object(lab.spark, "configuration", return_value=({}, candidate, {})), \
             mock.patch.object(lab, "nodes_config", return_value=promoted), \
             mock.patch.object(lab, "spark_cli") as launch, \
             contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertFalse(lab.boot("ring4.json"))
            launch.assert_not_called()
        self.assertIn("lab windows require the promoted node topology", log.getvalue())

    def test_ready_seconds_come_from_the_cluster_ready_line(self) -> None:
        lines = ["dgx1: steady memguard active", "cluster ready; memory guards are active on all nodes (+116.9s)"]
        self.assertEqual(lab.ready_seconds(lines), 116.9)
        self.assertIsNone(lab.ready_seconds(["boot failed"]))


SITE_SHAPE = mock.patch.object(lab.spark.cluster_recipe, "site_shape", return_value="tp3-triangle")
SITE_SETTINGS = mock.patch.object(lab.spark.cluster_recipe, "site_settings", return_value={})
SITE_NODES = mock.patch.object(
    lab.spark, "site_nodes", side_effect=lambda: lab.spark.read_json("config/nodes.example.json")
)
_REAL_CONFIGURATION = lab.spark.configuration


def _host_independent_configuration(args=None):
    ring = lab.spark.read_json("config/examples/nodes-ring4.json")
    head_ip = lab.spark.read_json("config/cluster.json")["distributed"]["master_addr"]
    next(node for node in ring["nodes"] if node.get("head"))["management_ip"] = head_ip
    ring_text = json.dumps(ring)
    real_read_text = Path.read_text
    with mock.patch.object(
        Path,
        "read_text",
        autospec=True,
        side_effect=lambda self, *a, **kw: (
            ring_text if self == ROOT / "config/nodes-ring4.local.json" else real_read_text(self, *a, **kw)
        ),
    ):
        return _REAL_CONFIGURATION(args)


SITE_CONFIGURATION = mock.patch.object(lab.spark, "configuration", side_effect=_host_independent_configuration)


def setUpModule() -> None:
    # These tests ran against the default profile when it was TP3 on config/nodes.json;
    # the recipe resolves the same shape for them, independent of any git-ignored site files.
    SITE_SHAPE.start()
    SITE_SETTINGS.start()
    SITE_NODES.start()
    SITE_CONFIGURATION.start()


def tearDownModule() -> None:
    # pytest runs tearDownModule but not unittest's module cleanups, and a patch left
    # running would choose the site's shape for the modules after this one.
    SITE_CONFIGURATION.stop()
    SITE_NODES.stop()
    SITE_SETTINGS.stop()
    SITE_SHAPE.stop()


# A production profile other than the recipe: the archived TP4 r6k file (a
# site restores an archived release this way while a shape is unqualified).
TP4 = "experiments/2026-10-14-one-recipe/tp4-r6k-production.json"
RING4 = {"nodes": [{"name": f"dgx{rank + 1}", "rank": rank, "head": rank == 0,
                    "management_ip": f"192.0.2.{71 + rank}"} for rank in range(4)]}


def fake_configuration(args=None):
    """The TP4 profile's node map is a site file (git-ignored); stand in for it with a ring of four."""
    config = getattr(args, "cluster_config", lab.spark.DEFAULT_CLUSTER_CONFIG)
    nodes = RING4 if "tp4" in config else lab.spark.site_nodes()
    return {"host": {"home": "/home/x"}, "deployment": {"path": "{home}/projects/spark-ds41f"}}, nodes, {}


def no_subprocesses(*args, **kwargs):
    raise AssertionError(f"unexpected subprocess: {args}")


class ProductionProfileTest(unittest.TestCase):
    """The profile a window restores is selectable, recorded in the hold and used by every cluster action."""

    def setUp(self) -> None:
        # main() sets the module's profile; restore it after every test.
        patcher = mock.patch.object(lab, "PRODUCTION_CONFIG", lab.spark.DEFAULT_CLUSTER_CONFIG)
        patcher.start()
        self.addCleanup(patcher.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        for name, file in (("HOLD", "spark-hold.json"), ("HOLD_LOCK", "spark-hold.lock"),
                           ("LEGACY_HOLD", "spark3-hold.json"),
                           ("REQUEST", "spark-request.json"), ("LEGACY_REQUEST", "spark3-request.json")):
            patcher = mock.patch.object(lab, name, self.state / file)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(lab.spark, "configuration", side_effect=fake_configuration)
        patcher.start()
        self.addCleanup(patcher.stop)

    def main(self, *argv: str) -> tuple[int, str]:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = lab.main(list(argv))
        return code, out.getvalue()

    def hold(self, production: str | None, heartbeat_at: float | None = None) -> dict:
        hold = lab.new_hold(60, "test", at=heartbeat_at)
        if production is None:
            del hold["production_config"]  # a window opened before the field existed
        else:
            hold["production_config"] = production
        lab.write_json_atomic(lab.HOLD, hold)
        return hold

    def test_the_window_record_wins_then_the_option_then_the_default(self) -> None:
        self.assertEqual(lab.resolve_production(None, None), "config/cluster.json")
        self.assertEqual(lab.resolve_production("./experiments/2026-10-14-one-recipe/tp4-r6k-production.json", None), TP4)
        ours = lab.new_hold(10, "", at=1_000_000.0)
        ours["production_config"] = TP4
        self.assertEqual(lab.resolve_production(None, ours), TP4)
        self.assertEqual(lab.resolve_production(TP4, ours), TP4)
        with self.assertRaises(SystemExit) as refused:
            lab.resolve_production("config/cluster.json", ours)
        self.assertIn("restores experiments/2026-10-14-one-recipe/tp4-r6k-production.json", str(refused.exception))
        foreign = {"holder": "codex tool-eval-bench", "production_config": TP4}
        self.assertEqual(lab.resolve_production(None, foreign), "config/cluster.json")
        legacy = {k: v for k, v in ours.items() if k != "production_config"}
        self.assertEqual(lab.resolve_production(None, legacy), "config/cluster.json")
        self.assertEqual(lab.resolve_production(TP4, legacy), TP4)
        with self.assertRaises(SystemExit):
            lab.resolve_production("config/no-such-profile.json", None)

    def test_the_hold_records_the_profile_beside_the_shared_fields(self) -> None:
        with mock.patch.object(lab, "PRODUCTION_CONFIG", TP4):
            hold = lab.new_hold(30, "run lab0", at=1_000_000.0)
        self.assertEqual(hold["production_config"], TP4)
        for field in ("holder", "since", "expected_end", "heartbeat", "rule"):  # AGENTS.md, Shared cluster windows
            self.assertIn(field, hold)

    def test_stop_targets_the_profile_and_keeps_containers_unless_asked(self) -> None:
        lab.PRODUCTION_CONFIG = TP4
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(lab.stop_cluster(dry=True))
            self.assertTrue(lab.stop_cluster(dry=True, remove=True))
        kept, removed = [line for line in out.getvalue().splitlines() if "$" in line]
        self.assertTrue(kept.endswith("--cluster-config experiments/2026-10-14-one-recipe/tp4-r6k-production.json cluster stop --apply --parallel"))
        self.assertTrue(removed.endswith("cluster stop --remove --apply --parallel"))
        steps = lab.plan(dict(SPEC, jobs=[SPEC["jobs"][2], dict(SPEC["jobs"][2], remove_stopped=True)]))
        stops = [lab.describe_step(step) for step in steps if step["kind"] == "stop"]
        self.assertEqual(stops, ["bin/spark --cluster-config experiments/2026-10-14-one-recipe/tp4-r6k-production.json cluster stop --apply --parallel",
                                 "bin/spark --cluster-config experiments/2026-10-14-one-recipe/tp4-r6k-production.json cluster stop --remove "
                                 "--apply --parallel"])

    def test_doctor_live_checks_the_profile(self) -> None:
        lab.PRODUCTION_CONFIG = TP4
        serving = subprocess.CompletedProcess([], 0, stdout="configuration OK; live cluster matches\n")
        with mock.patch.object(lab.subprocess, "run", return_value=serving) as run:
            self.assertTrue(lab.production_live())
        argv = run.call_args.args[0]
        self.assertEqual(argv[2:], ["--cluster-config", TP4, "doctor", "--live"])
        down = subprocess.CompletedProcess([], 1, stdout="ERROR: dgx4: container is not running\n")
        problems = []
        with mock.patch.object(lab.subprocess, "run", return_value=down):
            self.assertFalse(lab.production_live(problems))
        self.assertEqual(problems, ["ERROR: dgx4: container is not running"])

    def test_boot_compares_candidates_with_the_profile_node_map(self) -> None:
        lab.PRODUCTION_CONFIG = TP4
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(lab.boot("experiments/x/cluster-tp4-candidate.json", dry=True))
            self.assertFalse(lab.boot("config/cluster.json", dry=True))
        # An arm never starts with the conversations of the boot before it.
        self.assertIn("--cluster-config experiments/x/cluster-tp4-candidate.json cluster start --replace --change-shape "
                      "--empty-kv-cache --apply",
                      out.getvalue())
        self.assertIn("lab windows require the promoted node topology (experiments/2026-10-14-one-recipe/tp4-r6k-production.json)", out.getvalue())
        self.assertEqual(out.getvalue().count("cluster start"), 1)

    def test_dry_run_shows_the_profile_for_every_cluster_action(self) -> None:
        spec = self.state / "spec.json"
        spec.write_text(json.dumps(SPEC))
        # SPEC's arms predate the current locks; their own checks are not this test's subject.
        with mock.patch.object(lab, "arm_problems", return_value=[]):
            code, out = self.main("run", str(spec), "--dry-run", "--production-config", TP4)
        self.assertEqual(code, 0)
        self.assertIn("steps; production experiments/2026-10-14-one-recipe/tp4-r6k-production.json", out.splitlines()[0])
        self.assertIn("bin/spark --cluster-config experiments/2026-10-14-one-recipe/tp4-r6k-production.json cluster stop --apply --parallel", out)
        self.assertNotIn("--remove", out)
        code, out = self.main("window", "open", "--dry-run", "--production-config", TP4)
        self.assertIn("window restoring experiments/2026-10-14-one-recipe/tp4-r6k-production.json", out)
        self.assertFalse(lab.HOLD.exists())

    def test_close_restores_the_profile_the_window_recorded(self) -> None:
        self.hold(TP4)
        code, out = self.main("window", "close", "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("--cluster-config experiments/2026-10-14-one-recipe/tp4-r6k-production.json cluster start --replace --change-shape --apply", out)
        self.assertTrue(lab.HOLD.exists())
        with self.assertRaises(SystemExit):
            self.main("window", "close", "--dry-run", "--production-config", "config/cluster.json")

    def test_a_window_opened_before_the_record_closes_on_the_option_or_default(self) -> None:
        self.hold(None)
        _, out = self.main("window", "close", "--dry-run")
        self.assertIn("--cluster-config config/cluster.json cluster start", out)
        _, out = self.main("window", "close", "--dry-run", "--production-config", TP4)
        self.assertIn("--cluster-config experiments/2026-10-14-one-recipe/tp4-r6k-production.json cluster start", out)

    def test_open_refuses_unless_the_profile_is_live(self) -> None:
        def down(problems=None):
            problems.append("ERROR: dgx4: container is not running")
            return False

        with mock.patch.object(lab, "published_problems", return_value=[]), \
                mock.patch.object(lab, "production_live", side_effect=down), \
                mock.patch.object(lab, "idle_for") as idle, \
                mock.patch.object(lab.subprocess, "Popen", side_effect=no_subprocesses), \
                self.assertRaises(SystemExit) as refused:
            lab.window_open(30, "test")
        message = str(refused.exception)
        self.assertIn("config/cluster.json is not the live cluster", message)
        self.assertIn("--production-config", message)
        self.assertIn("dgx4: container is not running", message)
        idle.assert_not_called()
        self.assertFalse(lab.HOLD.exists())

    def test_a_hold_that_appears_during_the_checks_is_left_alone(self) -> None:
        for path in (lab.HOLD, lab.LEGACY_HOLD):
            with self.subTest(path=path.name), \
                    mock.patch.object(lab, "published_problems", return_value=[]), \
                    mock.patch.object(lab, "production_live", return_value=True), \
                    mock.patch.object(lab, "idle_for",
                                      side_effect=lambda _: path.write_text('{"holder": "someone else"}') or True), \
                    mock.patch.object(lab.subprocess, "Popen", side_effect=no_subprocesses):
                with self.assertRaisesRegex(SystemExit, "taken by 'someone else' during the checks"):
                    lab.window_open(30, "test")
                self.assertEqual(path.read_text(), '{"holder": "someone else"}')
                path.unlink()
                self.assertEqual(sorted(p.name for p in lab.HOLD.parent.glob("*.claim")), [])

    def test_open_records_the_profile_and_hands_it_to_the_watchdog(self) -> None:
        lab.PRODUCTION_CONFIG = TP4
        with mock.patch.object(lab, "published_problems", return_value=[]), \
                mock.patch.object(lab, "production_live", return_value=True), \
                mock.patch.object(lab, "idle_for", return_value=True), \
                mock.patch.object(lab, "ROOT", self.state), \
                mock.patch.object(lab.subprocess, "run", side_effect=no_subprocesses), \
                mock.patch.object(lab.subprocess, "Popen") as popen, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            lab.window_open(30, "test")
        self.assertEqual(lab.read_hold()["production_config"], TP4)
        self.assertEqual(popen.call_args.args[0][-3:], ["watchdog", "--production-config", TP4])
        self.assertIn("restores experiments/2026-10-14-one-recipe/tp4-r6k-production.json", out.getvalue())

    def test_watchdog_restores_the_recorded_profile(self) -> None:
        self.hold(TP4, heartbeat_at=1_000_000.0)  # stale
        with mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                mock.patch.object(lab, "other_engines", return_value=[]), \
                mock.patch.object(lab, "production_live", side_effect=[False, True]), \
                mock.patch.object(lab.subprocess, "run", side_effect=no_subprocesses), \
                mock.patch.object(lab.subprocess, "Popen", side_effect=no_subprocesses):
            code, out = self.main("watchdog", "--once")
        self.assertEqual(code, 0)
        self.assertEqual(cli.call_args.args, ("--cluster-config", TP4, "cluster", "start", "--replace", "--change-shape", "--apply"))
        self.assertFalse(lab.HOLD.exists())
        self.assertIn("window closed; hold removed", out)

    def test_publish_guard_and_sync_cover_every_profile_node(self) -> None:
        lab.PRODUCTION_CONFIG = TP4
        head = subprocess.CompletedProcess([], 0, stdout="abc1234\n")

        def checkout(nodes, node, *command):
            return subprocess.CompletedProcess([], 0, stdout="old5678\n" if node["name"] == "dgx4" else "abc1234\n")

        with mock.patch.object(lab.subprocess, "run", return_value=head), \
                mock.patch.object(lab.spark, "run_ssh", side_effect=checkout) as ssh:
            problems = lab.published_problems()
        self.assertEqual([call.args[1]["name"] for call in ssh.call_args_list], ["dgx2", "dgx3", "dgx4"])
        self.assertEqual(problems, ["dgx4 checkout old5678 differs from abc1234"])
        with mock.patch.object(lab.subprocess, "run", return_value=head), \
                mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(lab.sync_checkouts())
        self.assertEqual(cli.call_args.args, ("--cluster-config", TP4, "cluster", "sync", "--apply"))


class ProfilePlanTest(unittest.TestCase):
    def test_profile_job_traces_each_workload_then_compares_stopped(self) -> None:
        spec = {"experiment": "e", "run": "costs3", "jobs": [{
            "kind": "profile", "workloads": ["decode", "prefill"],
            "arms": [{"config": "cluster-r5o-pin-prof.json", "label": "r5o"},
                     {"config": "cluster-cand-prof.json", "label": "cand"}]}]}
        steps = lab.plan(spec)
        kinds = [s["kind"] for s in steps]
        self.assertEqual(kinds, ["boot", "curves", "profile", "profile", "boot", "curves", "profile", "profile", "stop", "costs"])
        self.assertEqual(steps[3]["argv"][-2:], ["--tokens", "16384"])
        self.assertEqual(steps[1]["out"], "results/private/determinism/costs3/curves-r5o.json")
        self.assertEqual(steps[-1]["labels"], ["r5o", "cand"])
        self.assertEqual(steps[-1]["out"], "results/private/determinism/costs3")

    def test_profile_workload_arguments_replace_defaults_without_changing_other_workloads(self) -> None:
        spec = {"experiment": "e", "run": "long-prefill", "jobs": [{
            "kind": "profile", "workloads": ["decode", "prefill"],
            "workload_args": {"prefill": ["--tokens", "131072"]},
            "arms": [{"config": "cluster-prof.json", "label": "reference"}]}]}
        steps = lab.plan(spec)
        profiles = [step for step in steps if step["kind"] == "profile"]
        self.assertEqual(profiles[0]["argv"][-2:], ["--tokens", "128"])
        self.assertEqual(profiles[1]["argv"][-2:], ["--tokens", "131072"])

    def test_failed_profile_stops_before_collecting_or_running_another_workload(self) -> None:
        step = {"config": "profile.json", "label": "candidate", "workload": "prefill",
                "argv": ["profile.py"], "out": "trace"}
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "ROOT", Path(directory)), \
                mock.patch.object(lab, "profiler_dir", return_value="/cache/profile"), \
                mock.patch.object(lab, "container_name", return_value="spark-ds41f"), \
                mock.patch.object(lab, "nodes_config", return_value={"nodes": [{"name": "dgx1"}]}), \
                mock.patch.object(lab, "production_configuration", return_value=({}, {}, {})), \
                mock.patch.object(lab.spark, "repository_path", return_value="/repo"), \
                mock.patch.object(lab.spark, "run_ssh", return_value=mock.Mock(returncode=0)), \
                mock.patch.object(lab.subprocess, "run", return_value=mock.Mock(returncode=1)) as run:
            with self.assertRaisesRegex(RuntimeError, "prefill failed with exit 1"):
                lab.profile_workload(step)
            self.assertEqual(run.call_count, 1)


    def test_missing_rank_trace_fails_instead_of_claiming_profile_success(self) -> None:
        step = {"config": "profile.json", "label": "candidate", "workload": "decode",
                "argv": ["profile.py"], "out": "trace"}
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "ROOT", Path(directory)), \
                mock.patch.object(lab, "profiler_dir", return_value="/cache/profile"), \
                mock.patch.object(lab, "container_name", return_value="spark-ds41f"), \
                mock.patch.object(lab, "nodes_config", return_value={"nodes": [{"name": "dgx1"}]}), \
                mock.patch.object(lab, "production_configuration", return_value=({}, {}, {})), \
                mock.patch.object(lab.spark, "repository_path", return_value="/repo"), \
                mock.patch.object(lab.spark, "run_ssh", return_value=mock.Mock(returncode=0, stdout="0")), \
                mock.patch.object(lab.time, "sleep"), \
                mock.patch.object(lab.subprocess, "run", return_value=mock.Mock(returncode=0)):
            with self.assertRaisesRegex(RuntimeError, "did not settle on every rank"):
                lab.profile_workload(step)


class QueueTest(unittest.TestCase):
    def test_add_validates_and_orders_specs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "QUEUE", Path(directory) / "queue"), \
                mock.patch.object(lab, "arm_problems", return_value=[]):
            good = Path(directory) / "a.json"
            good.write_text(json.dumps(SPEC))
            with contextlib.redirect_stdout(io.StringIO()) as log:
                lab.queue_add(str(good))
            self.assertIn("QUEUE added", log.getvalue())
            bad = Path(directory) / "b.json"
            bad.write_text(json.dumps(dict(SPEC, jobs=[{"kind": "mystery"}])))
            with self.assertRaises(SystemExit):
                lab.queue_add(str(bad))
            self.assertEqual([p.name.split("-", 1)[1] for p in lab.queued()], ["a.json"])

    def test_sync_is_a_job(self) -> None:
        steps = lab.plan(dict(SPEC, jobs=[{"kind": "sync"}]))
        self.assertEqual([s["kind"] for s in steps], ["sync"])

    def test_gpu_clocks_jobs(self) -> None:
        steps = lab.plan(dict(SPEC, jobs=[{"kind": "gpu_clocks", "lock_mhz": [2400, 2400]},
                                          {"kind": "gpu_clocks", "reset": True}]))
        self.assertEqual([s["lock"] for s in steps], [[2400, 2400], None])
        self.assertEqual(lab.describe_step(steps[0]), "lock GPU SM clocks to 2400-2400 MHz on every node")
        self.assertEqual(lab.describe_step(steps[1]), "reset GPU clocks on every node")
        for bad in ([2400, 2000], [0, 2400]):
            with self.assertRaises(SystemExit):
                lab.plan(dict(SPEC, jobs=[{"kind": "gpu_clocks", "lock_mhz": bad}]))


class NewCommitTest(unittest.TestCase):
    def test_a_sync_to_another_commit_restarts_the_job(self) -> None:
        """The steps after the sync never run on the code this process loaded; a sync that
        leaves the commit where it was continues the job."""
        steps = [{"kind": "sync"}, {"kind": "boot", "config": "arm.json", "label": "arm"}]

        def run(commit_after_sync):
            with mock.patch.object(lab, "plan", return_value=steps), \
                    mock.patch.object(lab, "read_hold", return_value={}), \
                    mock.patch.object(lab, "hold_is_ours", return_value=True), \
                    mock.patch.object(lab, "window_should_close", return_value=None), \
                    mock.patch.object(lab, "production_configuration",
                                      return_value=({"host": {"home": "/h"}}, None, None)), \
                    mock.patch.object(lab, "beat"), \
                    mock.patch.object(lab, "sync_checkouts", return_value=True), \
                    mock.patch.object(lab, "checkout_commit", return_value=commit_after_sync), \
                    mock.patch.object(lab, "COMMIT_AT_START", "loaded"), \
                    mock.patch.object(lab, "plan_problems", return_value=[]), \
                    mock.patch.object(lab.spark, "read_cluster", side_effect=RuntimeError("boot step")), \
                    mock.patch.object(lab, "boot") as boot, \
                    mock.patch.object(lab, "window_close") as close, \
                    contextlib.redirect_stdout(io.StringIO()):
                code = lab.execute({"run": "r"}, dry=False, keep_open=True, close_on_failure=False)
            return code, boot, close

        code, boot, close = run("synced")
        self.assertEqual(code, lab.RESTART_ON_NEW_COMMIT)
        boot.assert_not_called()
        close.assert_not_called()
        code, _, _ = run("loaded")  # same commit: the job goes on (to a boot step that fails here)
        self.assertEqual(code, 1)


class PlanProblemsTest(unittest.TestCase):
    """Mistakes that would cost a boot are found from the spec alone."""

    def test_an_arm_cluster_start_would_refuse_is_named(self) -> None:
        # r6o's first gate stopped at its boot: its lock still named r6n's own baseline.
        arm = "experiments/2026-10-16-r6o/r6o-tp3.json"
        real = lab.spark.configuration

        def stale(args):
            cluster, nodes, upstreams = real(args)
            return cluster, nodes, dict(upstreams, generated_from_baseline="2026-10-13-karmic-kraken-r6k")

        with mock.patch.object(lab.spark, "configuration", stale):
            problems = lab.plan_problems([{"kind": "boot", "config": arm}])
        self.assertIn(f"{arm}: cluster and upstream locks name different baselines", problems)
        self.assertNotIn(f"{arm}: cluster and upstream locks name different baselines",
                         lab.plan_problems([{"kind": "boot", "config": arm}]))

    def measure(self, extras: list) -> dict:
        return {"experiment": "experiments/2026-10-14-servebench", "run": "r", "jobs": [
            {"kind": "measure", "bench": False, "extras": extras,
             "arms": [{"config": "experiments/2026-10-14-servebench/engine-r6k.json", "label": "a"}]}]}

    def test_good_sonar_arguments_pass(self) -> None:
        spec = self.measure([["scripts/sonar_run.py", ["--mode", "closed", "--concurrency", "16"], "c16"],
                             ["scripts/sonar_engine.py", ["--replays", "100"], "grid"]])
        self.assertEqual(lab.plan_problems(lab.plan(spec)), [])

    def test_host_ring4_node_map_does_not_leak_into_plan_problems(self) -> None:
        # #1534: on a configured 4-node ring host, config/nodes-ring4.local.json exists with the
        # operator's head IP rather than 10.0.1.71; host-independent configuration must still win.
        ring = lab.spark.read_json("config/examples/nodes-ring4.json")
        for idx, node in enumerate(ring["nodes"]):
            node["management_ip"] = f"198.51.100.{11 + idx}"
        operator_ring = json.dumps(ring)
        local_ring4 = ROOT / "config/nodes-ring4.local.json"
        real_is_file = Path.is_file
        real_read_text = Path.read_text

        def fake_is_file(path_self: Path) -> bool:
            return True if path_self == local_ring4 else real_is_file(path_self)

        def fake_read_text(path_self: Path, *args, **kwargs) -> str:
            return operator_ring if path_self == local_ring4 else real_read_text(path_self, *args, **kwargs)

        with (
            mock.patch.object(Path, "is_file", new=fake_is_file),
            mock.patch.object(Path, "read_text", new=fake_read_text),
        ):
            spec = self.measure([["scripts/sonar_run.py", ["--mode", "closed", "--concurrency", "16"], "c16"]])
            self.assertEqual(lab.plan_problems(lab.plan(spec)), [])

    def test_extras_name_each_arm(self) -> None:
        spec = self.measure([["scripts/sonar_engine.py", ["--label", "{label}", "--output", "out/{run}-{label}.json"], "g"]])
        spec["jobs"][0]["arms"].append({"config": "experiments/2026-10-14-servebench/engine-r6h.json", "label": "b"})
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            outputs = [s["argv"][-1] for s in lab.plan(spec) if s["kind"] == "script"]
        self.assertEqual(outputs, ["out/r-a.json", "out/r-b.json"])

    def test_telemetry_switch(self) -> None:
        spec = self.measure([["scripts/sonar_run.py", ["--mode", "closed"], "c"]])
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            on = [s for s in lab.plan(spec) if s["kind"] == "script"]
            spec["jobs"][0]["telemetry"] = False
            off = [s for s in lab.plan(spec) if s["kind"] == "script"]
        self.assertEqual((on[0]["telemetry"], off[0]["telemetry"]), (True, False))

    def test_suite_job(self) -> None:
        spec = {"experiment": "experiments/2026-10-14-servebench", "run": "s", "jobs": [
            {"kind": "measure", "suite": "screen",
             "arms": [{"config": "experiments/2026-10-14-servebench/engine-r6k.json", "label": "cand"},
                      {"config": "experiments/2026-10-14-servebench/engine-r6h.json", "label": "base"}]}]}
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            steps = lab.plan(spec)
            self.assertEqual(lab.plan_problems(steps), [])
        # Each arm runs the suite through bin/spark bench (cooling, fan curve, identity).
        benches = [s for s in steps if s["kind"] == "cli"]
        self.assertEqual(benches[0]["argv"],
                         ["--cluster-config", "experiments/2026-10-14-servebench/engine-r6k.json", "bench",
                          "--suite", "screen", "--compare", "none", "--output", "results/private/suites/s/cand",
                          "--label", "cand"])
        self.assertEqual(benches[1]["argv"][-2:], ["--corpus", "results/private/suites/s/cand/model.json.gz"])
        self.assertEqual(benches[0]["telemetry_out"], "results/private/determinism/s/suite-cand")
        self.assertEqual(steps[-1]["argv"], ["scripts/sonar_table.py", "--report-only", "s", "cand", "base"])
        self.assertTrue(all("fail_on_suite_error" not in step for step in benches))
        spec["jobs"][0]["fail_on_suite_error"] = True
        required = [step for step in lab.plan(spec) if step["kind"] == "cli"]
        self.assertTrue(all(step["fail_on_suite_error"] is True for step in required))
        spec["jobs"][0]["fail_on_suite_error"] = "yes"
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            lab.plan(spec)
        spec["jobs"][0].pop("fail_on_suite_error")
        spec["jobs"][0]["suite"] = "no-such-suite"
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            self.assertTrue(lab.plan_problems(lab.plan(spec)))
        # The engine grid needs the dev-mode collective RPC: refused before any boot.
        spec["jobs"][0]["suite"] = "screen"
        spec["jobs"][0]["arms"][1]["config"] = "experiments/2026-10-15-r6n/r6n-release.json"
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            problems = lab.plan_problems(lab.plan(spec))
        self.assertEqual(problems, ["suite screen times the engine grid, but experiments/2026-10-15-r6n/r6n-release.json "
                                    "lacks VLLM_SERVER_DEV_MODE=1 (the dev-mode collective RPC)"])

    def test_suite_job_with_a_companion_suite(self) -> None:
        """A list of suites: the release suite first, a companion (single-stream) on the same
        boot in its own run directory and table; the release suite's outputs are unchanged."""
        spec = {"experiment": "experiments/2026-10-14-servebench", "run": "s", "jobs": [
            {"kind": "measure", "suite": ["screen", "single-stream"],
             "arms": [{"config": "experiments/2026-10-14-servebench/engine-r6k.json", "label": "cand"},
                      {"config": "experiments/2026-10-14-servebench/engine-r6h.json", "label": "base"}]}]}
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            steps = lab.plan(spec)
            self.assertEqual(lab.plan_problems(steps), [])
        self.assertEqual([s["kind"] for s in steps],
                         ["boot", "curves", "cli", "cli", "boot", "curves", "cli", "cli", "table", "table"])
        benches = [s for s in steps if s["kind"] == "cli"]
        self.assertEqual([b["suite"] for b in benches], ["screen", "single-stream"] * 2)
        self.assertEqual(benches[0]["argv"][-4:], ["--output", "results/private/suites/s/cand", "--label", "cand"])
        self.assertEqual(benches[1]["argv"][-4:],
                         ["--output", "results/private/suites/s-single-stream/cand", "--label", "cand"])
        self.assertEqual(benches[2]["argv"][-2:], ["--corpus", "results/private/suites/s/cand/model.json.gz"])
        self.assertNotIn("--corpus", benches[3]["argv"])
        self.assertEqual(benches[3]["telemetry_out"], "results/private/determinism/s/suite-base-single-stream")
        tables = [s for s in steps if s["kind"] == "table"]
        self.assertEqual([t["argv"][:3] for t in tables],
                         [["scripts/sonar_table.py", "--report-only", "s"],
                          ["scripts/sonar_table.py", "--report-only", "s-single-stream"]])
        self.assertEqual([t["out"] for t in tables],
                         ["results/private/lab/s-table.txt", "results/private/lab/s-single-stream-table.txt"])

    def test_suite_job_with_a_recorded_reference(self) -> None:
        """"reference": a recorded run stands in the table as the second arm, never booted;
        a companion suite reads <reference>-<suite>; the candidate must run twice."""
        recorded = "manifests/suites/2026-10-25-spark-ds41f-1025-tp4"
        arm = "experiments/2026-10-14-servebench/engine-r6k.json"
        spec = {"experiment": "experiments/2026-10-14-servebench", "run": "s", "jobs": [
            {"kind": "measure", "suite": ["release", "single-stream"], "reference": recorded,
             "arms": [{"config": arm, "label": "cand"}, {"config": arm, "label": "cand-again"}]}]}
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            steps = lab.plan(spec)
        self.assertEqual([s["kind"] for s in steps].count("boot"), 2)
        tables = [s for s in steps if s["kind"] == "table"]
        self.assertEqual([t["argv"][2:] for t in tables],
                         [["cand", recorded, "cand-again"], ["cand", f"{recorded}-single-stream", "cand-again"]])
        # The release suite changed after 1025 was recorded: its record is no reference.
        self.assertEqual([len(lab.reference_problems(t)) for t in tables], [1, 0])
        self.assertIn("a changed suite is a new suite", lab.reference_problems(tables[0])[0])
        spec["jobs"][0]["arms"].pop()
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            once = [s for s in lab.plan(spec) if s["kind"] == "table"]
        self.assertIn("at least twice", lab.reference_problems(once[1])[0])
        spec["jobs"][0]["reference"] = "manifests/suites/no-such-run"
        with mock.patch.object(lab, "head_url", return_value="http://h:8000"):
            missing = [s for s in lab.plan(spec) if s["kind"] == "table"]
        self.assertTrue(any("is not a suite run" in p for p in lab.reference_problems(missing[0])))

    def test_release_reference_follows_the_arm_to_its_recipe_shape(self) -> None:
        """An arm overlay carries no benchmark_reference; "release" is the one of the recipe
        shape its extends chain ends at."""
        experiment = "experiments/2026-10-26-spark-ds41f-candidate/rc13"
        config, data = f"{experiment}/rc-tp4.json", None
        while data is None or "extends" in data:
            data = lab.spark.read_json(config)
            if "extends" in data:
                config, shape = data["extends"]["config"], data["extends"].get("shape")
        expected = lab.spark.read_cluster(config, shape)["benchmark_reference"]
        self.assertEqual(lab.recorded_reference(experiment, "release", "rc-tp4.json"), (expected, None))
        path, why = lab.recorded_reference(experiment, "release", "no-such-arm.json")
        self.assertIsNone(path)
        self.assertIn("cannot resolve", why)

    def test_bad_arguments_missing_files_and_configs(self) -> None:
        spec = self.measure([["scripts/sonar_run.py", ["--mode", "sideways"], "c16"],
                             ["no_such_script.py", [], "x"]])
        spec["jobs"][0]["arms"].append({"config": "missing.json", "label": "b"})
        problems = lab.plan_problems(lab.plan(spec))
        self.assertTrue(any("sonar_run.py" in p and "invalid choice" in p for p in problems), problems)

        self.assertTrue(any("no_such_script.py does not exist" in p for p in problems), problems)
        self.assertTrue(any("missing.json does not exist" in p for p in problems), problems)

    def test_queue_rejects_without_a_sync_and_warns_with_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lab, "QUEUE", Path(directory) / "q"):
            bad = self.measure([["scripts/sonar_run.py", ["--mode", "sideways"], "c16"]])
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(bad))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                lab.queue_add(str(path))
            path.write_text(json.dumps(dict(bad, jobs=[{"kind": "sync"}, *bad["jobs"]])))
            with contextlib.redirect_stderr(io.StringIO()) as warned, contextlib.redirect_stdout(io.StringIO()):
                lab.queue_add(str(path))
            self.assertIn("checked again after the run's sync", warned.getvalue())


class TelemetryTest(unittest.TestCase):
    """Node telemetry around a measured step: summarized, saved, never fatal."""

    LINES = "".join(f"2026/10/14 07:00:{i:02d}.000, {2400 + i}, 4266, {50 + i}.0, 60, 0x0000000000000000\n"
                    for i in range(10)) + "2026/10/14 07:00:10.000, 1100, 4266, 30.0, 61, 0x0000000000000004\n"

    def test_summary(self) -> None:
        summary = lab.summarize_telemetry(self.LINES + "garbage line\n")
        self.assertEqual(summary["samples"], 11)
        self.assertEqual(summary["clocks.sm"]["min"], 1100)
        self.assertEqual(summary["clocks.sm"]["max"], 2409)
        self.assertEqual(summary["event_reasons"], {"0x0000000000000000": 10, "0x0000000000000004": 1})

    def test_step_writes_beside_its_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            process = mock.Mock()
            process.communicate.return_value = (self.LINES, "")
            marker = Path(directory) / "locked.json"
            marker.write_text(json.dumps({"lock_mhz": [2400, 2400]}))
            with mock.patch.object(lab, "ROOT", Path(directory)), \
                    mock.patch.object(lab, "GPU_CLOCKS_MARKER", marker), \
                    mock.patch.object(lab, "nodes_config", return_value={"ssh_user": "u", "nodes": [{"name": "n1"}, {"name": "n2"}]}), \
                    mock.patch.object(lab.spark, "ssh_options", return_value=[]), \
                    mock.patch.object(lab.subprocess, "Popen", return_value=process) as popen:
                with lab.Telemetry("results/x/c16-arm.jsonl"):
                    pass
            saved = json.loads((Path(directory) / "results/x/c16-arm.jsonl.telemetry.json").read_text())
        self.assertEqual(sorted(saved["nodes"]), ["n1", "n2"])
        self.assertEqual(saved["gpu_clocks_lock"], {"lock_mhz": [2400, 2400]})
        self.assertEqual(saved["nodes"]["n1"]["samples"], 11)
        self.assertEqual(popen.call_count, 4)  # clocks and threads on each node
        commands = [call.args[0] for call in popen.call_args_list]
        self.assertTrue(any("nvidia-smi" in c[-1] for c in commands))
        self.assertTrue(any(c[-4:-2] == ["python3", "-"] for c in commands))  # the thread sampler
        process.terminate.assert_called()

    def test_thread_summary(self) -> None:
        lines = [json.dumps({"fast": [5, 6]})]
        for step in range(3):
            lines.append(json.dumps({"t": 100.0 + 2 * step, "threads": {
                "11": ["VLLM::Worker_TP", 1.8 * step, 5],
                "12": ["engram", 0.5 * step, 1],
                "13": ["idle", 0.01 * step, 2]}}))
        summary = lab.summarize_threads("\n".join(lines))
        self.assertEqual(summary["window_s"], 4.0)
        self.assertEqual([(t["name"], t["core_share"], t["slow_share"]) for t in summary["busy_threads"]],
                         [("VLLM::Worker_TP", 0.9, 0.0), ("engram", 0.25, 1.0)])
        self.assertAlmostEqual(summary["slow_core_share"], 1.02 / 4.62, places=3)
        self.assertEqual(lab.summarize_threads("not json")["samples"], 0)
        self.assertNotIn("busy_l3", summary)  # a sampler that listed no clusters

    def test_thread_summary_l3_clusters(self) -> None:
        lines = [json.dumps({"fast": [5, 6, 15, 16], "clusters": [[0, 1, 5, 6], [10, 11, 15, 16]]})]
        cores = {"proxy": [5, 5, 5, 5], "worker": [15, 15, 6, 15], "engine": [6, 6, 6, 6]}
        for step in range(4):
            lines.append(json.dumps({"t": 100.0 + 2 * step, "threads": {
                "21": ["sparknet-proxy", 2.0 * step, cores["proxy"][step]],
                "22": ["VLLM::Worker_TP", 1.8 * step, cores["worker"][step]],
                "23": ["EngineCore", 1.9 * step, cores["engine"][step]]}}))
        summary = lab.summarize_threads("\n".join(lines))
        threads = {t["name"]: t for t in summary["busy_threads"]}
        self.assertEqual((threads["sparknet-proxy"]["l3"], threads["sparknet-proxy"]["l3_share"],
                          threads["sparknet-proxy"]["core_changes"]), (0, 1.0, 0))
        # The worker ran two intervals on the second L3 and one on the first, moving twice.
        self.assertEqual((threads["VLLM::Worker_TP"]["l3"], threads["VLLM::Worker_TP"]["l3_share"],
                          threads["VLLM::Worker_TP"]["core_changes"]), (1, 0.667, 2))
        self.assertEqual(summary["busy_l3"], [0, 1])
        self.assertEqual(summary["l3_clusters"], [[0, 1, 5, 6], [10, 11, 15, 16]])

    def test_buddy_free(self) -> None:
        text = ("Node 0, zone      DMA      2      0      0      0      0      1\n"
                "Node 0, zone   Normal      4      0      0      0      0      3\n")
        free = lab.buddy_free(text, 65536)
        self.assertEqual(free["free_gib_2mib_blocks"], round(4 * 2 ** 21 / 2 ** 30, 3))
        self.assertEqual(free["free_gib_by_block"]["64 KiB"], round(6 * 65536 / 2 ** 30, 3))

    def test_boot_step_memory_options(self) -> None:
        self.assertNotIn("memory_out", lab.boot_step("r", {"label": "a"}, "c.json"))
        step = lab.boot_step("r", {"label": "a", "compact_memory": True}, "c.json")
        self.assertEqual((step["memory_out"], step["compact"]), ("results/private/determinism/r/memory-a.json", True))
        self.assertIn("compact memory first", lab.describe_step(step))
        self.assertIn("memory snapshot first", lab.describe_step(lab.boot_step("r", {"label": "b", "memory_snapshot": True}, "c.json")))
        step = lab.boot_step("r", {"label": "c", "startup_memory": True}, "c.json")
        self.assertEqual(step["startup_memory_out"], "results/private/determinism/r/startup-memory-c.json")
        self.assertNotIn("memory_out", step)
        self.assertIn("memory sampled to ready", lab.describe_step(step))
        self.assertNotIn("startup_memory_out", lab.boot_step("r", {"label": "a"}, "c.json"))

    def test_memory_series(self) -> None:
        # time, MemAvailable, MemFree, Cached (KiB); a partial last line is ignored.
        text = ("100.0 20971520 10485760 1048576\n"
                "100.5 5767168 2097152 9437184\n"
                "101.0 6291456 1048576 8388608\n"
                "101.2 6291456\n")
        summary = lab.memory_series(text)
        self.assertEqual(summary["samples"], 3)
        self.assertEqual((summary["min_available_gib"], summary["min_available_at_seconds"]), (5.5, 0.5))
        self.assertEqual((summary["min_free_gib"], summary["max_cached_gib"]), (1.0, 9.0))
        self.assertEqual(summary["first"], {"available_gib": 20.0, "free_gib": 10.0, "cached_gib": 1.0})
        self.assertEqual(summary["last"], {"available_gib": 6.0, "free_gib": 1.0, "cached_gib": 8.0})
        self.assertEqual(lab.memory_series(""), {"samples": 0})

    def test_the_memory_sampler_is_bounded(self) -> None:
        self.assertIn("seq 14400", lab.STARTUP_MEMORY_SAMPLER)
        self.assertIn("sleep 0.25", lab.STARTUP_MEMORY_SAMPLER)
        self.assertIn("|| exit 0", lab.STARTUP_MEMORY_SAMPLER)

    def test_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lab, "ROOT", Path(directory)):
            run = Path(directory) / "results/private/determinism/r"
            run.mkdir(parents=True)
            (Path(directory) / "results/private/lab").mkdir(parents=True)
            (Path(directory) / "results/private/lab/r-table.txt").write_text("TABLE\n")
            (run / "suite-a.jsonl.telemetry.json").write_text(json.dumps({
                "seconds": 12.0, "gpu_clocks_lock": {"lock_mhz": [2489, 2489]},
                "nodes": {"n1": lab.summarize_telemetry(self.LINES)}}))
            text = lab.report("r")
        self.assertIn("TABLE", text)
        self.assertIn("suite-a.jsonl: 12 s, clocks locked to 2489-2489 MHz", text)
        self.assertIn("n1: SM 1100/2404/2408 MHz (min 1100), 54 W, 61 °C max", text)
        self.assertIn("clock events {'0x0000000000000004': 1}", text)

    def test_real_processes_close_cleanly(self) -> None:
        """Real pipes, as on the cluster: the sampler's stdin is written and closed at start."""
        real = subprocess.Popen

        def local(command, **kwargs):
            script = "import sys; sys.stdin.read(); print('2026/10/14 07:00:00.000, 2400, 4266, 40.0, 60, 0x0')"
            return real([sys.executable, "-c", script], **kwargs)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "ROOT", Path(directory)), mock.patch.object(lab, "log"), \
                mock.patch.object(lab, "GPU_CLOCKS_MARKER", Path(directory) / "none.json"), \
                mock.patch.object(lab, "nodes_config", return_value={"ssh_user": "u", "nodes": [{"name": "n1"}]}), \
                mock.patch.object(lab.spark, "ssh_options", return_value=[]), \
                mock.patch.object(lab.subprocess, "Popen", side_effect=local):
            with lab.Telemetry("results/z/out.jsonl") as telemetry:
                time.sleep(0.3)
                # Python 3.12's communicate() flushes a closed stdin and raises (3.13 does not):
                # the sampler's stdin must be released once the script is sent.
                self.assertTrue(all(process.stdin is None for process in telemetry.threads.values()))
            saved = json.loads((Path(directory) / "results/z/out.jsonl.telemetry.json").read_text())
        self.assertNotIn("error", saved["nodes"]["n1"])
        self.assertIn("threads", saved["nodes"]["n1"])

    def test_engine_logs_saved(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lab, "ROOT", Path(directory)), \
                mock.patch.object(lab, "log"), \
                mock.patch.object(lab, "nodes_config", return_value={"nodes": [{"name": "n1"}, {"name": "n2"}]}), \
                mock.patch.object(lab.spark, "run_ssh", return_value=mock.Mock(stdout="Traceback: boom\n", stderr="")):
            lab.save_engine_logs("results/r/goodput.jsonl")
            saved = (Path(directory) / "results/r/goodput.jsonl.engine-n2.log").read_text()
        self.assertIn("boom", saved)

    def test_never_fails_the_step(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "ROOT", Path(directory)), mock.patch.object(lab, "log"), \
                mock.patch.object(lab, "nodes_config", side_effect=RuntimeError("no map")):
            with lab.Telemetry("results/y/out.jsonl"):
                ran = True
            self.assertTrue(ran)
            self.assertTrue((Path(directory) / "results/y/out.jsonl.telemetry.json").exists())


class GpuClocksTest(unittest.TestCase):
    """A lock applies to every node or to none, and restoring production resets it."""

    NODES = {"nodes": [{"name": "n1"}, {"name": "n2"}]}

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.patches = [mock.patch.object(lab, "GPU_CLOCKS_MARKER", Path(self.directory.name) / "locked.json"),
                        mock.patch.object(lab, "nodes_config", return_value=self.NODES),
                        mock.patch.object(lab, "log")]
        for patch in self.patches:
            patch.start()
        self.calls = []

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self.directory.cleanup()

    def ssh(self, fail_on: str | None = None):
        def run(nodes, node, *command):
            self.calls.append((node["name"], command))
            failed = fail_on == node["name"] and "-lgc" in command
            return mock.Mock(returncode=1 if failed else 0, stdout="2400 MHz, 3003 MHz", stderr="no")
        return run

    def test_lock_and_reset(self) -> None:
        with mock.patch.object(lab.spark, "run_ssh", self.ssh()):
            self.assertTrue(lab.set_gpu_clocks([2400, 2400]))
            self.assertTrue(lab.GPU_CLOCKS_MARKER.exists())
            self.assertTrue(lab.set_gpu_clocks(None))
        self.assertFalse(lab.GPU_CLOCKS_MARKER.exists())
        sudo = [command for _, command in self.calls if command[0] == "sudo"]
        self.assertEqual(sudo, [("sudo", "-n", "nvidia-smi", "-lgc", "2400,2400")] * 2
                         + [("sudo", "-n", "nvidia-smi", "-rgc")] * 2)

    def test_partial_lock_resets_every_node(self) -> None:
        with mock.patch.object(lab.spark, "run_ssh", self.ssh(fail_on="n2")):
            self.assertFalse(lab.set_gpu_clocks([2400, 2400]))
        self.assertFalse(lab.GPU_CLOCKS_MARKER.exists())
        resets = [name for name, command in self.calls if command[-1] == "-rgc"]
        self.assertEqual(resets, ["n1", "n2"])

    def test_restore_resets_a_lock_first(self) -> None:
        lab.GPU_CLOCKS_MARKER.write_text("{}")
        with mock.patch.object(lab, "set_gpu_clocks") as clocks, \
                mock.patch.object(lab, "production_live", return_value=True):
            self.assertTrue(lab.restore_production())
        clocks.assert_called_once_with(None)


class QueueFailureTest(unittest.TestCase):
    """A failed job costs only itself in the queue; the window still ends on its own reasons."""

    def _execute(self, close_on_failure: bool, should_close=None, verdicts=None):
        closed = []
        spec = {"run": "r", "experiment": "experiments/x", "jobs": []}
        step = {"kind": "kernel", "bundles": [
            {"bundle": "release", "node": n} for n in ("n1", "n2")
        ], "out": "results/private/lab/r"}
        with mock.patch.object(lab, "plan", return_value=[step]), \
                mock.patch.object(lab, "read_hold", return_value={"holder": "spark-lab: queue"}), \
                mock.patch.object(lab, "hold_is_ours", return_value=True), \
                mock.patch.object(lab, "window_should_close", return_value=should_close), \
                mock.patch.object(lab, "production_configuration",
                                  return_value=({"host": {"home": "/h"}}, [], None)), \
                mock.patch.object(lab, "beat"), mock.patch.object(lab, "log"), \
                mock.patch.object(lab, "run_kernel_bundles", return_value=verdicts,
                                  side_effect=RuntimeError("boom") if verdicts is None else None), \
                mock.patch.object(lab, "window_close", side_effect=lambda reason, dry=False: closed.append(reason)):
            code = lab.execute(spec, dry=False, keep_open=True, close_on_failure=close_on_failure)
        return code, closed

    def test_matching_failures_and_incomplete_verdicts_fail_the_job(self) -> None:
        good = [{"bundle": "release", "node": n, "passed": True} for n in ("n1", "n2")]
        self.assertEqual(self._execute(False, verdicts=good), (0, []))
        for results in ([], good[:1], [dict(v, passed=False, failed=["vision"]) for v in good]):
            self.assertEqual(self._execute(False, verdicts=results), (1, []))

    def test_queue_job_failure_keeps_the_window(self) -> None:
        code, closed = self._execute(close_on_failure=False)
        self.assertEqual(code, 1)
        self.assertEqual(closed, [])

    def test_run_failure_still_closes_the_window(self) -> None:
        code, closed = self._execute(close_on_failure=True)
        self.assertEqual(code, 1)
        self.assertEqual(len(closed), 1)
        self.assertIn("raised RuntimeError", closed[0])

    def test_window_reasons_close_even_in_the_queue(self) -> None:
        code, closed = self._execute(close_on_failure=False, should_close="cluster requested (x)")
        self.assertEqual(code, 1)
        self.assertEqual(closed, ["cluster requested (x)"])

    def test_queue_runs_the_next_spec_after_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            queue = Path(directory) / "queue"
            queue.mkdir()
            for name in ("20260101T000000-a.json", "20260101T000001-b.json"):
                (queue / name).write_text(json.dumps({"run": name, "jobs": []}))
            ran, closed = [], []

            def execute(spec, dry, keep_open, close_on_failure=True):
                ran.append((spec["run"], close_on_failure))
                return 1 if len(ran) == 1 else 0

            idle = iter([None, None, None, "time cap reached"])
            with mock.patch.object(lab, "QUEUE", queue), \
                    mock.patch.object(lab, "window_open"), \
                    mock.patch.object(lab, "read_hold", return_value={"holder": "spark-lab: queue"}), \
                    mock.patch.object(lab, "hold_is_ours", return_value=True), \
                    mock.patch.object(lab, "window_should_close", side_effect=lambda hold: next(idle)), \
                    mock.patch.object(lab, "execute", side_effect=execute), \
                    mock.patch.object(lab, "beat"), mock.patch.object(lab, "log"), \
                    mock.patch.object(lab.time, "sleep"), \
                    mock.patch.object(lab, "window_close", side_effect=lambda reason, dry=False: closed.append(reason)):
                code = lab.queue_run(idle_minutes=5, minutes=60)
            self.assertEqual(code, 0)
            self.assertEqual(ran, [("20260101T000000-a.json", False), ("20260101T000001-b.json", False)])
            self.assertEqual([p.name for p in (queue / "failed").iterdir()], ["20260101T000000-a.json"])
            self.assertEqual([p.name for p in (queue / "done").iterdir()], ["20260101T000001-b.json"])
            self.assertEqual(closed, ["time cap reached"])


    def test_an_idle_queue_holds_the_window_without_an_idle_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            queue = Path(directory) / "queue"
            queue.mkdir()
            closed, logs = [], []
            # Idle polls a day apart, then a request: only the request closes the window.
            clock = iter(1_000_000.0 + 86400 * i for i in range(100))
            reasons = iter([None, None, None, "cluster requested (x)"])
            with mock.patch.object(lab, "QUEUE", queue), \
                    mock.patch.object(lab, "window_open"), \
                    mock.patch.object(lab, "read_hold", return_value={"holder": "spark-lab: queue"}), \
                    mock.patch.object(lab, "hold_is_ours", return_value=True), \
                    mock.patch.object(lab, "window_should_close", side_effect=lambda hold: next(reasons)), \
                    mock.patch.object(lab, "execute") as execute, \
                    mock.patch.object(lab, "beat"), mock.patch.object(lab, "log", side_effect=logs.append), \
                    mock.patch.object(lab.time, "sleep"), mock.patch.object(lab.time, "time", side_effect=clock), \
                    mock.patch.object(lab, "window_close", side_effect=lambda reason, dry=False: closed.append(reason)):
                code = lab.queue_run(idle_minutes=0, minutes=0)
            self.assertEqual(code, 0)
            execute.assert_not_called()
            self.assertEqual(closed, ["cluster requested (x)"])
            self.assertIn("QUEUE idle (held for the next spec)", logs)


class CustomWorkloadTest(unittest.TestCase):
    def test_job_workloads_may_name_a_repository_script(self) -> None:
        job = {"kind": "measure", "arms": [{"config": "cluster-a.json", "label": "a"}],
               "extras": [["scripts/distinct_streams.py", ["--streams", "4"], "c4-distinct"],
                          ["own.py", [], "own"]]}
        scripts = [s["argv"][0] for s in lab.measure_steps({"experiment": "experiments/x", "run": "r"}, job)
                   if s["kind"] == "script"]
        self.assertEqual(scripts, ["scripts/distinct_streams.py", "experiments/x/own.py"])

    def test_a_job_may_skip_the_bench_and_name_its_own_workloads(self) -> None:
        spec = {"experiment": "experiments/x", "run": "s1", "jobs": [{
            "kind": "measure", "bench": False,
            "extras": [["hol_latency.py", ["--rounds", "2"], "hol"]],
            "arms": [{"config": "cluster-a.json", "label": "a"}]}]}
        steps = lab.plan(spec)
        self.assertEqual([s["kind"] for s in steps], ["boot", "curves", "script", "table"])
        self.assertEqual(steps[2]["out"], "results/private/determinism/s1/hol-a.jsonl")
        self.assertEqual(steps[3]["summaries"], ["results/private/determinism/s1/hol-a.jsonl"])


class CurvesTest(unittest.TestCase):
    def test_curve_table_compares_arms_at_fixed_token_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lab, "ROOT", Path(directory)):
            base = Path(directory) / "curves-r5o.json"
            base.write_text(json.dumps({"verify": [[1, 10.0], [6, 12.0], [48, 20.0]], "draft": [[1, 2.0]]}))
            cand = Path(directory) / "curves-cand.json"
            cand.write_text(json.dumps({"verify": [[1, 11.0], [6, 12.0], [48, 19.0]], "draft": [[1, 2.0]]}))
            table = lab.curves_table(["curves-r5o.json", "curves-cand.json", "curves-missing.json"])
        self.assertIn("1:11.00 (+10.0%)", table)
        self.assertIn("48:19.00 (-5.0%)", table)
        self.assertEqual(table.count("\n"), 2)

    def test_padded_and_real_row_curves_never_compare(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(lab, "ROOT", Path(directory)):
            (Path(directory) / "curves-a.json").write_text(json.dumps({"verify": [[1, 10.0]], "draft": []}))
            (Path(directory) / "curves-b.json").write_text(
                json.dumps({"rows": "real", "verify": [[1, 15.0]], "draft": []}))
            (Path(directory) / "curves-c.json").write_text(
                json.dumps({"rows": "real", "verify": [[1, 16.5]], "draft": []}))
            table = lab.curves_table(["curves-a.json", "curves-b.json", "curves-c.json"])
        self.assertIn("b              real   1:15.00", table)
        self.assertNotIn("+50.0%", table)
        self.assertIn("1:16.50 (+10.0%)", table)


class OverlayTest(unittest.TestCase):
    def test_every_file_mounted_over_a_source_tree_is_hashed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory) / "projects" / "vllm-x" / "vllm"
            worktree.mkdir(parents=True)
            (worktree / "x.py").write_text("x = 1\n")
            (Path(directory) / "data.json").write_text("{}\n")
            mounts = [["{home}/projects/vllm-x/vllm/x.py", "/opt/spark-ds41f/candidate/vllm/vllm/x.py", "ro"],
                      ["{home}/projects/vllm-x/vllm/x.py", "/opt/spark3/candidate/vllm/vllm/x.py", "ro"],
                      ["{home}/data.json", "/cache/data.json", "ro"],
                      ["{home}/projects", "/opt/spark-ds41f/candidate/projects", "ro"]]
            lines = lab.overlay_manifest({"container": {"mounts": mounts}, "host": {"home": directory}})
        digest = hashlib.sha256(b"x = 1\n").hexdigest()
        self.assertEqual(lines, [f"{digest}  {worktree / 'x.py'} -> /opt/spark-ds41f/candidate/vllm/vllm/x.py",
                                 f"{digest}  {worktree / 'x.py'} -> /opt/spark3/candidate/vllm/vllm/x.py"])

    def test_the_overlay_manifest_reads_the_recipe_cache_mount(self) -> None:
        # The recipe's cache mount names {checkout}; formatting it with {home} alone raised KeyError.
        config = lab.spark.read_cluster("config/cluster.json", "tp3-triangle")
        self.assertEqual(lab.overlay_manifest(config), [])


class KernelLabTest(unittest.TestCase):
    CANDIDATE = {"image": "img:tag", "env": {"TILELANG_AUTOTUNE": "0"}, "argv": ["/r/replay.py", "/cap"],
                 "mounts": [["~/captures", "/cap"]], "source_root": "/opt/spark3/candidate"}

    def test_overlay_files_mount_at_the_candidate_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            vllm = bundle / "overlay" / "vllm" / "models" / "deepseek_v4_1" / "tilelang_layers.py"
            vllm.parent.mkdir(parents=True)
            vllm.write_text("")
            command = lab.bundle_command(bundle, self.CANDIDATE, bundle / "out")
        joined = " ".join(command)
        self.assertIn(":/opt/spark3/candidate/vllm/vllm/models/deepseek_v4_1/tilelang_layers.py:ro", joined)
        self.assertIn("TILELANG_AUTOTUNE=0", command)
        self.assertEqual(command[-3:], ["img:tag", "/r/replay.py", "/cap"])

    def test_display_carveout_bundles_do_not_mount_drm_card(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            plain = lab.bundle_command(bundle, self.CANDIDATE, bundle / "out")
            carveout = lab.bundle_command(bundle, dict(self.CANDIDATE, display_carveout=True), bundle / "out")
        # 1120 allocates display carve-out weights via RM /dev/nvidiactl (--gpus all), not /dev/dri/card0.
        for command in (plain, carveout):
            self.assertIn("--gpus", command)
            self.assertFalse([arg for arg in command if "dri" in arg or "226" in arg])
        serving_tp3 = lab.spark.read_cluster("config/cluster.json", "tp3-triangle")
        self.assertTrue(lab.spark.carveout_weights_enabled(serving_tp3))
        self.assertIn("--gpus=all", serving_tp3["container"]["docker_run_args"])
        self.assertFalse([arg for arg in serving_tp3["container"]["docker_run_args"] if "dri" in arg or "226" in arg])

    def test_io_uring_bundles_get_the_serving_io_uring_allowance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            plain = lab.bundle_command(bundle, self.CANDIDATE, bundle / "out")
            uring = lab.bundle_command(bundle, dict(self.CANDIDATE, io_uring=True), bundle / "out")
        self.assertFalse([arg for arg in plain if "seccomp" in arg or "memlock" in arg])
        serving = json.loads((ROOT / "config/cluster.json").read_text())["container"]["docker_run_args"]
        for arg in ("--security-opt=seccomp=unconfined", "--ulimit=memlock=-1:-1"):
            self.assertIn(arg, uring)
            self.assertIn(arg, serving)

    def test_verdict_passes_only_invariant_and_bit_equal(self) -> None:
        good = [json.dumps({"op": "mhc production layer 1 pre", "groups": 2}),
                json.dumps({"op": "mhc candidate layer 1 pre", "groups": 1}),
                json.dumps({"bits": "tf32x-a vs tf32-s40 layer 1 pre", "equal_at": [1, 2], "differs_at": []}),
                json.dumps({"timing_us": "candidate layer 1 pre", "1": 10.0})]
        self.assertTrue(lab.verdict_from_lines(good, self.CANDIDATE)["passed"])
        variant = good + [json.dumps({"op": "mhc tf32x-b layer 1 pre", "groups": 2})]
        self.assertEqual(lab.verdict_from_lines(variant, self.CANDIDATE)["batch_variant"],
                         ["mhc tf32x-b layer 1 pre"])
        unequal = good + [json.dumps({"bits": "x vs y", "equal_at": [1], "differs_at": [2]})]
        self.assertFalse(lab.verdict_from_lines(unequal, self.CANDIDATE)["passed"])
        crashed = good + ["Traceback (most recent call last):"]
        self.assertFalse(lab.verdict_from_lines(crashed, self.CANDIDATE)["passed"])
        self.assertFalse(lab.verdict_from_lines([], self.CANDIDATE)["passed"])

    def test_suite_bundles_pass_on_passing_tests_only(self) -> None:
        suite = dict(self.CANDIDATE, verdict="exit")
        good = ["tests/kernels/moe/test_x.py ....", "===== 18 passed, 1 warning in 40.2s ====="]
        verdict = lab.verdict_from_lines(good, suite)
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["summary"], "18 passed, 1 warning in 40.2s")
        failed = ["FAILED tests/kernels/moe/test_x.py::test_a[1] - AssertionError: rows differ",
                  "===== 1 failed, 17 passed in 41.0s ====="]
        verdict = lab.verdict_from_lines(failed, suite)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["failed"], ["tests/kernels/moe/test_x.py::test_a[1]"])
        for lines in ([], ["0 passed"], ["===== 3 skipped in 1.0s ====="], ["===== 2 passed, 1 error in 3.0s ====="]):
            with self.subTest(lines=lines):
                self.assertFalse(lab.verdict_from_lines(lines, suite)["passed"])
        a = dict(lab.verdict_from_lines(failed, suite), bundle="b")
        self.assertFalse(lab.verdicts_agree([a, dict(lab.verdict_from_lines(good, suite), bundle="b")]))
        self.assertTrue(lab.verdicts_agree([a, dict(a, node="dgx4")]))

    def test_status_bundles_pass_on_their_exit_status(self) -> None:
        # A gated benchmark prints no pytest summary; kernel_local fails it on a non-zero exit.
        script = dict(self.CANDIDATE, verdict="status")
        self.assertTrue(lab.verdict_from_lines(['{"decode c1": {"tokens": 6}}'], script)["passed"])
        self.assertTrue(lab.verdict_from_lines([], script)["passed"])
        self.assertFalse(lab.verdict_from_lines(['{"decode c1": {"tokens": 6}}'],
                                                dict(script, verdict="exit"))["passed"])

    def test_nodes_must_agree_on_groups_and_bits(self) -> None:
        a = {"bundle": "b", "groups": [{"op": "x", "groups": 1}], "bits": [{"bits": "p", "differs_at": []}]}
        b = dict(a, node="dgx2")
        self.assertTrue(lab.verdicts_agree([a, b]))
        c = dict(a, groups=[{"op": "x", "groups": 2}])
        self.assertFalse(lab.verdicts_agree([a, c]))


class AnalysisTest(unittest.TestCase):
    def test_summary_counts_rows_and_cross_boot_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            records = [
                {"request": "a-r0", "against": "a-r0-bootB", "rows_compared": 10, "rows_differing": 0,
                 "outputs_equal": True},
                {"request": "a-r0", "against": "a-r1", "rows_compared": 5, "rows_differing": 0,
                 "outputs_equal": True},
                {"request": "a-r0", "rows": 12, "recomputed_mismatch": []},
            ]
            (out / "analysis4-scenarios-dgx1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            summary = lab.summarize_analysis(out)
            self.assertTrue(summary["passed"])
            entry = summary["analysis4-scenarios-dgx1"]
            self.assertEqual((entry["pairs"], entry["rows"], entry["cross_boot_pairs"]), (2, 15, 1))
            records[1]["rows_differing"] = 3
            (out / "analysis4-scenarios-dgx1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            self.assertFalse(lab.summarize_analysis(out)["passed"])

    def test_no_analysis_files_is_not_a_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(lab.summarize_analysis(Path(directory))["passed"])


class TransferRouteTest(unittest.TestCase):
    def test_bulk_copies_prefer_the_transfer_host(self) -> None:
        nodes = {"ssh_user": "swank"}
        target = lab.spark.transfer_target
        self.assertEqual(target(nodes, {"name": "dgx3", "transfer_host": "dgx3-cx7"}), "swank@dgx3-cx7")
        self.assertEqual(target(nodes, {"name": "dgx2"}), "swank@dgx2")


class StepFailureTest(unittest.TestCase):
    def test_required_suite_stops_before_another_suite_or_boot(self) -> None:
        for required in (False, True):
            with self.subTest(required=required), tempfile.TemporaryDirectory() as directory:
                steps = [{"kind": "cli", "label": "first", "argv": ["bench"], "suite": "release-tp3",
                          "fail_on_suite_error": required}, {"kind": "sync"}]
                with mock.patch.object(lab, "ROOT", Path(directory)), \
                        mock.patch.object(lab, "plan", return_value=steps), \
                        mock.patch.object(lab, "read_hold", return_value={"holder": "test"}), \
                        mock.patch.object(lab, "hold_is_ours", return_value=True), \
                        mock.patch.object(lab, "window_should_close", return_value=None), \
                        mock.patch.object(lab, "beat"), \
                        mock.patch.object(lab, "production_configuration", return_value=({"host": {"home": "/h"}}, {}, {})), \
                        mock.patch.object(lab, "plan_problems", return_value=[]), \
                        mock.patch.object(lab, "Telemetry", return_value=contextlib.nullcontext()), \
                        mock.patch.object(lab, "spark_cli", return_value=1), \
                        mock.patch.object(lab, "save_engine_logs"), \
                        mock.patch.object(lab, "sync_checkouts", return_value=True) as later, \
                        mock.patch.object(lab, "checkout_commit", return_value=lab.COMMIT_AT_START), \
                        mock.patch.object(lab, "window_close", return_value=True) as close, \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = lab.execute({"experiment": "experiments/x", "run": "r", "jobs": []},
                                       dry=False, keep_open=True)
                self.assertEqual(code, int(required))
                self.assertEqual(later.call_count, int(not required))
                self.assertEqual(close.call_count, int(required))

    def test_a_step_that_raises_fails_the_run_and_closes_the_window(self) -> None:
        for error in (RuntimeError, SystemExit):
            with self.subTest(error=error.__name__):
                self.step_raises(error)

    def step_raises(self, error) -> None:
        spec = {"experiment": "experiments/2026-09-29-determinism", "run": "t0",
                "jobs": [{"kind": "kernel", "bundles": [{"bundle": "b/mhc", "node": "dgx2"}]}]}
        with mock.patch.object(lab, "read_hold", return_value={"holder": "test"}), \
                mock.patch.object(lab, "hold_is_ours", return_value=True), \
                mock.patch.object(lab, "window_should_close", return_value=None), \
                mock.patch.object(lab, "beat"), \
                mock.patch.object(lab, "production_configuration", return_value=({"host": {"home": "/h"}}, {}, {})), \
                mock.patch.object(lab, "running_anywhere", return_value=False), \
                mock.patch.object(lab, "run_kernel_bundles", side_effect=error("cannot read dgx3")), \
                mock.patch.object(lab, "window_close", return_value=True) as close, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = lab.execute(spec, dry=False, keep_open=True)
        self.assertEqual(code, 1)
        close.assert_called_once()
        self.assertIn(f"raised {error.__name__}: cannot read dgx3", close.call_args.args[0])


    def test_a_failing_bench_ends_the_job_before_its_scripts(self) -> None:
        spec = {"experiment": "experiments/x", "run": "t1",
                "jobs": [{"kind": "measure", "profile": "lean", "arms": [{"config": "a.json", "label": "a"}]}]}
        with mock.patch.object(lab, "read_hold", return_value={"holder": "test"}), \
                mock.patch.object(lab, "hold_is_ours", return_value=True), \
                mock.patch.object(lab, "window_should_close", return_value=None), \
                mock.patch.object(lab, "beat"), \
                mock.patch.object(lab, "overlay_manifest", return_value=[]), \
                mock.patch.object(lab, "boot", return_value=True), \
                mock.patch.object(lab, "save_curves"), \
                mock.patch.object(lab, "spark_cli", return_value=1), \
                mock.patch.object(lab, "plan_problems", return_value=[]), \
                mock.patch.object(lab, "Telemetry", return_value=contextlib.nullcontext()), \
                mock.patch.object(lab, "run_script") as script, \
                mock.patch.object(lab.spark, "read_cluster", return_value={"container": {"mounts": [], "image": "i"}}), \
                mock.patch.object(lab, "production_configuration", return_value=(
                    {"host": {"home": "/h"}}, {"nodes": [{"name": "dgx1", "head": True, "management_ip": "1"}]}, {})), \
                mock.patch.object(lab, "window_close", return_value=True) as close, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = lab.execute(spec, dry=False, keep_open=True)
        self.assertEqual(code, 1)
        script.assert_not_called()
        self.assertIn("bench a exited 1", close.call_args.args[0])

    def test_a_failed_boot_keeps_every_node_s_log(self) -> None:
        spec = {"experiment": "experiments/x", "run": "t2",
                "jobs": [{"kind": "measure", "profile": "lean", "arms": [{"config": "a.json", "label": "a"}]}]}
        with mock.patch.object(lab, "read_hold", return_value={"holder": "test"}), \
                mock.patch.object(lab, "hold_is_ours", return_value=True), \
                mock.patch.object(lab, "window_should_close", return_value=None), \
                mock.patch.object(lab, "beat"), \
                mock.patch.object(lab, "overlay_manifest", return_value=[]), \
                mock.patch.object(lab, "boot", return_value=False), \
                mock.patch.object(lab, "save_engine_logs") as saved, \
                mock.patch.object(lab, "plan_problems", return_value=[]), \
                mock.patch.object(lab.spark, "read_cluster", return_value={"container": {"mounts": [], "image": "i"}}), \
                mock.patch.object(lab, "production_configuration", return_value=(
                    {"host": {"home": "/h"}}, {"nodes": [{"name": "dgx1", "head": True, "management_ip": "1"}]}, {})), \
                mock.patch.object(lab, "window_close", return_value=True) as close, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = lab.execute(spec, dry=False, keep_open=True)
        self.assertEqual(code, 1)
        saved.assert_called_once_with("results/private/lab/t2/boot-a", config="experiments/x/a.json")
        self.assertIn("boot of experiments/x/a.json failed", close.call_args.args[0])

    def test_a_sampled_boot_records_its_memory_even_when_it_fails(self) -> None:
        spec = {"experiment": "experiments/x", "run": "t3",
                "jobs": [{"kind": "measure", "profile": "lean",
                          "arms": [{"config": "a.json", "label": "a", "startup_memory": True}]}]}
        order = []
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "ROOT", Path(directory)), \
                mock.patch.object(lab, "read_hold", return_value={"holder": "test"}), \
                mock.patch.object(lab, "hold_is_ours", return_value=True), \
                mock.patch.object(lab, "window_should_close", return_value=None), \
                mock.patch.object(lab, "beat"), \
                mock.patch.object(lab, "overlay_manifest", return_value=[]), \
                mock.patch.object(lab, "start_memory_samplers", side_effect=lambda prefix: order.append(("start", prefix)) or ["s"]), \
                mock.patch.object(lab, "boot", side_effect=lambda config, keep_kv_cache: order.append(("boot", config)) or False), \
                mock.patch.object(lab, "stop_memory_samplers", side_effect=lambda samplers: order.append(("stop", samplers))
                                  or {"dgx1": {"samples": 2, "min_available_gib": 5.2, "max_cached_gib": 0.4}}), \
                mock.patch.object(lab, "save_engine_logs"), \
                mock.patch.object(lab, "plan_problems", return_value=[]), \
                mock.patch.object(lab.spark, "read_cluster", return_value={"container": {"mounts": [], "image": "i"}}), \
                mock.patch.object(lab, "production_configuration", return_value=(
                    {"host": {"home": "/h"}}, {"nodes": [{"name": "dgx1", "head": True, "management_ip": "1"}]}, {})), \
                mock.patch.object(lab, "window_close", return_value=True), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            code = lab.execute(spec, dry=False, keep_open=True)
            written = json.loads((Path(directory) / "results/private/determinism/t3/startup-memory-a.json").read_text())
        self.assertEqual(code, 1)
        self.assertEqual([event for event, _ in order], ["start", "boot", "stop"])
        self.assertEqual(order[0][1].name, "startup-memory-a")
        self.assertEqual(order[2][1], ["s"])
        self.assertEqual(written["dgx1"]["min_available_gib"], 5.2)
        self.assertIn("dgx1: lowest MemAvailable 5.2 GiB during the boot, page cache up to 0.4 GiB", out.getvalue())

    def test_the_lean_bench_does_not_override_its_live_check(self) -> None:
        self.assertNotIn("--allow-mismatch", lab.BENCH_BASE)


class AnalysisFailureTest(unittest.TestCase):
    """A validate run whose analysis found differences fails the run, like a raised step.

    ``execute`` collects ``failed`` only where a handler breaks, so an analyze step that only
    logged PASSED/DIFFERENCES left a run that found differences exiting 0 (and its queue job
    recorded as done). The analyzer's own pass flag is the evidence; it is not a self-report.
    """

    def _execute(self, passed, close_on_failure=True, later_step=True):
        steps = [{"kind": "analyze", "out": "results/private/lab/r", "dirs": ["c8"], "config": "c.json"}]
        if later_step:
            steps.append({"kind": "sync"})
        closed, ran = [], []
        with mock.patch.object(lab, "plan", return_value=steps), \
                mock.patch.object(lab, "read_hold", return_value={"holder": "test"}), \
                mock.patch.object(lab, "hold_is_ours", return_value=True), \
                mock.patch.object(lab, "window_should_close", return_value=None), \
                mock.patch.object(lab, "beat"), \
                mock.patch.object(lab, "production_configuration", return_value=({"host": {"home": "/h"}}, [], None)), \
                mock.patch.object(lab, "analyze", return_value={"passed": passed}), \
                mock.patch.object(lab, "sync_checkouts", side_effect=lambda: ran.append("sync") or True), \
                mock.patch.object(lab, "window_close",
                                  side_effect=lambda reason, dry=False: closed.append(reason)):
            code = lab.execute({"experiment": "experiments/x", "run": "r", "jobs": []}, dry=False,
                               keep_open=True, close_on_failure=close_on_failure)
        return code, closed, ran

    def test_analysis_differences_fail_the_run(self) -> None:
        code, closed, _ = self._execute(passed=False)
        self.assertEqual(code, 1)
        self.assertEqual(len(closed), 1)
        self.assertIn("found differences", closed[0])

    def test_analysis_differences_stop_the_run_before_the_next_step(self) -> None:
        # Without the break the run would exit 1 only at the end, having already run the steps
        # that follow a validation nobody should trust.
        _, _, ran = self._execute(passed=False)
        self.assertEqual(ran, [])

    def test_analysis_differences_keep_the_window_open_for_the_queue(self) -> None:
        code, closed, _ = self._execute(passed=False, close_on_failure=False)
        self.assertEqual(code, 1)
        self.assertEqual(closed, [])

    def test_a_passing_analysis_lets_the_run_continue(self) -> None:
        code, closed, ran = self._execute(passed=True)
        self.assertEqual(code, 0)
        self.assertEqual(closed, [])
        self.assertEqual(ran, ["sync"])


class FabricTest(unittest.TestCase):
    def test_plan_stops_serving_then_runs_on_every_node(self):
        steps = lab.plan({"experiment": "experiments/x", "run": "r", "jobs": [
            {"kind": "fabric", "config": "arm.json", "script": "bench.py", "args": ["--rows", 205]}]})
        self.assertEqual([s["kind"] for s in steps], ["stop", "fabric"])
        self.assertEqual(steps[1]["config"], "experiments/x/arm.json")
        self.assertEqual(steps[1]["script"], "experiments/x/bench.py")  # a bare name is the experiment's
        self.assertEqual(steps[1]["args"], ["--rows", "205"])
        self.assertEqual(steps[1]["label"], "bench")

    def test_command_is_the_probe_container_with_the_arm_mounts(self):
        cluster = {"container": {"image": "img", "mounts": [["{home}/o/a.py", "/opt/a.py", "ro"]]},
                   "host": {"home": "/h"}}
        probe = ["docker", "run", "--env", "A=1", "--volume", "/repo/scripts/probe_collectives.py:/probe.py:ro",
                 "img", "--signal=TERM", "600s", "python3", "/probe.py", "--rank", "1", "--world-size", "4",
                 "--master-addr", "m", "--master-port", "29581"]
        with mock.patch.object(lab.spark, "collective_probe_command", return_value=probe), \
                mock.patch.object(lab.spark, "repository_path", return_value="/repo"), \
                mock.patch.object(lab.spark.topology, "transport", return_value="oneshot-ring4"):
            command = lab.fabric_command(cluster, {}, {}, "exp/bench.py", ["--rows", "205"])
        self.assertEqual(command, [
            "docker", "run", "--env", "A=1", "--volume", "/repo/exp/bench.py:/fabric.py:ro",
            "--volume", "/h/o/a.py:/opt/a.py:ro", "img", "--signal=TERM", "600s",
            "python3", "/fabric.py", "--rank", "1", "--world-size", "4", "--master-addr", "m",
            "--master-port", "29581", "--rows", "205"])

    def test_environment_overrides_the_arms_variables(self):
        cluster = {"container": {"image": "img", "mounts": []}, "host": {"home": "/h"}}
        probe = ["docker", "run", "--env", "A=1", "--env", "B=2", "img", "python3", "/probe.py", "--rank", "0"]
        with mock.patch.object(lab.spark, "collective_probe_command", return_value=probe), \
                mock.patch.object(lab.spark, "repository_path", return_value="/repo"), \
                mock.patch.object(lab.spark.topology, "transport", return_value="oneshot-ring4"):
            command = lab.fabric_command(cluster, {}, {}, "s.py", [], {"B": "3", "C": "4"})
        self.assertEqual(command, ["docker", "run", "--env", "A=1", "--env", "B=3", "--env", "C=4", "img",
                                   "python3", "/fabric.py", "--rank", "0"])


class ImageAndBenchTest(unittest.TestCase):
    def test_image_job_stops_serving_then_builds_and_copies(self):
        steps = lab.plan({"experiment": "experiments/x", "run": "r", "jobs": [
            {"kind": "image", "config": "arm.json", "node": "dgx4", "copies": [["dgx4", "10.14.1.1"]]}]})
        self.assertEqual([s["kind"] for s in steps], ["stop", "image"])
        self.assertEqual(steps[1]["config"], "experiments/x/arm.json")
        self.assertEqual(steps[1]["copies"], [["dgx4", "10.14.1.1"]])

    def test_bench_args_replace_the_screen_bench(self):
        steps = lab.plan({"experiment": "experiments/x", "run": "r", "jobs": [
            {"kind": "measure", "extras": [], "bench_args": ["--suites", "quality,decode", "--concurrency", "1,16"],
             "arms": [{"config": "a.json", "label": "a"}]}]})
        bench = next(s for s in steps if s["kind"] == "cli")["argv"]
        self.assertEqual(bench[:7], ["--cluster-config", "experiments/x/a.json", "bench", "--suites",
                                     "quality,decode", "--concurrency", "1,16"])
        self.assertNotIn("--allow-mismatch", bench)


class ReleaseProfileTest(unittest.TestCase):
    def test_release_profile_builds_its_bench_and_table(self) -> None:
        spec = {"experiment": "experiments/x", "run": "rel", "jobs": [{
            "kind": "measure", "profile": "release", "bracket": False,
            "arms": [{"config": "base.json", "label": "base"}, {"config": "cand.json", "label": "cand"}]}]}
        steps = lab.plan(spec)
        bench = [s for s in steps if s["kind"] == "cli"]
        self.assertEqual(len(bench), 2)
        self.assertIn("quality,decode,prefill", bench[0]["argv"])
        self.assertEqual(steps[-1]["argv"][:4], ["scripts/release_table.py", "rel", "base", "cand"])
        stems = {s["out"].rsplit("/", 1)[1] for s in steps if s["kind"] == "script"}
        for stem in ("determinism", "sweep", "c1-distinct", "c4-distinct", "c8-distinct", "c16-distinct",
                     "c32-distinct", "ttft", "mixed"):
            self.assertIn(f"{stem}-cand.jsonl", stems)

    def test_release_prefill_sizes_fit_a_1m_profile(self) -> None:
        args = lab.PROFILES["release"]["bench_args"]
        sizes = [int(x) for x in args[args.index("--prefill-sizes") + 1].split(",")]
        self.assertTrue(all(size < 1048576 - 64 for size in sizes))
        self.assertIn(1000000, sizes)

    def test_release_table_judges_against_the_first_arm(self) -> None:
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            det = root / "results/private/determinism/rel"
            det.mkdir(parents=True)
            for arm, tps, prefill in (("base", 200.0, 5000.0), ("cand", 220.0, 5005.0)):
                bench = root / f"results/private/bench/rel-{arm}"
                bench.mkdir(parents=True)
                (bench / "bench.json").write_text(json.dumps({"suites": {
                    "quality": {"passed": 5, "runs": [1, 2, 3, 4, 5], "ok": True},
                    "prefill": {"points": {"32768": {"prefill_tps": {"n": 3, "mean": prefill, "sd": 10.0}}}},
                    "decode": {"points": {}}}}))
                (det / f"c16-distinct-{arm}.jsonl").write_text(json.dumps(
                    {"summary": "c16", "tps_mean": tps, "ci95_pct": 2.0}) + "\n")
                (det / f"sweep-{arm}.jsonl").write_text("".join(
                    json.dumps({"prompt": p, "tps": 80.0 + p + (5 if arm == "cand" else 0),
                                "accepted_per_draft": 1.5}) + "\n" for p in range(16)))
                # Twelve prompts in turn whose speeds differ by text (±20%); the candidate is
                # 1.5% faster on each, within 0.1%. Unpaired, the text hides it.
                speeds = [70.0 * (1 + 0.04 * ((k * 5) % 11 - 5)) * (1.015 + 0.001 * (k % 3 - 1) if arm == "cand" else 1)
                          for k in range(12)]
                mean = statistics.fmean(speeds)
                (det / f"c1-distinct-{arm}.jsonl").write_text("".join(
                    json.dumps({"sample": k, "streams": 1, "tps": v}) + "\n" for k, v in enumerate(speeds)) + json.dumps(
                    {"summary": "c1", "tps_mean": mean,
                     "ci95_pct": 100 * 2.2 * statistics.stdev(speeds) / math.sqrt(12) / mean}) + "\n")
            out = subprocess.run([sys.executable, str(ROOT / "scripts/release_table.py"), "rel", "base", "cand"],
                                 cwd=root, text=True, capture_output=True, check=True).stdout
        self.assertIn("16 different prompts at once tok/s", out)
        self.assertRegex(out, r"16 different prompts at once tok/s.*\+10\.0%.*faster")
        self.assertRegex(out, r"32,768 tokens.*same")
        self.assertRegex(out, r"acceptance sweep tok/s.*paired over 16 prompts.*faster")
        self.assertRegex(out, r"1 stream tok/s, paired\s+over 12 prompts:\s+\+1\.5\d% ±0\.\d\d%, margin 0\.3\d%.*faster")
        self.assertRegex(out, r"1 stream, 12 prompts in turn tok/s.*\+1\.5%.*same")
        self.assertIn("5/5", out)


class ReleaseTP3ProfileTest(unittest.TestCase):
    def test_release_tp3_stays_within_tp3_limits(self) -> None:
        args = lab.PROFILES["release-tp3"]["bench_args"]
        self.assertEqual(args[args.index("--concurrency") + 1], "1,2,4,8")
        sizes = [int(x) for x in args[args.index("--prefill-sizes") + 1].split(",")]
        self.assertTrue(all(size < 1048576 - 64 for size in sizes))
        self.assertIn(1000000, sizes)
        stems = [extra[2] for extra in lab.PROFILES["release-tp3"]["extras"]]
        self.assertNotIn("c16-distinct", stems)
        self.assertNotIn("c32-distinct", stems)
        self.assertIn("c8-distinct", stems)
        self.assertEqual(lab.PROFILES["release-tp3"]["table"], "scripts/release_table.py")


class OverlayArmTest(unittest.TestCase):
    """The lab reads every arm resolved: an overlay arm has no container or serve_args of its own."""

    def test_the_lab_reads_overlay_arms_resolved(self) -> None:
        files = {"arm.json": {"extends": {"config": "config/cluster.json", "shape": "tp4-ring"},
                              "set": {"container": {"image": "spark-ds41f:overlay"}}}}
        read = lab.spark.read_json
        with mock.patch.object(lab.spark, "read_json", lambda path: files[path] if path in files else read(path)):
            arm = lab.spark.read_cluster("arm.json")
            self.assertEqual(arm["container"]["image"], "spark-ds41f:overlay")
            self.assertTrue(arm["container"]["mounts"])
            files["profiled.json"] = {
                "extends": {"config": "arm.json"},
                "set": {"serve_args": [*arm["serve_args"], "--profiler-config",
                                       json.dumps({"torch_profiler_dir": "/cache/profile"})]}}
            self.assertEqual(lab.profiler_dir("profiled.json"), "/cache/profile")


class ServingNameTest(unittest.TestCase):
    """The serving container is named by its profile: dsv41-karmic-kraken before the rename to
    spark-ds41f, spark-ds41f after it. The lab reads the name from the profile it acts on, and
    a boot or a stop never leaves an engine serving under the other name."""

    PREVIOUS = "experiments/2026-10-22-spark-ds41f-1022/spark-ds41f-1022-tp4-dev.json"
    HEAD = {"ssh_user": "u", "nodes": [{"name": "dgx1", "head": True, "rank": 0}]}

    def setUp(self) -> None:
        lab.PRODUCTION_CONFIG = lab.spark.DEFAULT_CLUSTER_CONFIG
        read = lab.spark.read_json
        renamed = {"extends": {"config": self.PREVIOUS}, "set": {"container": {"name": "spark-ds41f"}}}
        self.read = mock.patch.object(lab.spark, "read_json",
                                      lambda path: copy.deepcopy(renamed) if path == "renamed.json" else read(path))
        self.read.start()
        self.addCleanup(self.read.stop)

    def test_the_name_comes_from_the_profile(self) -> None:
        self.assertEqual(lab.container_name(), lab.spark.read_cluster("config/cluster.json")["container"]["name"])
        self.assertEqual(lab.container_name(self.PREVIOUS), "dsv41-karmic-kraken")
        self.assertEqual(lab.container_name("renamed.json"), "spark-ds41f")

    def test_the_gpu_guard_sees_every_serving_name(self) -> None:
        with mock.patch.object(lab.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "abc\n", "")) as run:
            self.assertTrue(lab.container_running())
        command = run.call_args.args[0]
        configured = lab.container_name()
        for pattern in (f"name=^{configured}$", "name=^spark-ds41f$", "name=^dsv41-"):
            self.assertIn(pattern, command)
        with mock.patch.object(lab.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
            self.assertFalse(lab.container_running())

    def test_an_engine_left_on_another_node_is_seen(self) -> None:
        nodes = {"ssh_user": "u", "nodes": [{"name": f"dgx{i + 1}", "head": i == 0, "rank": i} for i in range(3)]}
        for answers, running in (((0, ""), (0, "")), False), (((0, ""), (0, "abc\n")), True), (((0, ""), (255, "")), True):
            with self.subTest(answers=answers), \
                    mock.patch.object(lab, "nodes_config", return_value=nodes), \
                    mock.patch.object(lab, "container_running", return_value=False), \
                    mock.patch.object(lab.spark, "run_probe",
                                      side_effect=[subprocess.CompletedProcess([], *answer) for answer in answers]) as probe:
                self.assertEqual(lab.running_anywhere(), running)
                self.assertEqual([call.args[1]["name"] for call in probe.call_args_list], ["dgx2", "dgx3"])

    def ps(self, output: str):
        return mock.patch.object(lab.spark, "run_ssh", return_value=subprocess.CompletedProcess([], 0, output, ""))

    def test_a_boot_stops_an_engine_under_the_other_name_with_its_own_profile(self) -> None:
        with self.ps(f"dsv41-karmic-kraken\t{self.PREVIOUS}\n"), \
                mock.patch.object(lab, "nodes_config", return_value=self.HEAD), \
                mock.patch.object(lab.spark, "configuration", return_value=({}, self.HEAD, {})), \
                mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(lab.boot("renamed.json"))
        self.assertEqual([call.args for call in cli.call_args_list], [
            ("--cluster-config", self.PREVIOUS, "cluster", "stop", "--apply", "--parallel"),
            ("--cluster-config", "renamed.json", "cluster", "start", "--replace", "--change-shape",
             "--empty-kv-cache", "--apply")])

    def test_its_own_name_is_left_to_replace(self) -> None:
        with self.ps(f"dsv41-karmic-kraken\t{self.PREVIOUS}\n"), \
                mock.patch.object(lab, "nodes_config", return_value=self.HEAD), \
                mock.patch.object(lab.spark, "configuration", return_value=({}, self.HEAD, {})), \
                mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(lab.boot(self.PREVIOUS))
        self.assertEqual([call.args[3] for call in cli.call_args_list], ["start"])

    def test_an_engine_that_records_no_profile_stops_the_boot(self) -> None:
        with self.ps("dsv41-karmic-kraken\t\n"), \
                mock.patch.object(lab, "nodes_config", return_value=self.HEAD), \
                mock.patch.object(lab.spark, "configuration", return_value=({}, self.HEAD, {})), \
                mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertFalse(lab.boot("renamed.json"))
        cli.assert_not_called()
        self.assertIn("dsv41-karmic-kraken is serving and records no profile", out.getvalue())

    RING = {"ssh_user": "u", "nodes": [{"name": "dgx1", "head": True, "rank": 0},
                                       {"name": "dgx2", "head": False, "rank": 1},
                                       {"name": "dgx3", "head": False, "rank": 2}]}

    def ranks(self, output: str):
        """``docker ps`` on each node: nothing on the head (a dead arm's head container has
        exited), ``output`` on every rank."""
        def run(nodes, node, *command):
            return subprocess.CompletedProcess([], 0, "" if node["head"] else output, "")
        return mock.patch.object(lab.spark, "run_ssh", side_effect=run)

    def test_a_dead_arms_ranks_are_stopped_before_production_starts(self) -> None:
        with self.ranks(f"dsv41-karmic-kraken\t{self.PREVIOUS}\n"), \
                mock.patch.object(lab, "nodes_config", return_value=self.RING), \
                mock.patch.object(lab.spark, "configuration", return_value=({}, self.RING, {})), \
                mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(lab.boot(lab.spark.DEFAULT_CLUSTER_CONFIG))
        self.assertEqual([call.args for call in cli.call_args_list], [
            ("--cluster-config", self.PREVIOUS, "cluster", "stop", "--apply", "--parallel"),
            ("--cluster-config", lab.spark.DEFAULT_CLUSTER_CONFIG, "cluster", "start", "--replace",
             "--change-shape", "--empty-kv-cache", "--apply")])
        self.assertIn(f"dsv41-karmic-kraken is serving (started from {self.PREVIOUS})", out.getvalue())

    def test_a_rank_that_records_no_profile_still_stops_the_boot(self) -> None:
        with self.ranks("dsv41-karmic-kraken\t\n"), \
                mock.patch.object(lab, "nodes_config", return_value=self.RING), \
                mock.patch.object(lab.spark, "configuration", return_value=({}, self.RING, {})), \
                mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertFalse(lab.boot(lab.spark.DEFAULT_CLUSTER_CONFIG))
        cli.assert_not_called()
        self.assertIn("dsv41-karmic-kraken is serving and records no profile", out.getvalue())

    def test_a_stop_also_stops_an_arm_under_another_name(self) -> None:
        lab.PRODUCTION_CONFIG = "renamed.json"
        with self.ps(f"dsv41-karmic-kraken\t{self.PREVIOUS}\n"), \
                mock.patch.object(lab, "nodes_config", return_value=self.HEAD), \
                mock.patch.object(lab, "spark_cli", return_value=0) as cli, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(lab.stop_cluster(remove=True))
        self.assertEqual([call.args for call in cli.call_args_list], [
            ("--cluster-config", "renamed.json", "cluster", "stop", "--remove", "--apply", "--parallel"),
            ("--cluster-config", self.PREVIOUS, "cluster", "stop", "--remove", "--apply", "--parallel")])

    def test_telemetry_and_logs_follow_the_booted_arm(self) -> None:
        process = mock.Mock()
        process.communicate.return_value = ("", "")
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(lab, "ROOT", Path(directory)), mock.patch.object(lab, "log"), \
                mock.patch.object(lab, "GPU_CLOCKS_MARKER", Path(directory) / "none.json"), \
                mock.patch.object(lab, "nodes_config", return_value=self.HEAD), \
                mock.patch.object(lab.spark, "ssh_options", return_value=[]), \
                mock.patch.object(lab.subprocess, "Popen", return_value=process) as popen:
            with lab.Telemetry("results/n/out.jsonl", "renamed.json"):
                pass
            sampler = next(call.args[0] for call in popen.call_args_list if "python3" in call.args[0])
            self.assertEqual(sampler[-3:], ["-", "spark-ds41f", "21600"])
            with self.ps("log\n") as ssh:
                lab.save_engine_logs("results/n/out.jsonl", config=self.PREVIOUS)
            self.assertEqual(ssh.call_args.args[2:], ("docker", "logs", "--tail", "4000", "dsv41-karmic-kraken"))

    def test_a_validate_job_inventories_its_own_arm(self) -> None:
        step = next(s for s in lab.plan(SPEC) if s["kind"] == "fresh_inventory")
        self.assertEqual(step["config"], "experiments/2026-09-29-determinism/cluster-detm-r5o-ref4d-b4144-trace8.json")


class SourceRootTest(unittest.TestCase):
    """Kernel-lab bundles mount over the image's own source root: /opt/spark-ds41f/candidate
    after the rename, /opt/spark3/candidate in the images before it."""

    def inspect(self, root: str):
        env = [f"PYTHONPATH={root}/vllm", "PATH=/usr/bin"]
        return mock.patch.object(lab.subprocess, "run",
                                 return_value=subprocess.CompletedProcess([], 0, json.dumps(env) + "\n", ""))

    def command(self, candidate: dict, root: str) -> list[str]:
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            overlay = bundle / "overlay" / "vllm" / "models" / "x.py"
            overlay.parent.mkdir(parents=True)
            overlay.write_text("")
            with self.inspect(root):
                return lab.bundle_command(bundle, {"image": "img:tag", "argv": ["t.py"], **candidate}, bundle / "out")

    def test_each_image_gets_its_own_root(self) -> None:
        for root in lab.SOURCE_ROOTS:
            with self.subTest(root=root):
                command = self.command({}, root)
                self.assertTrue(any(arg.endswith(f":{root}/vllm/vllm/models/x.py:ro") for arg in command))
                self.assertEqual(command[command.index("-w") + 1], f"{root}/vllm")
                relative = self.command({"workdir": "vllm"}, root)
                self.assertEqual(relative[relative.index("-w") + 1], f"{root}/vllm")
        # A bundle recorded with an absolute directory keeps it.
        fixed = self.command({"workdir": "/opt/spark3/candidate/vllm"}, "/opt/spark-ds41f/candidate")
        self.assertEqual(fixed[fixed.index("-w") + 1], "/opt/spark3/candidate/vllm")

    def test_an_image_without_a_known_root_is_refused(self) -> None:
        with self.inspect("/opt/other"), self.assertRaises(SystemExit):
            lab.image_source_root("img:tag")

    def test_release_test_bundles_run_in_the_image_s_vllm_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"files": {}}))
            loader = importlib.machinery.SourceFileLoader("release_tests", str(ROOT / "scripts" / "release_tests.py"))
            module = importlib.util.module_from_spec(importlib.util.spec_from_loader("release_tests", loader))
            loader.exec_module(module)
            with contextlib.redirect_stdout(io.StringIO()):
                module.bundle(str(manifest), "img:tag", str(Path(directory) / "b"), "x")
            candidate = json.loads((Path(directory) / "b" / "candidate.json").read_text())
        self.assertEqual(candidate["workdir"], "vllm")


class WindowCloseConcurrencyTest(unittest.TestCase):
    """window_close(), beat(), execute() and watchdog() serialize around the hold file (#1224)."""

    def setUp(self) -> None:
        patcher = mock.patch.object(lab, "PRODUCTION_CONFIG", lab.spark.DEFAULT_CLUSTER_CONFIG)
        patcher.start()
        self.addCleanup(patcher.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        for name, file in (
            ("HOLD", "spark-hold.json"),
            ("HOLD_LOCK", "spark-hold.lock"),
            ("LEGACY_HOLD", "spark3-hold.json"),
            ("REQUEST", "spark-request.json"),
            ("LEGACY_REQUEST", "spark3-request.json"),
        ):
            p = mock.patch.object(lab, name, self.state / file)
            p.start()
            self.addCleanup(p.stop)

    def _write_hold(self, window: str = "w1", heartbeat_at: float = 1_000_000.0) -> dict:
        hold = lab.new_hold(0, "test", at=heartbeat_at)
        hold["window"] = window
        lab.write_json_atomic(lab.HOLD, hold)
        return hold

    def test_slow_window_close_refreshes_heartbeat_and_blocks_concurrent_watchdog(self) -> None:
        hold = self._write_hold(window="dgx1-1000", heartbeat_at=1_000_000.0)
        initial_beat = hold["heartbeat"]
        restores: list[str] = []
        watchdog_thread: list[threading.Thread] = []

        def slow_restore(dry: bool = False) -> bool:
            restores.append("close")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                current = lab.read_hold()
                if current and current.get("heartbeat") != initial_beat:
                    break
                time.sleep(0.01)
            else:
                raise AssertionError("window_close did not refresh heartbeat during restore")
            # Simulate a watchdog that already read the pre-close stale timestamp and now
            # tries to close the same window while restore_production is still in flight.
            orig_close = lab.window_close
            with mock.patch.object(
                lab,
                "window_close",
                side_effect=lambda reason, dry=False, **kw: orig_close(reason, dry=dry, **kw),
            ):
                t = threading.Thread(
                    target=lambda: lab.window_close(
                        "watchdog: stale heartbeat",
                        expected_window=hold["window"],
                        stale_heartbeat=initial_beat,
                    )
                )
                watchdog_thread.append(t)
                t.start()
                time.sleep(0.05)
            return True

        with mock.patch.object(lab, "restore_production", side_effect=slow_restore), \
                mock.patch.object(lab, "log"):
            self.assertTrue(lab.window_close("run complete", beat_interval=0.02))
        watchdog_thread[0].join(timeout=5.0)
        self.assertFalse(watchdog_thread[0].is_alive())
        self.assertEqual(restores, ["close"])
        self.assertFalse(lab.HOLD.exists())

    def test_watchdog_skips_when_heartbeat_was_refreshed_before_close(self) -> None:
        self._write_hold(window="dgx1-1000", heartbeat_at=1_000_000.0)
        restored: list[bool] = []

        def age_then_refresh(hold: dict) -> float:
            # A runner refreshes the hold right after the watchdog sees a stale beat.
            lab.beat("still running", expected_window="dgx1-1000")
            return lab.HEARTBEAT_MAX_AGE + 10

        with mock.patch.object(lab, "heartbeat_age", side_effect=age_then_refresh), \
                mock.patch.object(lab, "restore_production", side_effect=lambda **kw: restored.append(True) or True), \
                mock.patch.object(lab, "log"):
            lab.watchdog(lab.HEARTBEAT_MAX_AGE, once=True)

        self.assertEqual(restored, [])
        self.assertTrue(lab.HOLD.exists())

    def watch(self, restores: list) -> list[str]:
        """Run the watchdog against these restore outcomes, a day passing at each pause."""
        self._write_hold(window="dgx1-1000", heartbeat_at=1_000_000.0)

        def a_day_passes(seconds: float) -> None:
            hold = lab.read_hold()
            hold["heartbeat"] = lab.new_hold(0, "test", at=1_000_000.0)["heartbeat"]
            lab.write_json_atomic(lab.HOLD, hold)

        with mock.patch.object(lab, "restore_production", side_effect=restores) as restore, \
                mock.patch.object(lab.time, "sleep", side_effect=a_day_passes), \
                mock.patch.object(lab, "log") as log:
            lab.watchdog(lab.HEARTBEAT_MAX_AGE, once=False)
        self.restores = restore.call_count
        return [call.args[0] for call in log.call_args_list]

    def test_watchdog_tries_again_after_a_failed_restore(self) -> None:
        for first in (False, RuntimeError("docker"), SystemExit("another operation holds the cluster")):
            with self.subTest(first=first):
                self.watch([first, True])
                self.assertEqual(self.restores, 2)
                self.assertFalse(lab.HOLD.exists())

    def test_watchdog_gives_up_after_its_attempts_and_keeps_the_hold(self) -> None:
        lines = self.watch([False] * 10)
        self.assertEqual(self.restores, lab.RESTORE_ATTEMPTS)
        self.assertTrue(lab.HOLD.exists())
        self.assertIn("giving up after 4 failed restores", lines[-1])

    def test_inflight_beat_blocked_on_lock_cannot_recreate_removed_hold(self) -> None:
        self._write_hold(window="dgx1-1000", heartbeat_at=1_000_000.0)
        orig_hold_lock = lab.hold_lock
        beater_waiting = threading.Event()
        errors: list[BaseException] = []

        @contextlib.contextmanager
        def instrumented_lock():
            if threading.current_thread().name == "beater":
                beater_waiting.set()
            with orig_hold_lock():
                yield

        def run_beat() -> None:
            try:
                lab.beat("late tick", expected_window="dgx1-1000")
            except BaseException as exc:  # noqa: BLE001 - captured for assertion
                errors.append(exc)

        t = threading.Thread(target=run_beat, name="beater")

        def restore_and_wait_for_beater(dry: bool = False) -> bool:
            t.start()
            self.assertTrue(beater_waiting.wait(timeout=2.0))
            time.sleep(0.05)
            return True

        with mock.patch.object(lab, "hold_lock", instrumented_lock), \
                mock.patch.object(lab, "restore_production", side_effect=restore_and_wait_for_beater), \
                mock.patch.object(lab, "log"):
            self.assertTrue(lab.window_close("run complete"))

        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], SystemExit)
        self.assertFalse(lab.HOLD.exists())

    def test_execute_joins_heartbeat_thread_before_window_close(self) -> None:
        self._write_hold(window="dgx1-1000", heartbeat_at=1_000_000.0)
        wait_calls: list[str] = []
        beating_started = threading.Event()
        beat_finished = threading.Event()
        real_event = threading.Event
        real_thread = threading.Thread
        spawned: list[threading.Thread] = []
        observed: dict[str, object] = {}

        class FastFirstBeatEvent(real_event):
            def wait(self, timeout=None):
                if timeout == 60 and not wait_calls:
                    wait_calls.append("wait")
                    return False
                return super().wait(timeout)

        def capture_thread(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            spawned.append(thread)
            return thread

        def fake_beat(note=None, *, expected_window=None):
            if threading.current_thread() is not threading.main_thread():
                beating_started.set()
                time.sleep(0.05)
                beat_finished.set()

        def check_close(reason: str, dry: bool = False) -> bool:
            observed["finished"] = beat_finished.is_set()
            observed["alive"] = spawned[0].is_alive()
            return True

        step = {"kind": "stop", "remove": False}
        with mock.patch.object(lab, "plan", return_value=[step]), \
                mock.patch.object(lab, "window_should_close", return_value=None), \
                mock.patch.object(lab, "plan_problems", return_value=[]), \
                mock.patch.object(
                    lab, "running_anywhere", side_effect=lambda: not beating_started.wait(timeout=2.0)
                ), \
                mock.patch.object(lab, "stop_cluster", return_value=True), \
                mock.patch.object(lab, "beat", side_effect=fake_beat), \
                mock.patch.object(lab, "window_close", side_effect=check_close), \
                mock.patch.object(lab, "log"), \
                mock.patch.object(lab.threading, "Event", FastFirstBeatEvent), \
                mock.patch.object(lab.threading, "Thread", side_effect=capture_thread):
            code = lab.execute({"run": "r", "jobs": []}, dry=False, keep_open=False)

        self.assertEqual(code, 0)
        self.assertTrue(beating_started.is_set())
        self.assertTrue(observed.get("finished"))
        self.assertFalse(observed.get("alive"))


if __name__ == "__main__":
    unittest.main()
