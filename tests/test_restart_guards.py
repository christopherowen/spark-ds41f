"""Host-independent tests for the guards on starting, stopping and syncing the cluster."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark


def setUpModule() -> None:
    # Not ``tests.cluster_lock_fakes``: the runtime package has a ``tests`` of its own.
    if str(ROOT / "tests") not in sys.path:
        sys.path.append(str(ROOT / "tests"))
    from cluster_lock_fakes import use_free_lock

    use_free_lock()


TP4 = ["--tensor-parallel-size", "4", "--max-model-len", "1048576", "--kv-cache-memory-bytes", "11274289152",
       "--nnodes", "4"]
TP3 = ["--tensor-parallel-size", "3", "--max-model-len", "524288", "--kv-cache-memory-bytes", "3758096384",
       "--nnodes", "3"]
NODES3 = {"ssh_user": "u", "nodes": [
    {"name": "dgx1", "head": True, "rank": 0, "management_ip": "1", "roce_peer_hcas": {}},
    {"name": "dgx2", "head": False, "rank": 1, "management_ip": "2", "roce_peer_hcas": {}},
    {"name": "dgx3", "head": False, "rank": 2, "management_ip": "3", "roce_peer_hcas": {}}]}
CLUSTER = {"deployment": {"launch_enabled": True}, "container": {"name": "c", "image": "img-r6h"}}


def live(command: list[str], running: bool = True, profile: str | None = "config/cluster-tp4.json") -> dict:
    return {"shape": spark.engine_shape(command), "image": "img-r6h", "running": running, "profile": profile}


class NamedProfileTest(unittest.TestCase):
    def test_every_apply_needs_a_named_profile(self) -> None:
        for command in (spark.command_cluster_start, spark.command_cluster_stop,
                        spark.command_cluster_sync, spark.command_build_image):
            args = argparse.Namespace(apply=True, cluster_config=None, replace=True, remove=False,
                                      revision=None, tag=None)
            with self.subTest(command=command.__name__), self.assertRaises(SystemExit) as raised:
                command(args)
            self.assertIn("--cluster-config", str(raised.exception))

    def test_plans_and_read_only_commands_keep_the_default(self) -> None:
        spark.require_named_profile(argparse.Namespace(apply=False, cluster_config=None))
        self.assertEqual(spark.cluster_config_path(argparse.Namespace(cluster_config=None))[1],
                         spark.DEFAULT_CLUSTER_CONFIG)

    def test_the_parser_no_longer_fills_in_the_default(self) -> None:
        args = spark.parser().parse_args(["cluster", "start", "--apply"])
        self.assertIsNone(args.cluster_config)


class EngineShapeTest(unittest.TestCase):
    def test_shape_and_text(self) -> None:
        self.assertEqual(spark.engine_text(spark.engine_shape(TP4)),
                         "4 nodes, TP4, context 1,048,576, KV 10.5 GiB")

    def test_single_node_commands_default_to_one(self) -> None:
        shape = spark.engine_shape(["--max-model-len", "4096"])
        self.assertEqual((shape["nodes"], shape["tp"], shape["kv"]), ("1", "1", None))


class StartRefusalTest(unittest.TestCase):
    def test_a_profile_with_fewer_nodes_than_the_running_engine_is_refused(self) -> None:
        refusal = spark.start_refusal(live(TP4), spark.engine_shape(TP3), change_shape=True)
        self.assertIn("4-node engine is running", refusal)
        self.assertIn("bin/spark --cluster-config config/cluster-tp4.json cluster stop --apply", refusal)

    def test_a_same_shape_restart_needs_nothing_more(self) -> None:
        self.assertIsNone(spark.start_refusal(live(TP4), spark.engine_shape(TP4), change_shape=False))

    def test_a_shape_change_over_a_stopped_engine_needs_its_flag(self) -> None:
        refusal = spark.start_refusal(live(TP4, running=False), spark.engine_shape(TP3), change_shape=False)
        self.assertIn("--change-shape", refusal)
        self.assertIn("nodes, tp, context, kv", refusal)
        self.assertIsNone(spark.start_refusal(live(TP4, running=False), spark.engine_shape(TP3), change_shape=True))

    def test_a_kv_change_on_the_same_nodes_needs_its_flag(self) -> None:
        smaller = [*TP4[:5], "8000000000", *TP4[6:]]
        refusal = spark.start_refusal(live(TP4), spark.engine_shape(smaller), change_shape=False)
        self.assertIn("changes the engine's kv", refusal)

    def test_no_engine_means_a_new_start(self) -> None:
        self.assertIsNone(spark.start_refusal(None, spark.engine_shape(TP3), change_shape=False))


class StartAndStopTest(unittest.TestCase):
    def run_command(self, command, live_engine, *, apply: bool, findings: list | None = None,
                    **extra) -> tuple[int, list, str]:
        findings = findings or []
        calls = []

        def run_ssh(_nodes, node, *argv, timeout=None, stdin=None):
            calls.append((node["name"], argv[:2]))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        args = argparse.Namespace(apply=apply, cluster_config="config/cluster.json", replace=True, remove=False,
                                  parallel=False, change_shape=False, verbose=False, **extra)
        out = io.StringIO()
        with mock.patch.object(spark, "configuration", return_value=(CLUSTER, NODES3, {})), \
                mock.patch.object(spark, "expected_command", return_value=TP3), \
                mock.patch.object(spark, "live_engine", return_value=live_engine), \
                mock.patch.object(spark, "run_ssh", side_effect=run_ssh), \
                mock.patch.object(spark, "start_findings", return_value=findings), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = command(args)
        return code, calls, out.getvalue()

    def test_start_refuses_a_three_node_profile_over_a_running_four_node_engine(self) -> None:
        code, calls, out = self.run_command(spark.command_cluster_start, live(TP4), apply=True)
        self.assertEqual(code, 1)
        self.assertEqual(calls, [])
        self.assertIn("4-node engine is running", out)

    def test_the_plan_shows_the_change_and_the_refusal(self) -> None:
        code, _, out = self.run_command(spark.command_cluster_start, live(TP4), apply=False)
        self.assertEqual(code, 0)
        self.assertIn("live:    running: 4 nodes, TP4, context 1,048,576, KV 10.5 GiB", out)
        self.assertIn("plan:    3 nodes, TP3, context 524,288, KV 3.5 GiB", out)
        self.assertIn("shape:   CHANGES nodes, tp, context, kv", out)
        self.assertIn("--apply would refuse", out)
        self.assertNotIn("docker run", out)

    def test_the_plan_runs_the_preflight_and_names_the_fix(self) -> None:
        findings = [spark.Drift("dgx2: checkout a differs from deployment b"), spark.Warn("dgx3: 4 KiB kernel")]
        code, _, out = self.run_command(spark.command_cluster_start, None, apply=False, findings=findings)
        self.assertEqual(code, 0)
        self.assertIn("preflight: --apply would refuse:\n", out)
        self.assertIn("ERROR: dgx2: checkout a differs from deployment b", out)
        self.assertIn("WARN: dgx3: 4 KiB kernel", out)
        self.assertIn("fix: bin/spark --cluster-config config/cluster.json cluster sync --apply", out)

    def test_a_clean_preflight_says_so(self) -> None:
        code, _, out = self.run_command(spark.command_cluster_start, None, apply=False)
        self.assertEqual(code, 0)
        self.assertIn("preflight: clean", out)
        self.assertNotIn("fix:", out)

    def test_a_problem_sync_cannot_repair_names_no_sync(self) -> None:
        _, _, out = self.run_command(spark.command_cluster_start, None, apply=False,
                                     findings=["dgx2: checkout has uncommitted files"])
        self.assertIn("ERROR: dgx2: checkout has uncommitted files", out)
        self.assertNotIn("fix:", out)

    def test_apply_refuses_drift_with_the_same_fix(self) -> None:
        code, calls, out = self.run_command(spark.command_cluster_start, None, apply=True,
                                            findings=[spark.Drift("dgx2: image is unavailable: img-r6h")])
        self.assertEqual((code, calls), (1, []))
        self.assertIn("fix: bin/spark --cluster-config config/cluster.json cluster sync --apply", out)

    def test_an_unreachable_node_skips_the_preflight(self) -> None:
        args = argparse.Namespace(apply=False, cluster_config="config/cluster.json", replace=False)
        out = io.StringIO()
        with mock.patch.object(spark, "configuration", return_value=(CLUSTER, NODES3, {})), \
                mock.patch.object(spark, "expected_command", return_value=TP3), \
                mock.patch.object(spark, "live_engine", side_effect=RuntimeError("dgx2: unreachable")), \
                mock.patch.object(spark, "start_findings", side_effect=AssertionError("preflight reached")), \
                contextlib.redirect_stdout(out):
            self.assertEqual(spark.command_cluster_start(args), 0)
        self.assertIn("--apply would refuse: dgx2: unreachable", out.getvalue())

    def test_stop_refuses_a_profile_that_covers_part_of_the_running_engine(self) -> None:
        code, calls, out = self.run_command(spark.command_cluster_stop, live(TP4), apply=True)
        self.assertEqual(code, 1)
        self.assertEqual(calls, [])
        self.assertIn("spans 4 nodes and this profile covers 3", out)

    def test_stop_of_the_engines_own_profile_goes_ahead(self) -> None:
        with mock.patch.object(spark, "stop_memguard"), mock.patch.object(spark, "memguard_is_active",
                                                                          return_value=False):
            code, calls, _ = self.run_command(spark.command_cluster_stop, live(TP3), apply=True)
        self.assertEqual(code, 0)
        self.assertEqual(sorted(node for node, argv in calls if argv == ("docker", "stop")), ["dgx1", "dgx2", "dgx3"])


class NodePreflightTest(unittest.TestCase):
    """The start problems cluster sync repairs are Drift, so the plan can name it."""

    CLUSTER = {"deployment": {"repository": "https://example.com/r", "path": "{home}/r"}, "host": {"home": "/h"},
               "container": {"name": "c", "image": "img", "expected_labels": {"vllm.tree": "t"}, "mounts": []}}

    def problems(self, node: str, *, at: str = "a", image: bool = True, tree: str = "t",
                 profile: bool = True, committed: bool = True) -> list[str]:
        doctors = []

        def run_ssh(_nodes, _node, *argv, timeout=None, stdin=None):
            if argv[:2] == ("test", "-f"):
                return subprocess.CompletedProcess(argv, 0 if profile else 1)
            if argv[:3] == ("docker", "image", "inspect"):
                if not image:
                    return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Error: No such image: img")
                labels = spark.json.dumps([{"Config": {"Labels": {"vllm.tree": tree}}}])
                return subprocess.CompletedProcess(argv, 0, stdout=labels, stderr="")
            if argv[1:3] == ("--cluster-config", "experiments/x/cluster.json"):
                doctors.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        with mock.patch.object(spark, "remote_repository_state", return_value=(at, "https://example.com/r", "")), \
                mock.patch.object(spark, "roce_gid_setting", return_value=(3, [])), \
                mock.patch.object(spark, "remote_shell", return_value=subprocess.CompletedProcess([], 0, "", "")), \
                mock.patch.object(spark, "roce_gid_findings", return_value=[]), \
                mock.patch.object(spark, "node_glp_problems", return_value=[]), \
                mock.patch.object(spark, "profile_committed", return_value=committed), \
                mock.patch.object(spark, "run_ssh", side_effect=run_ssh):
            found = spark.node_runtime_problems(self.CLUSTER, NODES3, spark.node_by_name(NODES3, node), "a",
                                                allow_existing=True, cluster_config="experiments/x/cluster.json")
        self.assertEqual(len(doctors), 1 if profile else 0)
        return found

    def drift(self, problems: list[str]) -> list[bool]:
        return [isinstance(problem, spark.Drift) for problem in problems]

    def test_a_clean_node_has_no_problem(self) -> None:
        self.assertEqual(self.problems("dgx2"), [])

    def test_the_checks_of_a_start_run_beside_each_other_and_report_in_order(self) -> None:
        together = threading.Barrier(3, timeout=10)  # breaks if one waits for another

        def check(finding):
            def run(*args, **kwargs):
                together.wait()
                return [finding]
            return run

        with mock.patch.object(spark, "local_deployment_problems", side_effect=check("checkout")), \
                mock.patch.object(spark, "kernel_agreement_problems", side_effect=check("kernels")), \
                mock.patch.object(spark, "remote_runtime_problems", side_effect=check("nodes")), \
                mock.patch.object(spark, "repository_revision", return_value="a"):
            self.assertEqual(
                spark.start_findings(self.CLUSTER, NODES3, {}, allow_existing=True, cluster_config="x.json"),
                ["checkout", "kernels", "nodes"])

    def test_a_checkout_behind_is_drift(self) -> None:
        problems = self.problems("dgx2", at="b")
        self.assertEqual((problems, self.drift(problems)), (["dgx2: checkout b differs from deployment a"], [True]))

    def test_a_workers_missing_or_stale_image_is_drift(self) -> None:
        for problems in (self.problems("dgx2", image=False), self.problems("dgx2", tree="old")):
            self.assertEqual(self.drift(problems), [True], problems)

    def test_the_heads_missing_or_stale_image_needs_a_build(self) -> None:
        missing = self.problems("dgx1", image=False)
        self.assertEqual(self.drift(missing), [False])
        self.assertIn("bin/spark --cluster-config experiments/x/cluster.json build image --apply", missing[0])
        self.assertEqual(self.drift(self.problems("dgx1", tree="old")), [False])

    def test_a_missing_profile_is_drift_only_when_the_commit_carries_it(self) -> None:
        behind = self.problems("dgx2", profile=False)
        self.assertEqual((behind, self.drift(behind)), (["dgx2: has no experiments/x/cluster.json"], [True]))
        uncommitted = self.problems("dgx2", profile=False, committed=False)
        self.assertEqual(self.drift(uncommitted), [False])
        self.assertIn("commit the profile, publish it and sync", uncommitted[0])


class LaunchLabelTest(unittest.TestCase):
    def test_containers_record_the_profile_they_started_from(self) -> None:
        with mock.patch.object(spark, "rendered_docker_command",
                               return_value=["docker", "run", "-d", "--name", "c", "--network=host", "img"]):
            command = spark.launch_command(CLUSTER, NODES3["nodes"][0], "config/cluster-tp4.json", "abc")
        self.assertEqual(command[7:9], ["--label", "spark.launch-id=abc"])
        self.assertEqual(command[:7], ["docker", "run", "-d", "--name", "c", "--label",
                                       "spark.cluster-config=config/cluster-tp4.json"])


class CableSubnetTest(unittest.TestCase):
    HCAS = ["rocep1s0f0", "rocep1s0f1"]

    def test_a_multi_node_start_needs_every_interfaces_subnet(self) -> None:
        node = {"name": "dgx1", "roce_subnets": {"rocep1s0f0": "10.12.1.0/24"}}
        problems = spark.unrecorded_subnet_problems(NODES3, node, self.HCAS)
        self.assertEqual(len(problems), 1)
        self.assertIn("rocep1s0f1", problems[0])

    def test_complete_maps_and_single_nodes_pass(self) -> None:
        node = {"name": "dgx1", "roce_subnets": {"rocep1s0f0": "10.12.1.0/24", "rocep1s0f1": "10.13.1.0/24"}}
        self.assertEqual(spark.unrecorded_subnet_problems(NODES3, node, self.HCAS), [])
        single = {"nodes": [NODES3["nodes"][0]]}
        self.assertEqual(spark.unrecorded_subnet_problems(single, {"name": "dgx1"}, self.HCAS), [])

    def test_the_example_site_map_records_its_subnets(self) -> None:
        example = spark.json.loads((ROOT / "config" / "nodes.example.json").read_text())
        for node in example["nodes"]:
            hcas = sorted({hca for peers in node["roce_peer_hcas"].values() for hca in peers})
            self.assertEqual(spark.unrecorded_subnet_problems(example, node, hcas), [])


class SyncRevisionTest(unittest.TestCase):
    """A named revision is resolved after a fetch, so a commit merged since the last fetch
    (or origin/main) deploys instead of failing or detaching at a stale commit."""

    def test_fetch_before_resolving(self):
        calls = []
        args = argparse.Namespace(revision="origin/main", apply=False)
        revisions = {"origin/main": "abc", "HEAD": "def"}
        out = io.StringIO()
        with mock.patch.object(spark, "require_named_profile"), \
                mock.patch.object(spark, "configuration", return_value=({"x": 1}, {"nodes": [{"name": "n1"}]}, {})), \
                mock.patch.object(spark, "cluster_config_path", return_value=(None, "config/c.json")), \
                mock.patch.object(spark, "repository_path", return_value="/p"), \
                mock.patch.object(spark, "checked", side_effect=lambda command, **kw: calls.append(command[1])), \
                mock.patch.object(spark, "repository_revision",
                                  side_effect=lambda r="HEAD": calls.append(f"resolve {r}") or revisions[r]), \
                mock.patch.object(spark, "image_copies", side_effect=AssertionError("inspected the image")), \
                contextlib.redirect_stdout(out):
            self.assertEqual(spark.command_cluster_sync(args), 0)
        self.assertEqual(calls, ["fetch", "resolve origin/main", "resolve HEAD"])
        # This checkout is not at the revision, so its profile may name another image.
        self.assertIn("image: then copy the one config/c.json names at abc", out.getvalue())


IMAGE_CLUSTER = {"container": {"name": "c", "image": "img", "expected_labels": {"vllm.tree": "t"}}}


class SyncImageTest(unittest.TestCase):
    """cluster sync gives every node the deployed profile's image, copied from this host."""

    def sync(self, *, at: str = "rev", problem: str | None = None, differ=(), failing: str | None = None):
        loads = []

        def load(_nodes, node, tag, identity):
            loads.append(node["name"])
            return f"{node['name']}: failed to load {tag}" if node["name"] == failing else None

        out = io.StringIO()
        with mock.patch.object(spark, "repository_revision", return_value=at), \
                mock.patch.object(spark, "configuration", return_value=(IMAGE_CLUSTER, NODES3, {})), \
                mock.patch.object(spark, "image_copies", return_value=({"image_content_sha256": "same"}, problem, list(differ))), \
                mock.patch.object(spark, "load_image", side_effect=load), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = spark.sync_image(argparse.Namespace(cluster_config="config/c.json"), "rev", "config/c.json")
        return code, loads, out.getvalue()

    def test_only_the_nodes_whose_copy_differs_load_it(self) -> None:
        code, loads, out = self.sync(differ=NODES3["nodes"][1:])
        self.assertEqual((code, loads), (0, ["dgx2", "dgx3"]))
        self.assertIn("every node holds img", out)

    def test_a_host_without_a_copy_to_give_warns_and_the_sync_stands(self) -> None:
        # A build may follow the sync (a lab image step builds on a synced node).
        code, loads, out = self.sync(problem="img is not built on this host")
        self.assertEqual((code, loads), (0, []))
        self.assertIn("WARN: image not copied: img is not built on this host", out)

    def test_a_checkout_off_the_deployed_commit_copies_nothing(self) -> None:
        code, loads, out = self.sync(at="other", differ=NODES3["nodes"][1:])
        self.assertEqual((code, loads), (0, []))
        self.assertIn("not at rev", out)

    def test_a_failed_load_fails_the_sync(self) -> None:
        code, loads, out = self.sync(differ=NODES3["nodes"][1:], failing="dgx2")
        self.assertEqual((code, loads), (1, ["dgx2"]))
        self.assertIn("ERROR: dgx2: failed to load img", out)

    def test_the_plan_names_the_copies(self) -> None:
        self.assertEqual(spark.image_plan("img", None, NODES3["nodes"][1:]), "image: copy img from this host to dgx2, dgx3")
        self.assertEqual(spark.image_plan("img", None, []), "image: every node has this host's img")
        self.assertEqual(spark.image_plan("img", "why", []), "image: not copied: why")


class LocalImageTest(unittest.TestCase):
    def inspect(self, code: int, image: dict | None = None, stderr: str = "", tag: str = "img"):
        result = subprocess.CompletedProcess([], code, stdout=spark.json.dumps([image]) if image else "", stderr=stderr)
        with mock.patch.object(spark.subprocess, "run", return_value=result):
            return spark.local_image(IMAGE_CLUSTER, tag, "config/c.json")

    def test_the_recipes_build_is_given(self) -> None:
        image = {"RootFS": {"Layers": ["sha256:" + "a" * 64, "sha256:" + "b" * 64]},
                 "Config": {"Labels": {"vllm.tree": "t"}}}
        self.assertEqual(self.inspect(0, image), (spark.image_content_identity(image), None))

    def test_an_unbuilt_image_names_the_build(self) -> None:
        _, problem = self.inspect(1, stderr="Error response from daemon: No such image: img")
        self.assertIn("bin/spark --cluster-config config/c.json build image --apply", problem)

    def test_a_stale_build_of_the_tag_is_not_given(self) -> None:
        image = {"RootFS": {"Layers": ["sha256:" + "a" * 64]}, "Config": {"Labels": {"vllm.tree": "old"}}}
        _, problem = self.inspect(0, image)
        self.assertIn("another build (label vllm.tree='old', the profile expects 't')", problem)
        # Another tag (build distribute --tag) is not the profile's image: its labels are not checked.
        self.assertEqual(self.inspect(0, image, tag="other"), (spark.image_content_identity(image), None))


class BuildDistributeTest(unittest.TestCase):
    def test_nodes_with_this_hosts_content_are_skipped(self) -> None:
        loads = []
        args = argparse.Namespace(apply=True, cluster_config="config/cluster.json", tag=None)
        differ = NODES3["nodes"][1:]
        with mock.patch.object(spark, "configuration", return_value=(IMAGE_CLUSTER, NODES3, {})), \
                mock.patch.object(spark, "image_copies", return_value=({"image_content_sha256": "same"}, None, differ)), \
                mock.patch.object(spark, "load_image", side_effect=lambda _n, node, *_: loads.append(node["name"])), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(spark.command_build_distribute(args), 0)
        self.assertEqual(loads, ["dgx2", "dgx3"])


class SyncProfileTest(unittest.TestCase):
    def test_a_profile_no_commit_carries_is_refused_before_any_checkout(self) -> None:
        cluster = {"deployment": {"repository": "https://example.com/r", "path": "/p"}, "host": {"home": "/h"},
                   **IMAGE_CLUSTER}
        args = argparse.Namespace(revision=None, apply=True, cluster_config="config/x.local.json")

        def run_ssh(_nodes, node, *argv, timeout=None, stdin=None):
            return subprocess.CompletedProcess(argv, 1 if node["name"] == "dgx2" else 0)

        published = subprocess.CompletedProcess([], 0, stdout="origin/main\n")
        with mock.patch.object(spark, "configuration", return_value=(cluster, NODES3, {})), \
                mock.patch.object(spark, "cluster_config_path", return_value=(None, "config/x.local.json")), \
                mock.patch.object(spark, "repository_revision", return_value="abc"), \
                mock.patch.object(spark, "require_local_deployment_state", return_value="abc"), \
                mock.patch.object(spark, "checked"), \
                mock.patch.object(spark.subprocess, "run", return_value=published), \
                mock.patch.object(spark, "profile_committed", return_value=False), \
                mock.patch.object(spark, "remote_repository_state", return_value=("old", "https://example.com/r", "")), \
                mock.patch.object(spark, "run_ssh", side_effect=run_ssh), \
                mock.patch.object(spark, "remote_shell", side_effect=AssertionError("fetched or checked out")), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            spark.command_cluster_sync(args)
        self.assertIn("dgx2: has no config/x.local.json, and the deployed commit does not carry it", str(raised.exception))



def answer(code: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)


LOST = answer(255, stderr="Connection timed out")
ABSENT = answer(1, stdout="[]\n", stderr="error: no such object: c")


class LostConnectionTest(unittest.TestCase):
    """A node that does not answer is unknown: not stopped, not unguarded, not a reason to hang."""

    CLUSTER = {"container": {"name": "c"}, "host": {}, "deployment": {
        "path": "/r", "ready_url": "http://h/health", "ready_timeout_seconds": 600}}
    NODES = {"ssh_user": "u", "nodes": NODES3["nodes"][:2]}

    def wait(self, replies) -> str:
        """Run wait_for_api with replies(node, argv, round) and a clock that only sleeps advance."""
        clock = [0.0]

        def run_ssh(_nodes, node, *argv, timeout=None, stdin=None):
            self.assertIsNotNone(timeout)
            reply = replies(node["name"], argv, clock[0])
            if isinstance(reply, Exception):
                raise reply
            return reply

        def sleep(seconds):
            clock[0] += seconds

        out = io.StringIO()
        with mock.patch.object(spark, "run_ssh", side_effect=run_ssh), \
                mock.patch.object(spark.time, "sleep", sleep), \
                mock.patch.object(spark.time, "monotonic", lambda: clock[0]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            spark.wait_for_api(self.CLUSTER, self.NODES)
        return out.getvalue()

    @staticmethod
    def healthy(argv) -> subprocess.CompletedProcess:
        return answer(stdout="true exit=0 oom=false") if argv[:2] == ("docker", "inspect") else answer()

    def test_calls_end_when_the_node_is_gone(self) -> None:
        options = spark.ssh_options()
        self.assertIn("ServerAliveInterval=15", options)
        self.assertIn("ServerAliveCountMax=4", options)

    def test_a_probe_without_an_answer_reads_as_unreachable(self) -> None:
        with mock.patch.object(spark, "run_ssh", side_effect=subprocess.TimeoutExpired("ssh", 60)):
            result = spark.run_probe(self.NODES, self.NODES["nodes"][0], "docker", "inspect", "c")
        self.assertEqual((result.returncode, result.stderr), (255, "no answer within 60s"))

    def test_a_lost_guard_check_does_not_end_a_start(self) -> None:
        def replies(node, argv, now):
            return LOST if node == "dgx2" and argv[0] == "systemctl" and now < 30 else self.healthy(argv)

        out = self.wait(replies)
        self.assertEqual(out.count("dgx2 temporarily unreachable"), 1)
        self.assertIn("dgx2: control path recovered after 30s", out)
        self.assertIn("API ready", out)

    def test_a_hung_docker_does_not_end_a_start(self) -> None:
        def replies(node, argv, now):
            if node == "dgx2" and argv[:2] == ("docker", "inspect") and now < 30:
                return subprocess.TimeoutExpired("ssh", 60)
            return self.healthy(argv)

        self.assertIn("c is there: no answer within 60s); waiting", self.wait(replies))

    def test_an_inactive_guard_still_ends_a_start(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "dgx2: startup memguard is no longer active"):
            self.wait(lambda node, argv, now: answer(3) if node == "dgx2" and argv[0] == "systemctl"
                      else self.healthy(argv))

    def test_a_container_that_is_gone_ends_a_start(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"dgx2 rank=1: c stopped before readiness .*\(absent\)"):
            self.wait(lambda node, argv, now: ABSENT if node == "dgx2" and argv[0] == "docker"
                      else self.healthy(argv))

    def test_only_docker_can_say_a_container_is_absent(self) -> None:
        node = self.NODES["nodes"][0]
        for reply in (ABSENT, answer(1, stderr="Error response from daemon: No such container: c")):
            with mock.patch.object(spark, "run_ssh", return_value=reply):
                self.assertIsNone(spark.inspect_container(self.NODES, node, "c"))
                self.assertIsNone(spark.live_engine(self.CLUSTER, self.NODES))
        for reply in (LOST, answer(1, stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock."),
                      answer(1, stderr="permission denied while trying to connect to docker.sock"), answer(1)):
            with mock.patch.object(spark, "run_ssh", return_value=reply):
                with self.assertRaisesRegex(spark.NodeUnreachable, "dgx1: cannot tell whether c is there"):
                    spark.live_engine(self.CLUSTER, self.NODES)

    def test_only_systemd_can_say_a_guard_is_inactive(self) -> None:
        for code, active in ((0, True), (3, False), (4, False), (1, None), (255, None)):
            with self.subTest(code=code), mock.patch.object(spark, "run_ssh", return_value=answer(code)):
                if active is None:
                    with self.assertRaises(spark.NodeUnreachable):
                        spark.memguard_is_active(self.CLUSTER, self.NODES, self.NODES["nodes"][0])
                else:
                    self.assertIs(spark.memguard_is_active(self.CLUSTER, self.NODES, self.NODES["nodes"][0]), active)

    def test_a_stop_that_cannot_reach_a_node_fails(self) -> None:
        for lost in ("systemctl", "docker"):
            def run_ssh(_nodes, node, *argv, timeout=None, stdin=None):
                if node["name"] == "dgx2" and argv[0] == lost:
                    return LOST
                return answer(3) if argv[0] == "systemctl" else answer()

            args = argparse.Namespace(apply=True, cluster_config="config/cluster.json", remove=False)
            out = io.StringIO()
            with self.subTest(lost=lost), \
                    mock.patch.object(spark, "configuration", return_value=(CLUSTER, NODES3, {})), \
                    mock.patch.object(spark, "expected_command", return_value=TP3), \
                    mock.patch.object(spark, "live_engine", return_value=live(TP3)), \
                    mock.patch.object(spark, "run_ssh", side_effect=run_ssh), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(spark.command_cluster_stop(args), 1)
                self.assertIn("ERROR: dgx2: cannot tell whether", out.getvalue())
                self.assertNotIn("already absent", out.getvalue())

    def arm(self, replies: list) -> tuple[int, str]:
        cluster = {**self.CLUSTER, "host": {"memguard_gib": 2, "memguard_interval_seconds": 1}}
        out = io.StringIO()
        with mock.patch.object(spark, "run_ssh", side_effect=replies) as ssh, \
                mock.patch.object(spark.time, "sleep"), contextlib.redirect_stdout(out):
            try:
                spark.start_memguard(cluster, self.NODES, self.NODES["nodes"][1], "steady")
            except RuntimeError as error:
                return ssh.call_count, str(error)
        return ssh.call_count, out.getvalue()

    def test_arming_repeats_after_a_lost_connection_only(self) -> None:
        self.assertEqual(self.arm([LOST, LOST, answer(stdout="armed")]), (3, "dgx2: armed\n"))
        self.assertEqual(self.arm([LOST] * 3), (3, "dgx2: cannot arm steady memguard: Connection timed out"))
        self.assertEqual(self.arm([answer(1, stderr="no")]), (1, "dgx2: cannot arm steady memguard: no"))


class FakeNodes:
    """Three nodes with an engine and its steady guard, driven by the commands a start sends.

    ``lose`` maps (node, "docker run" and the like) to "before" or "after": the connection
    drops, and the command did not run or ran all the same."""

    CLUSTER = {
        "container": {"name": "c", "image": "img"},
        "host": {"startup_memguard_gib": 5, "startup_memguard_interval_seconds": 1,
                 "startup_memguard_wait_seconds": 60, "memguard_gib": 2, "memguard_interval_seconds": 1},
        "deployment": {"launch_enabled": True, "path": "/r", "ready_url": "u", "ready_timeout_seconds": 600},
    }

    def __init__(self, *, engine: bool = True, lose: dict | None = None, fail: dict | None = None) -> None:
        self.names = [node["name"] for node in NODES3["nodes"]]
        self.containers = {name: {"c": {"running": True, "launch": "old"}} if engine else {} for name in self.names}
        self.guards = {name: "steady" if engine else None for name in self.names}
        self.lose, self.fail = lose or {}, fail or {}
        self.unguarded: list[str] = []
        self.lock = threading.Lock()

    def run_ssh(self, _nodes, node, *argv, timeout=None, stdin=None):
        name, verb = node["name"], " ".join(argv[:2])
        with self.lock:
            lost = self.lose.get((name, verb))
            if lost == "before":
                return LOST
            if (name, verb) in self.fail:
                return self.fail[name, verb]
            reply = self.command(name, argv)
            return LOST if lost else reply

    def command(self, name: str, argv: tuple) -> subprocess.CompletedProcess:
        here = self.containers[name]
        if argv[0].endswith("/memguard-start.sh"):
            self.guards[name] = argv[2]
            return answer(stdout=f"{argv[2]} guard")
        if argv[:4] == ("sudo", "-n", "systemctl", "stop"):
            self.guards[name] = None
        elif argv[:2] == ("systemctl", "is-active"):
            return answer(0 if self.guards[name] else 3)
        elif argv[0] == "awk":
            return answer(stdout=str(100 * 1048576))
        elif argv[0] == "curl":
            return answer(0 if all(box.get("c", {}).get("running") for box in self.containers.values()) else 7)
        elif argv[:2] == ("bash", "-lc"):
            launch = re.search(r"spark\.launch-id=([0-9a-f]{32})", argv[2])
            for box, state in list(here.items()):
                if launch and state["launch"] == launch[1]:
                    del here[box]
        elif argv[:2] == ("docker", "run"):
            if "c" in here:
                return answer(125, stderr='Conflict. The container name "/c" is already in use')
            here["c"] = {"running": True, "launch": next(arg for arg in argv if "launch-id=" in arg).partition("=")[2]}
            self.started(name)
        elif argv[0] == "docker":
            target = argv[2] if argv[1] == "rename" else argv[-1]
            if target not in here:
                return ABSENT
            if argv[1] == "inspect":
                return answer(stdout=f"{str(here[target]['running']).lower()} exit=0")
            if argv[1] == "rename":
                here[argv[3]] = here.pop(target)
            elif argv[1] == "rm":
                del here[target]
            else:
                here[target]["running"] = argv[1] == "start"
                if argv[1] == "start":
                    self.started(name)
        return answer()

    def started(self, name: str) -> None:
        if not self.guards[name]:
            self.unguarded.append(name)

    def start(self, *, replace: bool = True, out: io.StringIO | None = None) -> tuple[int, str]:
        args = argparse.Namespace(apply=True, cluster_config="config/cluster.json", replace=replace,
                                  change_shape=False, verbose=False, unqualified_shape=False)
        out = out or io.StringIO()
        with mock.patch.object(spark, "configuration", return_value=(self.CLUSTER, NODES3, {})), \
                mock.patch.object(spark, "expected_command", return_value=TP3), \
                mock.patch.object(spark, "rendered_docker_command",
                                  return_value=["docker", "run", "-d", "--name", "c", "img"]), \
                mock.patch.object(spark, "live_engine", return_value=None), \
                mock.patch.object(spark, "start_findings", return_value=[]), \
                mock.patch.object(spark, "record_operation_failure"), \
                mock.patch.object(spark, "preserve_failed_start_logs", return_value=None), \
                mock.patch.object(spark, "defragment_buddy_memory"), \
                mock.patch.object(spark, "run_ssh", side_effect=self.run_ssh), \
                mock.patch.object(spark.time, "sleep"), \
                mock.patch.object(spark, "MEMORY_SETTLE_INTERVAL_SECONDS", 0), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            return spark.command_cluster_start(args), out.getvalue()


class RollbackTest(unittest.TestCase):
    """A start that fails leaves what was there: the old engine, guarded, and nothing of its own."""

    def assert_old_engine_serves(self, nodes: FakeNodes) -> None:
        self.assertEqual(nodes.containers, {name: {"c": {"running": True, "launch": "old"}} for name in nodes.names})
        self.assertEqual(nodes.guards, dict.fromkeys(nodes.names, "steady"))

    def test_a_start_replaces_the_engine_on_every_node(self) -> None:
        nodes = FakeNodes()
        code, out = nodes.start()
        self.assertEqual(code, 0, out)
        launches = {box["c"]["launch"] for box in nodes.containers.values()}
        self.assertEqual((len(launches), "old" in launches), (1, False))
        self.assertEqual({len(box) for box in nodes.containers.values()}, {1})
        self.assertEqual(nodes.guards, dict.fromkeys(nodes.names, "steady"))

    def test_a_connection_lost_at_any_change_is_rolled_back(self) -> None:
        for verb in ("docker stop", "docker rename", "docker run"):
            for when in ("before", "after"):
                with self.subTest(verb=verb, when=when):
                    nodes = FakeNodes()
                    # Lost once: the rollback reaches the node again.
                    command = nodes.command
                    lost = []

                    def once(name, argv):
                        if name == "dgx2" and " ".join(argv[:2]) == verb and not lost:
                            lost.append(verb)
                            if when == "after":
                                command(name, argv)
                            return LOST
                        return command(name, argv)

                    nodes.command = once
                    code, out = nodes.start()
                    self.assertEqual((code, lost), (1, [verb]), out)
                    self.assert_old_engine_serves(nodes)

    def fail_at(self, verb: str, act, node: str = "dgx1") -> FakeNodes:
        """Nodes where the first ``verb`` on ``node`` calls ``act`` instead of answering."""
        nodes = FakeNodes()
        command, acted = nodes.command, []

        def once(name, argv):
            if name == node and " ".join(argv[:2]) == verb and not acted:
                acted.append(verb)
                return act()
            return command(name, argv)

        nodes.command = once
        return nodes

    def test_a_failed_rename_never_runs_the_old_engine_unguarded(self) -> None:
        nodes = self.fail_at("docker rename", lambda: answer(1, stderr="busy"))
        code, _ = nodes.start()
        self.assertEqual((code, nodes.unguarded), (1, []))
        self.assert_old_engine_serves(nodes)

    def test_a_guard_that_will_not_stop_leaves_the_others_armed(self) -> None:
        # Every guard is asked to stop first; one failure must not leave the rest off.
        nodes = self.fail_at("systemctl is-active", lambda: answer(0), node="dgx2")
        code, out = nodes.start()
        self.assertEqual(code, 1)
        self.assertIn("dgx2: stale memguard is still active", out)
        self.assert_old_engine_serves(nodes)

    def test_a_signal_during_a_launch_is_rolled_back(self) -> None:
        # A test run in the background or under nohup starts with SIGINT/SIGHUP ignored.
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
            signal.signal(sig, signal.SIG_DFL)
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            before = signal.getsignal(number)

            def act():
                os.kill(os.getpid(), number)
                return answer(stdout="unseen")

            nodes = self.fail_at("docker run", act)
            with self.subTest(signal=number.name):
                code, out = nodes.start()
                self.assertEqual(code, 130, out)
                self.assert_old_engine_serves(nodes)
                self.assertIs(signal.getsignal(number), before)

    def test_signals_do_not_stop_a_rollback(self) -> None:
        nodes = self.fail_at("docker run", lambda: answer(1, stderr="no gpu"))
        run_ssh = nodes.run_ssh

        def interrupted(fake_nodes, node, *argv, timeout=None):
            if argv[:2] == ("bash", "-lc"):
                for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    os.kill(os.getpid(), number)
            return run_ssh(fake_nodes, node, *argv, timeout=timeout)

        nodes.run_ssh = interrupted
        code, _ = nodes.start()
        self.assertEqual(code, 1)
        self.assert_old_engine_serves(nodes)

    def test_a_closed_terminal_is_a_failed_start_not_a_lost_one(self) -> None:
        class Closed(io.StringIO):
            def write(self, text):
                if "waiting up to" in text or self.closed_now:
                    self.closed_now = True
                    raise OSError(5, "Input/output error")
                return super().write(text)

            closed_now = False

        nodes = FakeNodes()
        code, _ = nodes.start(out=Closed())
        self.assertEqual(code, 1)
        self.assert_old_engine_serves(nodes)

    def test_the_old_engine_starts_only_after_memory_is_back(self) -> None:
        nodes = self.fail_at("docker run", lambda: answer(1, stderr="no gpu"))
        events = []
        command = nodes.command

        def recorded(name, argv):
            if argv[0] in ("awk", "bash") or argv[:2] == ("docker", "start"):
                events.append((name, argv[0] if argv[0] != "docker" else "start"))
            return command(name, argv)

        nodes.command = recorded
        nodes.start()
        for name in nodes.names:
            mine = [event for node, event in events if node == name]
            after = mine[mine.index("bash") + 1:] if "bash" in mine else mine[2:]
            self.assertEqual(after, ["awk", "awk", "start"], name)

    def test_a_launch_that_worked_unseen_is_removed(self) -> None:
        nodes = FakeNodes(engine=False, lose={("dgx2", "docker run"): "after"})
        code, _ = nodes.start(replace=False)
        self.assertEqual(code, 1)
        self.assertEqual(nodes.containers, dict.fromkeys(nodes.names, {}))

    def test_a_container_of_another_start_is_left_alone(self) -> None:
        nodes = FakeNodes(engine=False)
        nodes.containers["dgx3"]["c"] = {"running": True, "launch": "another"}
        code, out = nodes.start(replace=False)
        self.assertEqual(code, 1)
        self.assertIn("already in use", out)
        self.assertEqual(nodes.containers, {"dgx1": {}, "dgx2": {}, "dgx3": {"c": {"running": True, "launch": "another"}}})

    def test_every_failing_node_is_named(self) -> None:
        nodes = FakeNodes(engine=False, fail={("dgx2", "docker run"): answer(1, stderr="no gpu"),
                                              ("dgx3", "docker run"): answer(1, stderr="no image")})
        _, out = nodes.start(replace=False)
        self.assertRegex(out, "dgx2 rank=1: launch failed .*no gpu")
        self.assertRegex(out, "dgx3 rank=2: launch failed .*no image")

    def test_the_removal_script_finds_a_container_by_its_launch(self) -> None:
        launch = "0123456789abcdef" * 2
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "docker"
            # The container appears only after the first look, as a launch still in flight does.
            stub.write_text(f"#!/bin/sh\necho \"$*\" >> {tmp}/calls\n"
                            f"[ $1 = rm ] && exit 0\n[ -e {tmp}/seen ] && echo id1\ntouch {tmp}/seen\n")
            stub.chmod(0o755)
            (Path(tmp) / "sleep").symlink_to("/usr/bin/true")
            done = subprocess.run(["/bin/bash", "-c", spark.remove_launched_script(launch)],
                                  env={"PATH": f"{tmp}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=20)
            calls = (Path(tmp) / "calls").read_text().splitlines()
        look = f"ps --all --quiet --no-trunc --filter label=spark.launch-id={launch}"
        self.assertEqual((done.returncode, calls), (0, [look, look, "rm --force id1"]), done.stderr)


class UnqualifiedShapeTest(unittest.TestCase):
    """A recipe shape starts in production only once a release benchmark qualifies its image."""

    def start(self, cluster: dict, unqualified_shape: bool = False) -> str:
        args = argparse.Namespace(apply=True, cluster_config="config/cluster.json", shape=None, replace=True,
                                  remove=False, parallel=False, change_shape=False, verbose=False,
                                  unqualified_shape=unqualified_shape)

        def no_ssh(*argv, **kwargs):
            raise AssertionError("contacted a node")

        with mock.patch.object(spark, "configuration", return_value=(cluster, NODES3, {})), \
                mock.patch.object(spark, "expected_command", return_value=TP3), \
                mock.patch.object(spark, "live_engine", return_value=None), \
                mock.patch.object(spark, "run_ssh", side_effect=no_ssh), \
                mock.patch.object(spark, "without_missing_glp",
                                  side_effect=AssertionError("preflight reached")), \
                mock.patch.object(spark, "start_findings",
                                  side_effect=AssertionError("preflight reached")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                spark.command_cluster_start(args)
            except (SystemExit, AssertionError) as stop:
                return str(stop)
        return "started"

    def test_an_unqualified_shape_is_refused_unless_overridden(self) -> None:
        # In releases/spark-ds41f-1107, tp3-triangle-4k had no benchmark_reference; in promoted
        # config/cluster.json, any shape without benchmark_reference is likewise refused unless
        # overridden with --unqualified-shape.
        unqualified_1107 = spark.cluster_recipe.resolve(
            spark.read_json("releases/spark-ds41f-1107/cluster.json"), "tp3-triangle-4k"
        )
        self.assertNotIn("benchmark_reference", unqualified_1107)
        self.assertIn("no release benchmark qualifies this recipe's image on tp3-triangle-4k", self.start(unqualified_1107))
        self.assertEqual(self.start(unqualified_1107, unqualified_shape=True), "preflight reached")

        stripped = spark.cluster_recipe.resolve(spark.read_json("config/cluster.json"), "tp3-triangle-4k")
        stripped.pop("benchmark_reference", None)
        self.assertIn("no release benchmark qualifies this recipe's image on tp3-triangle-4k", self.start(stripped))
        self.assertEqual(self.start(stripped, unqualified_shape=True), "preflight reached")

        for shape in ("tp4-ring", "tp3-triangle", "tp3-triangle-4k"):
            qualified = spark.cluster_recipe.resolve(spark.read_json("config/cluster.json"), shape)
            self.assertEqual(self.start(qualified), "preflight reached", shape)
        # The frozen r6n recipe still starts the ring it was released on.
        frozen = spark.cluster_recipe.resolve(spark.read_json("experiments/2026-10-16-r6s/r6n/cluster.json"), "tp4-ring")
        self.assertEqual(self.start(frozen), "preflight reached")

    def test_a_concrete_profile_has_no_qualification_check(self) -> None:
        archived = spark.read_json("experiments/2026-10-14-one-recipe/tp3-r6h-production.json")
        self.assertNotIn("shape", archived)
        self.assertEqual(self.start(archived), "preflight reached")


class BuddyDefragmentationBeforeLaunchTest(unittest.TestCase):
    def test_defragment_buddy_memory_runs_drop_caches_and_compact_on_every_node(self) -> None:
        seen = []

        def fake_ssh(_nodes, node, *argv, stdin=None, timeout=None):
            if stdin is not None:
                self.assertIn(node["name"], [name for name, _ in seen])  # after the sweeps
                self.assertEqual(argv, ("sudo", "-n", "python3", "-", "--spark-order-free-memory"))
                self.assertIn("def wanted_order(", stdin)
                ordered.append(node["name"])
                return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")
            seen.append((node["name"], argv))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        ordered = []
        with mock.patch.object(spark, "run_ssh", side_effect=fake_ssh):
            spark.defragment_buddy_memory(NODES3, NODES3["nodes"])

        self.assertEqual(sorted(ordered), ["dgx1", "dgx2", "dgx3"])
        self.assertEqual(sorted(name for name, _ in seen), ["dgx1", "dgx2", "dgx3"])
        for _, argv in seen:
            self.assertEqual(
                argv,
                (
                    "sudo",
                    "-n",
                    "sh",
                    "-c",
                    "sync; echo 3 > /proc/sys/vm/drop_caches; "
                    "if [ -w /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages ]; then "
                    "hp2m=$(awk '/^MemFree:/{v=int(($2-4194304)/2048); if (v>0) print v}' /proc/meminfo 2>/dev/null); "
                    "if [ -n \"$hp2m\" ] && [ \"$hp2m\" -gt 0 ] 2>/dev/null; then "
                    "echo \"$hp2m\" > /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages 2>/dev/null || true; "
                    "echo 0 > /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages 2>/dev/null || true; "
                    "fi; fi; "
                    "echo 1 > /proc/sys/vm/compact_memory; "
                    "if [ -w /sys/kernel/mm/hugepages/hugepages-524288kB/nr_hugepages ]; then "
                    "for _pass in 1 2; do "
                    "hp512=$(awk '/^MemFree:/{v=int(($2-4194304)/524288); if (v>0) print v}' /proc/meminfo 2>/dev/null); "
                    "if [ -n \"$hp512\" ] && [ \"$hp512\" -gt 0 ] 2>/dev/null; then "
                    "echo \"$hp512\" > /sys/kernel/mm/hugepages/hugepages-524288kB/nr_hugepages 2>/dev/null || true; "
                    "echo 0 > /sys/kernel/mm/hugepages/hugepages-524288kB/nr_hugepages 2>/dev/null || true; "
                    "fi; "
                    "if [ \"$_pass\" -eq 1 ]; then echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true; fi; "
                    "done; "
                    "elif [ -w /sys/kernel/mm/hugepages/hugepages-32768kB/nr_hugepages ]; then "
                    "for _pass in 1 2; do "
                    "hp32=$(awk '/^MemFree:/{v=int(($2-4194304)/32768); if (v>0) print v}' /proc/meminfo 2>/dev/null); "
                    "if [ -n \"$hp32\" ] && [ \"$hp32\" -gt 0 ] 2>/dev/null; then "
                    "echo \"$hp32\" > /sys/kernel/mm/hugepages/hugepages-32768kB/nr_hugepages 2>/dev/null || true; "
                    "echo 0 > /sys/kernel/mm/hugepages/hugepages-32768kB/nr_hugepages 2>/dev/null || true; "
                    "fi; "
                    "if [ \"$_pass\" -eq 1 ]; then echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true; fi; "
                    "done; fi",
                ),
            )

    def test_a_refused_node_warns_and_does_not_stop_the_others(self) -> None:
        def fake_ssh(_nodes, node, *argv, stdin=None, timeout=None):
            code = 1 if node["name"] == "dgx2" else 0
            return subprocess.CompletedProcess(argv, code, stdout="", stderr="sudo: a password is required")

        err = io.StringIO()
        with mock.patch.object(spark, "run_ssh", side_effect=fake_ssh), contextlib.redirect_stderr(err):
            spark.defragment_buddy_memory(NODES3, NODES3["nodes"])
        self.assertEqual(
            err.getvalue(),
            "WARN: dgx2: buddy memory defragmentation skipped (sudo: a password is required)\n",
        )

    def start(self, cluster: dict, **options) -> tuple[list, str]:
        events = []

        def fake_ssh(_nodes, node, *argv, stdin=None, timeout=None):
            if argv[:2] == ("docker", "run"):
                events.append(("launch", node["name"]))
            return subprocess.CompletedProcess(argv, 0, stdout="cid\n", stderr="")

        args = argparse.Namespace(
            apply=True,
            cluster_config="config/cluster.json",
            replace=False,
            remove=False,
            parallel=False,
            change_shape=False,
            verbose=False,
            unqualified_shape=False,
            **options,
        )
        out = io.StringIO()
        with (
            mock.patch.object(spark, "forget_saved_kv", side_effect=lambda _c, _n: events.append(("forget", "kv"))),
            mock.patch.object(spark, "configuration", return_value=(cluster, NODES3, {})),
            mock.patch.object(spark, "expected_command", return_value=TP3),
            mock.patch.object(spark, "live_engine", return_value=None),
            mock.patch.object(spark, "start_findings", return_value=[]),
            mock.patch.object(spark, "stop_memguard"),
            mock.patch.object(spark, "memguard_is_active", side_effect=lambda _c, _n, _nd: bool(events)),
            mock.patch.object(spark, "start_memguard", side_effect=lambda _c, _n, nd, *a, **kw: events.append(("memguard", nd["name"]))),
            mock.patch.object(spark, "defragment_buddy_memory", side_effect=lambda _n, order: events.append(("defrag", [x["name"] for x in order]))),
            mock.patch.object(spark, "launch_command", return_value=["docker", "run", "-d", "img"]) as launch,
            mock.patch.object(spark, "wait_for_api"),
            mock.patch.object(spark, "start_memguards"),
            mock.patch.object(spark, "run_ssh", side_effect=fake_ssh),
            contextlib.redirect_stdout(out),
        ):
            code = spark.command_cluster_start(args)
        self.assertEqual(code, 0)
        launch_ids = {call.args[3] for call in launch.call_args_list}
        self.assertEqual(len(launch_ids), 1)
        self.assertRegex(launch_ids.pop(), r"^[0-9a-f]{32}$")
        return events, out.getvalue()

    def test_cluster_start_defragments_after_stop_and_before_launch(self) -> None:
        events, out = self.start(CLUSTER)
        self.assertEqual(events[0][0], "defrag")
        self.assertEqual(sorted(events[0][1]), ["dgx1", "dgx2", "dgx3"])
        self.assertEqual([kind for kind, _ in events].count("defrag"), 1)
        self.assertIn("every node: drop clean caches, compact memory and put it in order by DRAM half", out)

    def test_saved_conversations_are_forgotten_only_on_request_and_before_any_launch(self) -> None:
        events, _ = self.start(CLUSTER)
        self.assertNotIn("forget", [kind for kind, _ in events])
        events, _ = self.start(CLUSTER, empty_kv_cache=True)
        kinds = [kind for kind, _ in events]
        self.assertEqual(kinds.count("forget"), 1)
        self.assertLess(kinds.index("forget"), kinds.index("launch"))

    def test_memory_worker_pattern_excludes_the_cleanup_shell(self) -> None:
        from spark_ds41f.cluster import ORDER_WORKER_PATTERN, RELEASE_HELD_HUGEPAGES_SCRIPT

        self.assertRegex("/usr/bin/python3 - --spark-order-free-memory", ORDER_WORKER_PATTERN)
        self.assertRegex("python3 - --spark-order-free-memory", ORDER_WORKER_PATTERN)
        self.assertNotRegex("sudo -n sh -c " + RELEASE_HELD_HUGEPAGES_SCRIPT, ORDER_WORKER_PATTERN)
        self.assertNotRegex("python3 - --spark-order-free-memory-other", ORDER_WORKER_PATTERN)

    def test_preexisting_huge_pages_block_start_but_do_not_block_stop(self) -> None:
        def fake_ssh(_nodes, node, *argv, stdin=None, timeout=None):
            self.assertNotIn("RELEASED", " ".join(argv))
            return subprocess.CompletedProcess(argv, int(stdin is not None), stdout="",
                                               stderr="huge pages of 2048 KiB are in use")

        with mock.patch.object(spark, "run_ssh", side_effect=fake_ssh):
            with self.assertRaisesRegex(RuntimeError, "refusing start"):
                spark.defragment_buddy_memory(NODES3, NODES3["nodes"])
            with contextlib.redirect_stderr(io.StringIO()) as err:
                spark.defragment_buddy_memory(NODES3, NODES3["nodes"], require_released=False)
            self.assertIn("are in use", err.getvalue())

    def test_a_node_that_releases_huge_pages_after_a_timeout_warns_and_goes_on(self) -> None:
        cleaned = []

        def fake_ssh(_nodes, node, *argv, stdin=None, timeout=None):
            if stdin is not None and node["name"] == "dgx1":
                raise subprocess.TimeoutExpired(argv, timeout)
            if len(argv) >= 5 and "RELEASED" in argv[4]:
                cleaned.append(node["name"])
                return subprocess.CompletedProcess(argv, 0, stdout="RELEASED\n", stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        err = io.StringIO()
        with mock.patch.object(spark, "run_ssh", side_effect=fake_ssh), contextlib.redirect_stderr(err):
            spark.defragment_buddy_memory(NODES3, NODES3["nodes"])
        self.assertEqual(cleaned, ["dgx1"])
        self.assertIn("WARN: dgx1: free memory not put in order (no answer in 60 s; held huge pages released)", err.getvalue())
        self.assertNotIn("dgx2", err.getvalue())
        self.assertNotIn("dgx3", err.getvalue())

    def test_start_refuses_to_launch_when_tidying_times_out_and_memory_is_still_held(self) -> None:
        launched = []

        def fake_ssh(_nodes, node, *argv, stdin=None, timeout=None):
            if argv[:2] == ("docker", "run"):
                launched.append(node["name"])
            if stdin is not None and node["name"] == "dgx1":
                raise subprocess.TimeoutExpired(argv, timeout)
            if len(argv) >= 5 and "RELEASED" in argv[4]:
                return subprocess.CompletedProcess(argv, 1, stdout="HugePages_Total: 210\n", stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        args = argparse.Namespace(
            apply=True,
            cluster_config="config/cluster.json",
            replace=False,
            remove=False,
            parallel=False,
            change_shape=False,
            verbose=False,
            unqualified_shape=False,
        )
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(spark, "configuration", return_value=(CLUSTER, NODES3, {})),
            mock.patch.object(spark, "expected_command", return_value=TP3),
            mock.patch.object(spark, "live_engine", return_value=None),
            mock.patch.object(spark, "start_findings", return_value=[]),
            mock.patch.object(spark, "stop_memguard"),
            mock.patch.object(spark, "memguard_is_active", return_value=False),
            mock.patch.object(spark, "roll_back_start") as roll_back,
            mock.patch.object(spark, "run_ssh", side_effect=fake_ssh),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = spark.command_cluster_start(args)
        self.assertEqual(code, 1)
        self.assertEqual(launched, [])
        self.assertIn("dgx1: free memory not put in order (no answer in 60 s)", err.getvalue())
        self.assertIn("refusing start while memory may still be held", err.getvalue())
        roll_back.assert_called_once()


if __name__ == "__main__":
    unittest.main()
