"""Host-independent tests of which code a start runs: the image's or the profile's mounts, against the checkout's."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark

PACKAGE = "packages/spark_ds41"
LOCK = "experiments/x/upstreams.lock.json"
PROFILE = "experiments/x/tp2.json"
DIST = "/usr/local/lib/python3.14/dist-packages"
NODES = {"ssh_user": "u", "nodes": [{"name": "dgx1", "head": True, "rank": 0}, {"name": "dgx2", "head": False, "rank": 1}]}


def setUpModule() -> None:
    if str(ROOT / "tests") not in sys.path:
        sys.path.append(str(ROOT / "tests"))
    from cluster_lock_fakes import use_free_lock

    use_free_lock()


class PlannedCodeTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder).resolve()
        self.enterContext(mock.patch.object(spark, "ROOT", self.root))
        self.enterContext(mock.patch.object(spark, "run_ssh", side_effect=self.run_ssh))
        self.elsewhere: dict[str, Path] = {}  # by node, what it has in place of a mount's source
        self.git("init", "-q")
        self.write("pyproject.toml", "[project]\n")
        self.write("spark_ds41/cache.py", "slots = 1\n")
        self.write("spark_ds41/kernels/moe.py", "rows = 1\n")
        self.write("tests/test_cache.py", "assert True\n")
        self.built = self.commit(lock=True)
        self.digest = spark.tree_digest(self.root / PACKAGE)
        self.cluster = {
            "upstreams_config": LOCK, "host": {"home": "/h"}, "deployment": {"path": str(self.root)},
            "container": {"name": "c", "image": "img", "mounts": [],
                          "expected_labels": {"local.spark-ds41f.spark_ds41.tree": self.digest}},
        }

    def git(self, *command: str) -> str:
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")
        return subprocess.run(["git", *identity, *command], cwd=self.root, check=True, text=True,
                              stdout=subprocess.PIPE).stdout.strip()

    def write(self, name: str, text: str) -> None:
        path = self.root / PACKAGE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self, *, lock: bool = False) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "package")
        if lock:  # as `build prepare --lock` does, a commit after the package's own
            path = self.root / LOCK
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.upstreams(spark.tree_digest(self.root / PACKAGE))), encoding="utf-8")
            self.git("add", "-A")
            self.git("commit", "-q", "-m", "lock")
        return self.git("rev-parse", "HEAD")

    @staticmethod
    def upstreams(digest: str) -> dict:
        return {"sources": {"spark_ds41": {"path": PACKAGE, "expected_tree": digest}}}

    def run_ssh(self, _nodes, node, *command, timeout=None, stdin=None):
        self.assertEqual(command[:2], ("python3", "-c"))
        other = self.elsewhere.get(node["name"])
        sources = [str(other) if other else source for source in command[3:]]
        return subprocess.run([sys.executable, "-c", command[2], *sources], text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, check=False)

    def plan(self, profile: str = PROFILE):
        return spark.planned_code(self.cluster, NODES, self.upstreams(self.digest), profile)

    def mount(self, source: str, inside: str = "") -> None:
        self.cluster["container"]["mounts"].append([source, f"{DIST}/spark_ds41{inside}", "ro"])

    def test_the_images_own_package_starts(self) -> None:
        code = self.plan()
        self.assertEqual(code.findings, [])
        self.assertIn("the same as this checkout's", code.lines[0])
        self.assertEqual(code.record, {"image": {"spark_ds41": self.digest, "commit": self.built}})

    def test_a_newer_package_does_not_start_the_older_image(self) -> None:
        self.write("spark_ds41/cache.py", "slots = 2\n")
        self.commit()
        code = self.plan()
        (finding,) = spark.split_findings(code.findings)[0]
        self.assertIn(f"from commit {self.built[:12]}", finding)
        self.assertIn("1 files differ (spark_ds41/cache.py)", finding)
        self.assertIn("build image --apply", finding)
        self.assertIn(f'["{{checkout}}/{PACKAGE}/spark_ds41", "{DIST}/spark_ds41", "ro"]', finding)
        self.assertEqual(code.record["image"]["commit"], self.built)

    def test_an_image_of_unknown_code_does_not_start(self) -> None:
        self.cluster["container"]["expected_labels"]["local.spark-ds41f.spark_ds41.tree"] = self.digest = "f" * 64
        (finding,) = spark.split_findings(self.plan().findings)[0]
        self.assertIn("from no commit known here", finding)

    def test_tests_and_text_are_not_code_the_engine_runs(self) -> None:
        self.write("tests/test_cache.py", "assert 1\n")
        self.write("README.md", "text\n")
        self.commit()
        code = self.plan()
        self.assertEqual(code.findings, [])
        self.assertIn("differs only in tests or text", code.lines[0])

    def test_a_lock_recorded_in_a_merge_commit_is_found(self) -> None:
        base = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "-b", "feature")
        self.write("spark_ds41/cache.py", "slots = 3\n")
        self.commit()
        self.git("checkout", "-q", "--detach", base)
        self.git("merge", "--no-ff", "--no-commit", "-q", "feature")
        self.digest = spark.tree_digest(self.root / PACKAGE)
        (self.root / LOCK).write_text(json.dumps(self.upstreams(self.digest)), encoding="utf-8")
        self.cluster["container"]["expected_labels"]["local.spark-ds41f.spark_ds41.tree"] = self.digest
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "merge and lock")
        merged = self.git("rev-parse", "HEAD")
        self.write("tests/test_cache.py", "assert 2\n")
        self.commit()
        code = self.plan()
        self.assertEqual(code.findings, [])
        self.assertEqual(code.record, {"image": {"spark_ds41": self.digest, "commit": merged}})
        self.assertIn("differs only in tests or text", code.lines[0])

    def test_a_released_image_starts_from_every_later_checkout(self) -> None:
        self.write("spark_ds41/cache.py", "slots = 2\n")
        self.commit()
        for lock in (None, "releases/r/upstreams.lock.json"):
            self.cluster["upstreams_config"] = lock
            for profile in ("config/cluster.json", "releases/r/cluster.json"):
                code = self.plan(profile)
                self.assertEqual(code.findings, [])
                self.assertIn("a released image, not this checkout's package", code.lines[0])
            problems, warnings = spark.split_findings(self.plan(PROFILE).findings)  # an arm may mean its own code
            self.assertEqual((problems, len(warnings)), ([], 1))

    def test_a_mounted_package_starts_and_is_named_as_git_names_it(self) -> None:
        self.write("spark_ds41/cache.py", "slots = 2\n")
        self.write("spark_ds41/kernels.py", "a file beside the folder of that name\n")
        now = self.commit()
        (self.root / PACKAGE / "spark_ds41/__pycache__").mkdir()
        (self.root / PACKAGE / "spark_ds41/__pycache__/cache.pyc").write_bytes(b"x")
        self.mount("{checkout}/" + f"{PACKAGE}/spark_ds41")
        code = self.plan()
        self.assertEqual(code.findings, [])
        tree = self.git("rev-parse", f"HEAD:{PACKAGE}/spark_ds41")
        self.assertEqual(code.record, {"mounts": [{"target": "spark_ds41", "git": tree, "commit": now}]})
        self.assertIn(f"spark_ds41 {tree[:12]} mounted from", code.lines[0])
        self.assertIn(f"as in commit {now[:12]}", code.lines[0])

    def test_a_mounted_package_of_another_commit_names_that_commit(self) -> None:
        copy = self.root / "cache/engine"
        copy.mkdir(parents=True)
        self.git("--work-tree", str(copy), "checkout", self.built, "--", f"{PACKAGE}/spark_ds41")
        self.git("reset", "-q", "--hard")
        self.write("spark_ds41/cache.py", "slots = 2\n")
        self.git("add", PACKAGE)
        self.git("commit", "-q", "-m", "newer")
        self.mount(str(copy / PACKAGE / "spark_ds41"))
        code = self.plan()
        self.assertEqual(code.findings, [])
        found = code.record["mounts"][0]["commit"]
        self.assertEqual(self.git("rev-parse", f"{found}:{PACKAGE}/spark_ds41"), code.record["mounts"][0]["git"])
        self.assertNotEqual(found, self.git("rev-parse", "HEAD"))

    def test_a_mounted_package_that_was_never_committed_warns(self) -> None:
        self.write("spark_ds41/cache.py", "slots = 3\n")
        self.mount("{checkout}/" + f"{PACKAGE}/spark_ds41")
        problems, warnings = spark.split_findings(self.plan().findings)
        self.assertEqual(problems, [])
        self.assertIn("cannot be traced to published code", warnings[0])

    def test_a_mounted_file_has_to_cover_what_differs(self) -> None:
        self.write("spark_ds41/cache.py", "slots = 2\n")
        now = self.commit()
        self.mount("{checkout}/" + f"{PACKAGE}/spark_ds41/cache.py", "/cache.py")
        code = self.plan()
        self.assertEqual(code.findings, [])
        self.assertEqual(code.record["mounts"], [{"target": "spark_ds41/cache.py", "commit": now,
                                                 "git": self.git("rev-parse", f"HEAD:{PACKAGE}/spark_ds41/cache.py")}])
        self.write("spark_ds41/kernels/moe.py", "rows = 2\n")
        self.commit()
        (finding,) = spark.split_findings(self.plan().findings)[0]
        self.assertIn("1 files differ (spark_ds41/kernels/moe.py)", finding)
        self.mount("{checkout}/" + f"{PACKAGE}/spark_ds41/kernels", "/kernels")
        self.assertEqual(self.plan().findings, [])

    def test_the_nodes_have_to_mount_the_same(self) -> None:
        other = self.root / "other"
        other.mkdir()
        (other / "cache.py").write_text("slots = 9\n", encoding="utf-8")
        self.mount("{checkout}/" + f"{PACKAGE}/spark_ds41")
        self.elsewhere["dgx2"] = other
        (finding,) = spark.split_findings(self.plan().findings)[0]
        self.assertIn("the nodes would run different code in spark_ds41: dgx1", finding)
        self.elsewhere["dgx2"] = self.root / "absent"
        (finding,) = spark.split_findings(self.plan().findings)[0]
        self.assertIn("dgx2: cannot read", finding)

    def test_the_profile_and_its_lock_name_the_same_trees(self) -> None:
        self.cluster["container"]["expected_labels"]["local.spark-ds41f.sparknet.tree"] = "a" * 40
        upstreams = self.upstreams(self.digest)
        upstreams["sources"]["sparknet"] = {"expected_tree": "b" * 40}
        code = spark.planned_code(self.cluster, NODES, upstreams, PROFILE)
        self.assertEqual(len(code.findings), 1)
        self.assertIn("sparknet aaaaaaaaaaaa, and its lock names bbbbbbbbbbbb", code.findings[0])

    def test_a_mounted_package_may_replace_that_of_an_older_image(self) -> None:
        labels = self.cluster["container"]["expected_labels"]
        labels["local.spark-ds41f.spark_ds41.tree"] = "e" * 64
        self.assertIn("its lock names", self.plan().findings[0])
        self.mount("{checkout}/" + f"{PACKAGE}/spark_ds41")
        code = self.plan()
        self.assertEqual(code.findings, [])
        self.assertEqual(code.record["mounts"][0]["commit"], self.built)


class StartTest(unittest.TestCase):
    CLUSTER = {"deployment": {"launch_enabled": True}, "container": {"name": "c", "image": "img"}}

    def start(self, code, *, apply: bool) -> tuple[int, list, str]:
        calls = []

        def run_ssh(_nodes, node, *command, timeout=None, stdin=None):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        args = argparse.Namespace(apply=apply, cluster_config="config/cluster.json", replace=False, change_shape=False, verbose=False)
        out = io.StringIO()
        with mock.patch.object(spark, "configuration", return_value=(self.CLUSTER, NODES, {})), \
                mock.patch.object(spark, "expected_command", return_value=["--nnodes", "2"]), \
                mock.patch.object(spark, "live_engine", return_value=None), \
                mock.patch.object(spark, "planned_code", return_value=code), \
                mock.patch.object(spark, "run_ssh", side_effect=run_ssh), \
                mock.patch.object(spark, "start_findings", return_value=[]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            result = spark.command_cluster_start(args)
        return result, calls, out.getvalue()

    def test_the_plan_names_the_code_and_the_start_is_refused(self) -> None:
        code = spark.PlannedCode(["spark_ds41 123 of the image"], ["the engine would run older code"], {})
        result, _, out = self.start(code, apply=False)
        self.assertEqual(result, 0)
        self.assertIn("code:    spark_ds41 123 of the image", out)
        self.assertIn("--apply would refuse:\nERROR: the engine would run older code", out)
        result, calls, out = self.start(code, apply=True)
        self.assertEqual((result, calls), (1, []))
        self.assertIn("ERROR: the engine would run older code", out)

    def test_the_container_carries_the_record(self) -> None:
        record = {"mounts": [{"target": "spark_ds41", "git": "a" * 40, "commit": None}]}
        with mock.patch.object(spark, "rendered_docker_command",
                               return_value=["docker", "run", "-d", "--name", "c", "img"]):
            command = spark.launch_command(self.CLUSTER, NODES["nodes"][0], PROFILE, "abc", code=record)
            self.assertNotIn(spark.CODE_LABEL, " ".join(
                spark.launch_command(self.CLUSTER, NODES["nodes"][0], PROFILE, "abc")))
        (label,) = [part for part in command if part.startswith(f"{spark.CODE_LABEL}=")]
        self.assertEqual(spark.recorded_code(label.partition("=")[2] + "\n"), record)
        for absent in ("", "<no value>\n", "3"):
            self.assertIsNone(spark.recorded_code(absent))


if __name__ == "__main__":
    unittest.main()
